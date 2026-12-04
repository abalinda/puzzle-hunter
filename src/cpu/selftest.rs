//! `hunter cpu-selftest` and `hunter cpu-bench`.

use super::{default_threads, field, hash, scan_range_opts, Opts, Outcome, Priority, DEFAULT_BLOCK_BATCHES, DEFAULT_HALF};
use crate::gpu::cpu_hash160;
use crate::log;
use rand::Rng;
use secp256k1::{All, Secp256k1};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

fn random_key_in(lo: u128, hi: u128) -> u128 {
    rand::thread_rng().gen_range(lo..hi)
}

fn first_word(h: &[u8; 20]) -> u32 {
    u32::from_le_bytes(h[..4].try_into().unwrap())
}

/// Compare words[i] with the first HASH160 word of key start + i (libsecp256k1 + sha2 +
/// ripemd) for every i, on all cores. Returns the number of keys checked.
fn verify_words(secp: &Secp256k1<All>, start: u128, words: &[AtomicU32]) -> Result<usize, String> {
    let n = words.len();
    let workers = default_threads();
    let per = n.div_ceil(workers);
    let bad: Vec<(usize, u32, u32)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                s.spawn(move || {
                    let mut bad = Vec::new();
                    for i in w * per..((w + 1) * per).min(n) {
                        let want = first_word(&cpu_hash160(secp, start + i as u128));
                        let got = words[i].load(Ordering::Relaxed);
                        if got != want {
                            bad.push((i, got, want));
                        }
                    }
                    bad
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    if let Some(&(i, got, want)) = bad.first() {
        return Err(format!(
            "CPU scanner / libsecp256k1 mismatch on {} of {n} keys from {start:#x}; first at key {:#x}: {got:#010x} != {want:#010x}",
            bad.len(),
            start + i as u128
        ));
    }
    Ok(n)
}

/// Scan [start, start + len) with the debug hook and check every key's hash.
fn cross_check(secp: &Secp256k1<All>, start: u128, len: u128, opts: Opts, what: &str) -> Result<(), String> {
    let words: Vec<AtomicU32> = (0..len).map(|_| AtomicU32::new(0)).collect();
    let cands = Mutex::new(Vec::new());
    let target: [u8; 20] = rand::thread_rng().gen();
    let stop = AtomicBool::new(false);
    let t0 = Instant::now();
    let out = scan_range_opts(start, len, &target, &Opts { dbg: Some(&words), candidates: Some(&cands), ..opts }, &stop, &mut |_| {});
    let secs = t0.elapsed().as_secs_f64();
    let cands = cands.into_inner().unwrap();
    if out != Outcome::Completed || !cands.is_empty() {
        return Err(format!("cross-check scan from {start:#x}: got {out:x?}, candidates {cands:x?}"));
    }
    let n = verify_words(secp, start, &words)?;
    log!(
        "cpu-selftest: {n} keys from {start:#x} match libsecp256k1 ({what}; H {}, {} threads, {:.1} M keys/s)",
        opts.half,
        opts.threads,
        n as f64 / secs / 1e6
    );
    Ok(())
}

/// Plant the key start + pos, scan (to the end, keep_going) and require exactly that key.
fn hit_test(secp: &Secp256k1<All>, start: u128, len: u128, pos: u128, opts: Opts) -> Result<(), String> {
    let key = start + pos;
    let target = cpu_hash160(secp, key);
    let cands = Mutex::new(Vec::new());
    let stop = AtomicBool::new(false);
    let out = scan_range_opts(start, len, &target, &Opts { keep_going: true, candidates: Some(&cands), ..opts }, &stop, &mut |_| {});
    let cands = cands.into_inner().unwrap();
    if out != Outcome::Found(key) || cands != vec![key] {
        let (bk, h) = (2 * opts.half as u128, opts.half as i128);
        return Err(format!(
            "hit test (H {}, {} batches/block, {} threads, {}) at position {pos} (batch {}, offset {} from its centre): \
             expected Found({key:#x}), got {out:x?}, candidates {cands:x?}",
            opts.half,
            opts.block_batches,
            opts.threads,
            if opts.portable { "portable hash" } else { "default hash" },
            pos / bk,
            (pos % bk) as i128 - h
        ));
    }
    Ok(())
}

/// Hit-test positions for a scan of `nb` batches: around the first batches' centres and
/// ends, every block boundary, the last key and a random key.
fn positions(half: u32, bb: u64, nb: u128) -> Vec<u128> {
    let (h, bk, bb) = (half as u128, 2 * half as u128, bb as u128);
    let len = nb * bk;
    let mut v = vec![0, 1, h - 1, h, h + 1, bk - 1, bk, bk + 1, bk + h, 2 * bk - 1, len - bk, len - h, len - 1];
    let mut b = bb * bk;
    while b < len {
        v.extend([b - 1, b, b + 1, b + h, b + bk - 1]);
        b += bb * bk;
    }
    v.push(random_key_in(0, len));
    v.retain(|&p| p < len);
    v.sort();
    v.dedup();
    v
}

pub fn selftest(threads: usize) -> Result<(), String> {
    let threads = if threads == 0 { default_threads() } else { threads };
    let secp = Secp256k1::new();
    let mut rng = rand::thread_rng();
    let hasher = hash::Hasher::new();
    log!("cpu-selftest: hash implementation: {} ({} threads)", hasher.name(), threads);
    if cfg!(target_arch = "aarch64") && !hash::Hasher::hw_available() {
        log!("cpu-selftest: warning: no SHA-256 instructions detected, using the portable code");
    }

    // (d) Field arithmetic against an independent big-integer reference.
    let n = field::check_against_reference(20_000, &mut rng)?;
    log!("cpu-selftest: field mul/sqr/add/sub/neg/normalize/invert match the reference on {n} pairs (incl. 0, 1, p-1, p, p+1, 2^256-1)");

    // Hash groups (hardware and portable) against sha2 + ripemd on random x (also >= p).
    for round in 0..2000 {
        let mut g = hash::Group::default();
        for k in 0..hash::GROUP {
            g.x[k] = if round == 0 { [u64::MAX; 4] } else { rng.gen() };
            g.odd[k] = rng.gen();
        }
        for h in [hash::Hasher::new(), hash::Hasher::portable()] {
            let mut out = [[0u32; hash::GROUP]; 5];
            h.hash160(&g, &mut out);
            for k in 0..hash::GROUP {
                use ripemd::Ripemd160;
                use sha2::{Digest, Sha256};
                let mut pk = [0u8; 33];
                pk[0] = 2 | g.odd[k] as u8;
                pk[1..].copy_from_slice(&field::Fe(g.x[k]).to_be_bytes());
                let want: [u8; 20] = Ripemd160::digest(Sha256::digest(pk)).into();
                let got: Vec<u8> = (0..5).flat_map(|w| out[w][k].to_le_bytes()).collect();
                if got != want {
                    return Err(format!("{} HASH160 of x {:x?} differs from sha2 + ripemd", h.name(), g.x[k]));
                }
            }
        }
    }
    log!("cpu-selftest: HASH160 groups (hardware and portable) match sha2 + ripemd on 16000 random keys");

    // (a) Every key's hash against libsecp256k1, from 3 bases, 2^20 + a few batches each
    // (odd block size: blocks end mid-way and the last one is partial).
    let base_opts = Opts { threads, block_batches: 7, ..Opts::default() };
    let bk = 2 * DEFAULT_HALF as u128;
    for base in [1u128, random_key_in(1 << 70, 1 << 71), random_key_in(1 << 126, 1 << 127)] {
        cross_check(&secp, base, (1 << 20) + 3 * bk, base_opts, "default")?;
    }
    // The degenerate first batch (centre 2H = S: fallback path), small H, portable hashes.
    cross_check(&secp, DEFAULT_HALF as u128, 16 * bk, base_opts, "range starting at H: libsecp fallback for the first batch")?;
    cross_check(&secp, random_key_in(1 << 70, 1 << 71), 1 << 16, Opts { half: 8, block_batches: 5, ..base_opts }, "small H")?;
    cross_check(&secp, random_key_in(1 << 40, 1 << 41), 1 << 16, Opts { portable: true, ..base_opts }, "portable hash")?;

    // (b) Hit reporting at batch, block and range boundaries.
    let mut tests = 0;
    for (opts, nb) in [
        (Opts { threads: 4, block_batches: 3, ..Opts::default() }, 11u128),
        (Opts { threads, block_batches: 1, ..Opts::default() }, 2 * threads as u128 + 1),
        (Opts { threads: 3, half: 8, block_batches: 4, ..Opts::default() }, 13),
        (Opts { threads: 2, block_batches: 2, portable: true, ..Opts::default() }, 5),
    ] {
        let start = random_key_in(1 << 70, 1 << 71);
        let len = nb * 2 * opts.half as u128;
        for pos in positions(opts.half, opts.block_batches, nb) {
            hit_test(&secp, start, len, pos, opts)?;
            tests += 1;
        }
    }
    // A range that isn't a whole number of batches (rounded up), the fallback batch, and
    // the normal stop-at-first-hit mode on a long range.
    let start = random_key_in(1 << 70, 1 << 71);
    let len = 10 * bk + 5;
    let o = Opts { threads: 4, block_batches: 3, ..Opts::default() };
    for pos in [len - 1, len - 6, 10 * bk] {
        hit_test(&secp, start, len, pos, o)?;
        tests += 1;
    }
    for pos in [0, 5, DEFAULT_HALF as u128, bk - 1, bk, bk + 7] {
        hit_test(&secp, DEFAULT_HALF as u128, 4 * bk, pos, o)?;
        tests += 1;
    }
    {
        let len = 4096 * bk;
        let key = start + random_key_in(len / 4, len / 2);
        let target = cpu_hash160(&secp, key);
        let stop = AtomicBool::new(false);
        let t0 = Instant::now();
        let out = super::scan_range(start, len, &target, threads, &stop, &mut |_| {});
        if out != Outcome::Found(key) {
            return Err(format!("stop-at-first-hit (scan_range): expected Found({key:#x}), got {out:x?}"));
        }
        tests += 1;
        log!(
            "cpu-selftest: found a key planted at {:.0}% of a {}-key range in {:.2}s",
            (key - start) as f64 * 100.0 / len as f64,
            len,
            t0.elapsed().as_secs_f64()
        );
    }
    log!("cpu-selftest: hit reporting OK ({tests} planted keys: batch, block and range boundaries, exactly one hit each)");

    // (c) Stop and resume.
    stop_resume(&secp, threads)?;
    log!("cpu-selftest: stop/resume OK");
    Ok(())
}

/// Stop a scan once 2^19 keys are reported done (progress comes every ~50 ms, so at most
/// 4 threads: the stop lands well inside the 2^23-key range): Interrupted{scanned} must be
/// whole batches, equal to the last progress report, and every key below it must have been
/// checked (debug hook vs libsecp256k1). Resuming at start + scanned must find a key planted
/// right there, and must not report one planted just before it.
fn stop_resume(secp: &Secp256k1<All>, threads: usize) -> Result<(), String> {
    let opts = Opts { threads: threads.min(4), block_batches: 2, ..Opts::default() };
    let bk = 2 * opts.half as u128;
    let start = random_key_in(1 << 70, 1 << 71);
    let len = 1u128 << 23;

    // Stopped before it starts: nothing done, no progress.
    let stop = AtomicBool::new(true);
    let mut calls = 0;
    let out = scan_range_opts(start, len, &[0; 20], &opts, &stop, &mut |_| calls += 1);
    if out != (Outcome::Interrupted { scanned: 0 }) || calls != 0 {
        return Err(format!("pre-stopped scan: got {out:x?} after {calls} progress calls"));
    }

    let words: Vec<AtomicU32> = (0..len).map(|_| AtomicU32::new(0)).collect();
    let stop = AtomicBool::new(false);
    let mut reported = 0u128;
    let out = scan_range_opts(start, len, &[0; 20], &Opts { dbg: Some(&words), ..opts }, &stop, &mut |p| {
        reported = p;
        if p >= 1 << 19 {
            stop.store(true, Ordering::SeqCst);
        }
    });
    let scanned = match out {
        Outcome::Interrupted { scanned } if scanned == reported && scanned % bk == 0 && scanned >= 1 << 19 && scanned < len - 64 * bk => {
            scanned
        }
        _ => return Err(format!("stop: got {out:x?}, last progress report {reported}")),
    };
    let checked = verify_words(secp, start, &words[..scanned as usize])?;
    log!("cpu-selftest: stopped at {scanned} keys ({} batches); all {checked} keys below it were checked", scanned / bk);

    let resume = start + scanned;
    for key in [resume, resume + 1, resume + 5 * bk + 3] {
        let target = cpu_hash160(secp, key);
        let stop = AtomicBool::new(false);
        let out = scan_range_opts(resume, len - scanned, &target, &opts, &stop, &mut |_| {});
        if out != Outcome::Found(key) {
            return Err(format!("resume at {resume:#x}: expected Found({key:#x}), got {out:x?}"));
        }
    }
    let target = cpu_hash160(secp, resume - 1);
    let cands = Mutex::new(Vec::new());
    let stop = AtomicBool::new(false);
    let out = scan_range_opts(resume, 8 * bk, &target, &Opts { candidates: Some(&cands), ..opts }, &stop, &mut |_| {});
    if out != Outcome::Completed || !cands.into_inner().unwrap().is_empty() {
        return Err(format!("resume at {resume:#x} reported the key just before it: {out:x?}"));
    }
    Ok(())
}

#[derive(clap::Args)]
pub struct BenchArgs {
    /// Worker threads (0 = all cores)
    #[arg(long, default_value_t = 0)]
    threads: usize,
    #[arg(long, default_value_t = 10)]
    seconds: u64,
    /// Each batch checks 2 * 2^N keys (one field inversion per batch)
    #[arg(long, default_value_t = DEFAULT_HALF.trailing_zeros())]
    half_log2: u32,
    /// Batches per block claimed by a worker
    #[arg(long, default_value_t = DEFAULT_BLOCK_BATCHES)]
    block_batches: u64,
    /// Scheduling class of the workers
    #[arg(long, value_enum, default_value = "low")]
    priority: Priority,
    /// Use the portable hash code instead of the SHA-256 instructions
    #[arg(long)]
    portable: bool,
}

pub fn bench(a: BenchArgs) -> Result<(), String> {
    let threads = if a.threads == 0 { default_threads() } else { a.threads };
    if !(2..=16).contains(&a.half_log2) {
        return Err("--half-log2 must be between 2 and 16".into());
    }
    let counters: Vec<AtomicU64> = (0..threads).map(|_| AtomicU64::new(0)).collect();
    let opts = Opts {
        threads,
        half: 1 << a.half_log2,
        block_batches: a.block_batches,
        priority: a.priority,
        portable: a.portable,
        counters: Some(&counters),
        ..Opts::default()
    };
    let hasher = if a.portable { hash::Hasher::portable() } else { hash::Hasher::new() };
    super::table(opts.half); // not part of the measurement
    log!(
        "cpu-bench: {threads} threads, {:?} priority, H = {} ({} keys per inversion), {} batches per block, {}, {}s",
        a.priority,
        opts.half,
        2 * opts.half,
        a.block_batches,
        hasher.name(),
        a.seconds
    );
    let stop = AtomicBool::new(false);
    let start = random_key_in(1 << 70, 1 << 71);
    let t0 = Instant::now();
    let out = std::thread::scope(|s| {
        s.spawn(|| {
            let deadline = t0 + Duration::from_secs(a.seconds);
            while Instant::now() < deadline && !stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(10));
            }
            stop.store(true, Ordering::SeqCst);
        });
        let out = scan_range_opts(start, 1 << 100, &[0; 20], &opts, &stop, &mut |_| {});
        stop.store(true, Ordering::SeqCst);
        out
    });
    let secs = t0.elapsed().as_secs_f64();
    let Outcome::Interrupted { .. } = out else {
        return Err(format!("bench range ended unexpectedly: {out:?}"));
    };
    let per: Vec<f64> = counters.iter().map(|c| c.load(Ordering::Relaxed) as f64 / secs).collect();
    let total: f64 = per.iter().sum();
    let mut sorted = per.clone();
    sorted.sort_by(|x, y| y.total_cmp(x));
    log!(
        "cpu-bench: {:.2} M keys/s total, {:.2} M keys/s per thread (fastest {:.2}, slowest {:.2})",
        total / 1e6,
        total / threads as f64 / 1e6,
        sorted[0] / 1e6,
        sorted[threads - 1] / 1e6
    );
    log!("cpu-bench: per thread (M keys/s): {}", sorted.iter().map(|r| format!("{:.2}", r / 1e6)).collect::<Vec<_>>().join(" "));
    Ok(())
}
