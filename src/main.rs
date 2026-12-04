mod cpu;
mod db;
mod engine;
mod governor;
mod gpu;
mod policy;
mod puzzles;
mod service;
mod signals;
mod status;

use clap::{Args, Parser, Subcommand};
use engine::{Control, Engine, Outcome, Progress};
use gpu::{cpu_hash160, host_time, Gpu, GpuConfig};
use rand::Rng;
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[macro_export]
macro_rules! log {
    ($($arg:tt)*) => { println!("[{}] {}", $crate::timestamp(), format!($($arg)*)) };
}

pub fn timestamp() -> String {
    unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec
        )
    }
}

#[derive(Parser)]
#[command(name = "hunter", about = "Metal GPU range scanner for the 2015 Bitcoin puzzle transaction")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone, Copy)]
struct GpuArgs {
    /// Number of GPU threads = 2^N
    #[arg(long, default_value_t = 16)]
    threads_log2: u32,
    /// Each thread checks 2 * 2^N keys per step (one field inversion per step)
    #[arg(long, default_value_t = 8)]
    half_log2: u32,
    /// Threads per threadgroup (0 = pipeline maximum)
    #[arg(long, default_value_t = 256)]
    threadgroup: u32,
    /// Slice dispatches cover 2^N indices (2^(N+1) keys per thread), which keeps each GPU
    /// dispatch short so the UI stays smooth. At most --half-log2
    #[arg(long, default_value_t = 4)]
    slice_log2: u32,
    /// Slices while someone may be looking at the screen (shorter: less UI latency, ~2.5%
    /// less throughput). At most --slice-log2
    #[arg(long, default_value_t = 3)]
    fine_slice_log2: u32,
    /// Forward-pass indices per dispatch (0 = auto, about as long as a backward slice)
    #[arg(long, default_value_t = 0)]
    fwd_chunk: u32,
}

impl GpuArgs {
    fn config(&self) -> GpuConfig {
        GpuConfig {
            threads: 1 << self.threads_log2,
            half: 1 << self.half_log2,
            threadgroup: self.threadgroup,
            slice: 1 << self.slice_log2.min(31),
            fine_slice: 1 << self.fine_slice_log2.min(31),
            fwd_chunk: self.fwd_chunk,
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// List the puzzles and which are still open
    List {
        #[arg(long)]
        open: bool,
        /// Machine-readable output (used by the GUI)
        #[arg(long)]
        json: bool,
    },
    /// Cross-check the GPU against libsecp256k1 on ~1.5M keys, test hit reporting and the engine
    Selftest {
        /// Only the fast subset that `scan` runs at startup
        #[arg(long)]
        quick: bool,
        #[command(flatten)]
        gpu: GpuArgs,
    },
    /// Re-find the keys of already-solved puzzles (proves the pipeline end to end)
    Verify {
        #[arg(long, default_value_t = 20)]
        from: u32,
        #[arg(long, default_value_t = 40)]
        to: u32,
        /// Ranges bigger than 2^N keys scan a random 2^N window that contains the known key
        #[arg(long, default_value_t = 34)]
        window_bits: u32,
        #[command(flatten)]
        gpu: GpuArgs,
    },
    /// Measure keys/second through the real engine pipeline
    Bench {
        #[arg(long, default_value_t = 10)]
        seconds: u64,
        /// GPU duty cycle to run at (0.05..1)
        #[arg(long, default_value_t = 1.0)]
        duty: f64,
        /// Use the fine slices (as while someone is at the screen); default: the normal ones
        #[arg(long)]
        fine: bool,
        /// Instead: GPU time of each kind of dispatch (the UI-latency bound) and of a whole
        /// step, for both slice lengths
        #[arg(long)]
        profile: bool,
        #[command(flatten)]
        gpu: GpuArgs,
    },
    /// Hunt an unsolved puzzle: random chunks, progress saved in SQLite
    Scan(ScanArgs),
    /// Show saved progress for a puzzle
    Status {
        #[arg(long, default_value_t = 71)]
        puzzle: u32,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        /// Machine-readable output (used by the GUI)
        #[arg(long)]
        json: bool,
    },
    /// Print what the governor sees (idle time, power, lock, media, thermal, other GPU apps)
    /// and what it would decide, twice per second. Starts no GPU work.
    Signals {
        #[arg(long, default_value_t = 10.0)]
        seconds: f64,
        /// Policy to evaluate
        #[arg(long, value_enum, default_value = "auto")]
        mode: governor::Policy,
        #[arg(long, default_value_t = 120.0)]
        idle_after: f64,
    },
    /// Run the hunter in the background as a LaunchAgent (used by the GUI)
    Service {
        #[command(subcommand)]
        action: ServiceCmd,
    },
    /// Cross-check the CPU scanner against libsecp256k1 (~3.2M keys, every key), test hit
    /// reporting, stop/resume and the field arithmetic. Starts no GPU work.
    CpuSelftest {
        /// Worker threads (0 = all cores)
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    /// Measure the CPU scanner's keys/second. Starts no GPU work.
    CpuBench(cpu::selftest::BenchArgs),
}

#[derive(Subcommand)]
enum ServiceCmd {
    /// Write the LaunchAgent pointing at this binary and (re)start it
    Start {
        #[arg(long, default_value_t = 71)]
        puzzle: u32,
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// Stop it (progress is saved) and remove the LaunchAgent so it stays stopped
    Stop,
}

#[derive(Args)]
struct ScanArgs {
    #[arg(long, default_value_t = 71)]
    puzzle: u32,
    /// When to use the GPU (default: auto, or idle-only if --active-duty is 0).
    /// Overridden live by <data-dir>/control.json.
    #[arg(long, value_enum)]
    mode: Option<governor::Policy>,
    /// Progress is tracked in chunks of 2^N keys
    #[arg(long, default_value_t = 36)]
    chunk_bits: u32,
    /// Seconds without keyboard/mouse input before the Mac counts as idle
    #[arg(long, default_value_t = 120.0)]
    idle_after: f64,
    /// GPU duty cycle while you're using the Mac (0 = pause, 1 = full speed)
    #[arg(long, default_value_t = 0.25)]
    active_duty: f64,
    /// Max share of time the GPU is busy at full speed (0.05..1). The UI stays responsive
    /// either way (dispatches are a few ms long); this only caps our share of the GPU.
    #[arg(long, default_value_t = engine::DEFAULT_FULL_DUTY)]
    full_duty: f64,
    /// Keep running on battery (default: pause)
    #[arg(long)]
    run_on_battery: bool,
    /// Ignore idle/battery state and always run at full speed
    #[arg(long)]
    no_governor: bool,
    /// Prevent system sleep while on AC power (caffeinate -s)
    #[arg(long)]
    keep_awake: bool,
    /// Seconds between status lines
    #[arg(long, default_value_t = 60)]
    report_secs: u64,
    /// Allow scanning a solved puzzle (for testing the scan/found path)
    #[arg(long)]
    allow_solved: bool,
    #[arg(long)]
    data_dir: Option<PathBuf>,
    #[command(flatten)]
    gpu: GpuArgs,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::List { open, json } => cmd_list(open, json),
        Cmd::Selftest { quick, gpu } => selftest(gpu.config(), quick),
        Cmd::Verify { from, to, window_bits, gpu } => cmd_verify(from, to, window_bits, gpu.config()),
        Cmd::Bench { profile: true, gpu, .. } => cmd_profile(gpu.config()),
        Cmd::Bench { seconds, duty, fine, gpu, .. } => cmd_bench(seconds, duty, fine, gpu.config()),
        Cmd::Scan(args) => cmd_scan(args),
        Cmd::Status { puzzle, data_dir, json } => cmd_status(puzzle, data_dir, json),
        Cmd::Signals { seconds, mode, idle_after } => {
            governor::cmd_signals(seconds, governor::Settings { policy: mode, idle_after, ..Default::default() })
        }
        Cmd::Service { action } => match action {
            ServiceCmd::Start { puzzle, data_dir } => {
                check_huntable(puzzle, false).and_then(|_| service::start(puzzle, &data_dir_path(data_dir))).map(|_| {
                    println!("started {} (puzzle #{puzzle})", service::LABEL);
                })
            }
            ServiceCmd::Stop => service::stop().map(|was| {
                println!("{}", if was { "stopped" } else { "was not running" });
            }),
        },
        Cmd::CpuSelftest { threads } => cpu::selftest::selftest(threads),
        Cmd::CpuBench(args) => cpu::selftest::bench(args),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

// ---------------------------------------------------------------------------------------
// helpers

fn fmt_rate(keys_per_sec: f64) -> String {
    if keys_per_sec >= 1e9 {
        format!("{:.2} G keys/s", keys_per_sec / 1e9)
    } else {
        format!("{:.1} M keys/s", keys_per_sec / 1e6)
    }
}

fn fmt_count(n: f64) -> String {
    let units = [(1e18, "E"), (1e15, "P"), (1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")];
    for (scale, u) in units {
        if n >= scale {
            return format!("{:.2}{u}", n / scale);
        }
    }
    format!("{n:.0}")
}

fn fmt_years(secs: f64) -> String {
    let years = secs / (365.25 * 86400.0);
    if years >= 1.0 {
        format!("{} years", fmt_count(years))
    } else if secs >= 86400.0 {
        format!("{:.1} days", secs / 86400.0)
    } else {
        format!("{:.1} hours", secs / 3600.0)
    }
}

fn data_dir_path(arg: Option<PathBuf>) -> PathBuf {
    arg.unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or(".".into())).join(".puzzle-hunter"))
}

fn open_gpu(cfg: GpuConfig) -> Result<Gpu, String> {
    let gpu = Gpu::new(cfg)?;
    log!(
        "GPU: {} | {} threads x {} keys/step = {} keys/step | {} dispatches/step ({} fine) | threadgroup {} (max: {})",
        gpu.device_name,
        cfg.threads,
        2 * cfg.half,
        fmt_count(cfg.keys_per_step() as f64),
        gpu.dispatches_per_step(false),
        gpu.dispatches_per_step(true),
        gpu.threadgroup_size(),
        gpu.pipeline_info()
    );
    Ok(gpu)
}

fn random_key_in(lo: u128, hi: u128) -> u128 {
    rand::thread_rng().gen_range(lo..hi)
}

// ---------------------------------------------------------------------------------------
// list / status

fn cmd_list(open_only: bool, json: bool) -> Result<(), String> {
    let ps: Vec<_> = puzzles::all().into_iter().filter(|p| !open_only || p.key_hex.is_none()).collect();
    if json {
        let v: Vec<_> = ps
            .iter()
            .map(|p| serde_json::json!({"n": p.n, "address": p.address, "solved": p.key_hex.is_some()}))
            .collect();
        println!("{}", serde_json::Value::Array(v));
        return Ok(());
    }
    for p in ps {
        let state = match p.key_hex {
            Some(k) => format!("solved  0x{k}"),
            None => "OPEN".to_string(),
        };
        println!("#{:<4} {:<35} {}", p.n, p.address, state);
    }
    Ok(())
}

fn cmd_status(n: u32, dir: Option<PathBuf>, json: bool) -> Result<(), String> {
    let p = puzzles::get(n).ok_or("unknown puzzle")?;
    let dir = data_dir_path(dir);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let db = db::Db::open(&dir.join("progress.db")).map_err(|e| e.to_string())?;
    let (lo, hi) = p.range();
    let range = (hi - lo) as f64;
    let (keys, secs) = db.stats(n).map_err(|e| e.to_string())?;
    let rate = if secs > 0.0 { keys as f64 / secs } else { 0.0 };
    let summaries = db.summaries(n).map_err(|e| e.to_string())?;
    if json {
        let found = dir.join(format!("FOUND-puzzle-{n}.txt"));
        let v = serde_json::json!({
            "puzzle": n,
            "address": p.address,
            "range_keys": range,
            "keys": keys as f64,
            "gpu_seconds": secs,
            "avg_rate": rate,
            "coverage": keys as f64 / range,
            "chunks": summaries.iter().map(|s| serde_json::json!({
                "chunk_bits": s.chunk_bits, "finished": s.finished, "partial": s.partial,
            })).collect::<Vec<_>>(),
            "found_file": found.exists().then(|| found.display().to_string()),
        });
        println!("{v}");
        return Ok(());
    }
    println!("Puzzle #{n}  {}  range 2^{}..2^{}", p.address, n - 1, n);
    println!("  scanned {} keys in {:.1} GPU-hours (avg {})", fmt_count(keys as f64), secs / 3600.0, fmt_rate(rate));
    for s in summaries {
        println!(
            "  chunks of 2^{}: {} finished, {} partial -> {:.3e} of the range covered",
            s.chunk_bits, s.finished, s.partial, s.keys as f64 / range
        );
    }
    if rate > 0.0 {
        println!(
            "  at this rate: whole range in {}, 50% chance in {}",
            fmt_years(range / rate),
            fmt_years(range / rate / 2.0)
        );
    }
    Ok(())
}

/// A puzzle the scanner can hunt: exists, fits in 127 bits, and (unless allowed) unsolved.
fn check_huntable(n: u32, allow_solved: bool) -> Result<puzzles::Puzzle, String> {
    let p = puzzles::get(n).ok_or(format!("unknown puzzle #{n}"))?;
    if p.key_hex.is_some() && !allow_solved {
        return Err(format!("puzzle #{n} is already solved (use `verify`, or --allow-solved to test)"));
    }
    if p.n > 127 {
        return Err("only puzzles up to #127 are supported".into());
    }
    Ok(p)
}

// ---------------------------------------------------------------------------------------
// selftest

/// Deep check: a small GPU grid writes the first HASH160 word of every key it visits over 4
/// steps (both slice directions of the pipelined steps) with the fine slices; we recompute
/// each one on the CPU with libsecp256k1. Runs split into command buffers that switch
/// between fine and coarse slices (before even and odd steps, both ways) must reproduce it
/// exactly. Each base is set after a decoy run that left the pipeline mid-range, so
/// `set_base` must restart the prologue. Then plant keys at every slice boundary of steps 0-1
/// (one command buffer) and step 2 (the next one, with the other slicing), and at thread
/// edges, with the default and other slicings, and check that exactly that key is reported.
/// Finally run the pipelined engine, switching slicings between command buffers. `quick`
/// (scan startup) does a subset that takes ~1.5 s.
fn selftest(cfg: GpuConfig, quick: bool) -> Result<(), String> {
    let secp = secp256k1::Secp256k1::new();
    let small = GpuConfig { threads: 512, ..cfg };
    let (c, f) = (false, true); // coarse / fine command buffers
    if !quick {
        let mut g = Gpu::new(small)?;
        let bases = [
            1u128,
            random_key_in(1 << 70, 1 << 71),
            random_key_in(1 << 126, 1 << 127),
        ];
        for (k, base) in bases.into_iter().enumerate() {
            // Decoy range of 1, 2 or 3 steps: the pipeline is primed, at either parity.
            g.set_base(random_key_in(1 << 100, 1 << 101));
            g.run(k as u32 + 1, &[0; 20], false, k % 2 == 0)?;
            g.set_base(base);
            let steps = 4;
            let (_, dbg) = g.run(steps, &[0; 20], true, f)?;
            let n = dbg.len();
            let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            let per = n.div_ceil(workers);
            let bad: usize = std::thread::scope(|s| {
                (0..workers)
                    .map(|w| {
                        let (dbg, secp) = (&dbg, &secp);
                        s.spawn(move || {
                            (w * per..((w + 1) * per).min(n))
                                .filter(|&i| {
                                    let h = cpu_hash160(secp, base + i as u128);
                                    u32::from_le_bytes(h[..4].try_into().unwrap()) != dbg[i]
                                })
                                .count()
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|h| h.join().unwrap())
                    .sum()
            });
            if bad > 0 {
                return Err(format!("GPU/CPU mismatch on {bad} of {n} keys from base {base:#x}"));
            }
            // Resuming across calls, parities and slicings: coarse->fine before steps 1, 2, 3
            // and fine->coarse before steps 3, 3, 2 must all reproduce run(4).
            for cbs in [[(1, c), (2, f), (1, c)], [(2, c), (1, f), (1, c)], [(2, f), (1, c), (1, f)]] {
                g.set_base(base);
                let mut d = Vec::new();
                for (steps, fine) in cbs {
                    d.extend(g.run(steps, &[0; 20], true, fine)?.1);
                }
                if d != dbg {
                    return Err(format!("command buffers {cbs:?} (steps, fine) differ from run(4) from base {base:#x}"));
                }
            }
            log!("selftest: {n} keys from {base:#x} match libsecp256k1 (and so do 3 fine/coarse splits)");
        }
    }

    // Hit reporting at every slice boundary of both slicings and parities, switching slicing
    // at a command-buffer boundary both ways (small grid) ...
    let passes: &[&[(u32, bool)]] = if quick { &[&[(2, c), (1, f)]] } else { &[&[(2, f), (1, c)], &[(2, c), (1, f)]] };
    for &cbs in passes {
        hit_tests(small, &boundary_positions(&small, cbs, quick), cbs, &secp, quick)?;
    }
    if !quick {
        // ... and other slicings: 4-index slices (2 if that's the default) and the prologue's
        // forward pass in 3 dispatches; one slice per step (first slice = last slice).
        let slice = if cfg.slice == 4 { 2 } else { 4 };
        let alt = GpuConfig { slice: slice.min(cfg.half), fine_slice: slice.min(cfg.half), fwd_chunk: (cfg.half + 1).div_ceil(3), ..small };
        let one = GpuConfig { slice: cfg.half, fwd_chunk: cfg.half / 2, ..small };
        for g in [alt, one] {
            hit_tests(g, &boundary_positions(&g, &[(2, c), (1, f)], false), &[(2, c), (1, f)], &secp, false)?;
        }
    }
    // ... and on the real grid at group, thread, step and command-buffer boundaries.
    let kps = cfg.keys_per_step();
    let h = cfg.half as u128;
    let mut positions = vec![0, h, 2 * h - 1, kps - 1, kps + h, 2 * kps - 1];
    if !quick {
        positions.extend([h - 1, h + 1, 2 * h, kps, kps + 2 * h - 1, 2 * kps + h, 3 * kps - 1, random_key_in(0, 3 * kps)]);
    }
    hit_tests(cfg, &positions, &[(1, f), (2, c)], &secp, quick)?;
    log!("selftest: hit reporting OK at slice, thread, step and command-buffer boundaries");

    if !quick {
        engine_test(small, &secp)?;
        log!("selftest: pipelined engine OK (duty 100% and 50%, fine/coarse switches, stop and resume)");
    }
    Ok(())
}

/// Positions (from a run's base) of keys at every slice boundary of steps 0, 1 and 2, run as
/// the command buffers `cbs` (steps, fine): the centre (first slice), offsets ±b and ±(b+1)
/// around each boundary b of the slices that step uses (or, for step 0, of the prologue's
/// forward chunks), the group ends -H and H-1, and the last thread. `quick` (~12 runs) takes
/// one key on each side of the first slice boundary instead of all of them.
fn boundary_positions(cfg: &GpuConfig, cbs: &[(u32, bool)], quick: bool) -> Vec<u128> {
    let h = cfg.half as i128;
    let kps = cfg.keys_per_step() as i128;
    let last = cfg.threads as i128 - 1;
    let at = |step: i128, thread: i128, off: i128| (step * kps + thread * 2 * h + h + off) as u128;
    let fine_at = |step: i128| cbs.iter().flat_map(|&(n, fine)| std::iter::repeat(fine).take(n as usize)).nth(step as usize).unwrap();
    let s_at = |step: i128| cfg.slice_len(fine_at(step)) as i128;
    if quick {
        let s = s_at(0);
        let offs = [0, 1, -1, -h, h - 1, s, -(s + 1)];
        let mut v: Vec<u128> = offs.iter().filter(|o| (-h..h).contains(o)).map(|&o| at(0, 0, o)).collect();
        // Steps 1 and 2 too: a pipelining bug may only corrupt the step after next.
        let (s1, s2) = (s_at(1), s_at(2));
        v.extend([at(0, last, h - 1), at(1, 0, 0), at(1, 0, -(s1 + 1).min(h)), at(2, 0, 0), at(2, last, s2.min(h - 1))]);
        v.push(at(2, 0, -(s2 + 1).min(h)));
        return v;
    }

    let mut v = Vec::new();
    for step in 0..3 {
        let mut plan = cfg.step_plan(step % 2 == 1, fine_at(step));
        if step == 0 {
            plan.extend(cfg.prologue_plan());
        }
        let mut offs = vec![0, 1, -1, -h, h - 1];
        for b in plan.iter().flat_map(|d| [d.lo as i128, d.hi as i128]) {
            offs.extend([b, -b, b + 1, -(b + 1)]);
        }
        offs.retain(|o| (-h..h).contains(o));
        offs.sort();
        offs.dedup();
        v.extend(offs.iter().map(|&o| at(step, 0, o)));
        v.extend([at(step, last, 0), at(step, last, -h), at(step, last, h - 1)]);
    }
    v
}

/// For each position, plant the key base+pos, run the command buffers `cbs` (steps, fine)
/// and check that they report exactly that key and nothing else. `quick` runs only the steps
/// up to the planted key. Small grids barely load the GPU, so they run on several `Gpu`s in
/// parallel.
fn hit_tests(
    cfg: GpuConfig,
    positions: &[u128],
    cbs: &[(u32, bool)],
    secp: &secp256k1::Secp256k1<secp256k1::All>,
    quick: bool,
) -> Result<(), String> {
    let workers = if quick || cfg.threads > 4096 { 1 } else { 12 };
    let per = positions.len().div_ceil(workers).max(1);
    std::thread::scope(|s| {
        let handles: Vec<_> = positions.chunks(per).map(|ps| s.spawn(move || hit_tests_on(cfg, ps, cbs, secp, quick))).collect();
        handles.into_iter().try_for_each(|h| h.join().unwrap())
    })
}

fn hit_tests_on(
    cfg: GpuConfig,
    positions: &[u128],
    cbs: &[(u32, bool)],
    secp: &secp256k1::Secp256k1<secp256k1::All>,
    quick: bool,
) -> Result<(), String> {
    let mut g = Gpu::new(cfg)?;
    let base = random_key_in(1 << 70, 1 << 71);
    let (kps, h2) = (cfg.keys_per_step(), 2 * cfg.half as u128);
    let total: u32 = cbs.iter().map(|cb| cb.0).sum();
    for &pos in positions {
        let key = base + pos;
        let target = cpu_hash160(secp, key);
        g.set_base(base);
        let need = if quick { (pos / kps) as u32 + 1 } else { total };
        let mut found = Vec::new();
        let mut done = 0;
        for &(steps, fine) in cbs {
            let steps = steps.min(need - done);
            if steps == 0 {
                break;
            }
            let (hits, _) = g.run(steps, &target, false, fine)?;
            found.extend(hits.iter().map(|hit| g.hit_key(base + done as u128 * kps, hit)));
            done += steps;
        }
        if found != vec![key] {
            let (step, thread, off) = (pos / kps, pos % kps / h2, (pos % h2) as i128 - cfg.half as i128);
            return Err(format!(
                "hit test (slice {}, fine {}, fwd chunk {}, command buffers {cbs:?}) at step {step} thread \
                 {thread} offset {off}: expected [{key:#x}], GPU reported {found:x?}",
                cfg.slice, cfg.slice_len(true), cfg.fwd_chunk_len()
            ));
        }
    }
    Ok(())
}

/// The pipelined engine, one step per command buffer so several are in flight: it must find
/// a planted key exactly at duty 100% (2 in flight) and 50% (paced), with `Control::fine`
/// flipping between command buffers. A stop must return Interrupted at a whole number of
/// steps, counting the drained command buffers, with nothing left in flight; resuming from
/// there (coarse) must still find the key.
fn engine_test(cfg: GpuConfig, secp: &secp256k1::Secp256k1<secp256k1::All>) -> Result<(), String> {
    let mut g = Gpu::new(cfg)?;
    // Pacing compares GPU timestamps with host_time(): they must share a clock.
    let ticket = g.submit(1, &[0; 20], true)?;
    let b = g.wait(ticket)?;
    let lag = host_time() - b.gpu_end;
    if !(b.gpu_start > 0.0 && b.gpu_start <= b.gpu_end && (0.0..1.0).contains(&lag)) {
        return Err(format!("GPU timestamps {}..{} vs host clock {lag:+.3}s after", b.gpu_start, b.gpu_end));
    }

    let kps = cfg.keys_per_step();
    let steps = 24u128;
    let start = random_key_in(1 << 70, 1 << 71);
    let key = start + 17 * kps + random_key_in(0, kps);
    let target = cpu_hash160(secp, key);
    let ctl = Control::new(1.0);
    for duty in [1.0, 0.5] {
        ctl.set_full_duty(duty);
        let mut e = Engine::new(&mut g, &ctl, target);
        e.cb_target = Duration::ZERO;
        let mut calls = 0;
        let out = e.scan_range(start, steps * kps, &mut |_: &Progress| {
            // Switch slicing every few command buffers (the engine reads it before each submit).
            calls += 1;
            ctl.fine.store(calls % 3 != 0, Ordering::SeqCst);
        })?;
        if out != Outcome::Found(key) || e.gpu.in_flight() != 0 {
            return Err(format!("engine at duty {duty}: expected Found({key:#x}), got {out:x?}"));
        }
    }

    ctl.set_full_duty(1.0);
    let (mut calls, mut reported) = (0, 0u128);
    let mut e = Engine::new(&mut g, &ctl, target);
    e.cb_target = Duration::ZERO;
    let out = e.scan_range(start, steps * kps, &mut |pr: &Progress| {
        calls += 1;
        reported = pr.scanned;
        if calls == 3 {
            ctl.stop.store(true, Ordering::SeqCst);
        }
    })?;
    let scanned = match out {
        Outcome::Interrupted { scanned }
            if scanned == reported && scanned % kps == 0 && scanned >= 3 * kps && scanned < 17 * kps =>
        {
            scanned
        }
        _ => return Err(format!("engine stop: got {out:x?} after {calls} progress calls (last at {reported})")),
    };
    if e.gpu.in_flight() != 0 {
        return Err("engine stop: command buffers left in flight".into());
    }
    ctl.stop.store(false, Ordering::SeqCst);
    ctl.fine.store(false, Ordering::SeqCst);
    let out = e.scan_range(start + scanned, steps * kps - scanned, &mut |_: &Progress| {})?;
    if out != Outcome::Found(key) {
        return Err(format!("engine resume at step {}: expected Found({key:#x}), got {out:x?}", scanned / kps));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// verify

fn cmd_verify(from: u32, to: u32, window_bits: u32, cfg: GpuConfig) -> Result<(), String> {
    let mut gpu = open_gpu(cfg)?;
    let ctl = Control::new(1.0);
    ctl.set_full_duty(1.0);
    let mut failures = 0;
    for n in from..=to {
        let p = puzzles::get(n).ok_or("unknown puzzle")?;
        let Some(known) = p.key() else {
            log!("#{n}: not solved, skipping");
            continue;
        };
        let (lo, hi) = p.range();
        let (start, len, what) = if hi - lo <= 1u128 << window_bits {
            (lo, hi - lo, "full range".to_string())
        } else {
            let w = 1u128 << window_bits;
            let start = known.saturating_sub(random_key_in(0, w)).max(lo);
            (start, w, format!("2^{window_bits} window"))
        };
        // Alternate the slicing (fine / coarse) between puzzles, so both get exercised.
        let fine = n % 2 == 1;
        ctl.fine.store(fine, Ordering::Relaxed);
        let what = format!("{what}, {} slices", if fine { "fine" } else { "coarse" });
        let mut engine = Engine::new(&mut gpu, &ctl, p.hash160());
        let t0 = Instant::now();
        let outcome = engine.scan_range(start, len, &mut |_: &Progress| {})?;
        let secs = t0.elapsed().as_secs_f64();
        match outcome {
            Outcome::Found(k) if k == known => {
                // Keys are scanned in order, so everything below k was checked first.
                let checked = (k - start + 1) as f64;
                log!(
                    "#{n:<3} found 0x{k:x} in {secs:6.2}s  ({what}, {} keys before it, {})",
                    fmt_count(checked),
                    fmt_rate(checked / secs)
                )
            }
            Outcome::Found(k) => {
                failures += 1;
                log!("#{n}: FAIL - found 0x{k:x}, expected 0x{known:x}");
            }
            _ => {
                failures += 1;
                log!("#{n}: FAIL - key not found in {what}");
            }
        }
    }
    if failures > 0 {
        Err(format!("{failures} puzzle(s) failed"))
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// bench

/// Run the real engine (pipelining, duty pacing) on a random range for `seconds`.
fn cmd_bench(seconds: u64, duty: f64, fine: bool, cfg: GpuConfig) -> Result<(), String> {
    if !(0.05..=1.0).contains(&duty) {
        return Err("--duty must be between 0.05 and 1".into());
    }
    let mut gpu = open_gpu(cfg)?;
    let ctl = Control::new(1.0);
    ctl.set_full_duty(duty);
    ctl.fine.store(fine, Ordering::Relaxed);
    log!(
        "running the engine at {:.0}% GPU duty for {seconds}s, slices of {}",
        duty * 100.0,
        cfg.slice_len(fine)
    );

    let mut engine = Engine::new(&mut gpu, &ctl, [0u8; 20]);
    let start = Instant::now();
    let (mut gpu_secs, mut win_keys, mut win_gpu, mut last) = (0f64, 0u128, 0f64, Instant::now());
    let out = engine.scan_range(random_key_in(1 << 70, 1 << 71), 1 << 80, &mut |pr: &Progress| {
        gpu_secs += pr.gpu_time.as_secs_f64();
        win_keys += pr.batch_keys;
        win_gpu += pr.gpu_time.as_secs_f64();
        let dt = last.elapsed().as_secs_f64();
        if dt >= 3.0 {
            log!("  {} | GPU busy {:.1}%", fmt_rate(win_keys as f64 / dt), win_gpu * 100.0 / dt);
            (win_keys, win_gpu, last) = (0, 0.0, Instant::now());
        }
        if start.elapsed() >= Duration::from_secs(seconds) {
            ctl.stop.store(true, Ordering::SeqCst);
        }
    })?;
    let wall = start.elapsed().as_secs_f64();
    let Outcome::Interrupted { scanned } = out else {
        return Err("bench range ended unexpectedly".into());
    };
    let rate = scanned as f64 / wall;
    let range71 = 2f64.powi(70);
    log!(
        "average: {} | GPU busy {:.1}% (last few s: {:.1}%) | {} steps/command buffer",
        fmt_rate(rate),
        gpu_secs * 100.0 / wall,
        ctl.gpu_busy() * 100.0,
        engine.steps_per_cb
    );
    log!(
        "puzzle #71 at this rate: whole range {}, 50% chance {}, per year {:.2e} of the range",
        fmt_years(range71 / rate),
        fmt_years(range71 / rate / 2.0),
        rate * 365.25 * 86400.0 / range71
    );
    Ok(())
}

/// GPU time per dispatch of each kind, from command buffers that repeat one dispatch (GPU
/// timestamps, so it includes the gap between dispatches), and of whole steps, for the
/// normal and the fine slices.
fn cmd_profile(cfg: GpuConfig) -> Result<(), String> {
    let mut gpu = open_gpu(cfg)?;
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let pro = cfg.prologue_plan();
    let mut kinds = vec![("prologue forward chunk".to_string(), pro[0]), ("invert".to_string(), pro[pro.len() - 1])];
    for fine in [false, true] {
        let (even, odd) = (cfg.step_plan(false, fine), cfg.step_plan(true, fine));
        let n = even.len() - 1; // slices per step, then the inversion
        let name = |what: &str| format!("{} slice ({}), {what}", if fine { "fine" } else { "normal" }, cfg.slice_len(fine));
        kinds.push((name("first"), even[0]));
        if n >= 3 {
            kinds.extend([(name("middle, down"), even[n / 2]), (name("middle, up"), odd[n / 2])]);
        }
        kinds.push((name("last"), even[n - 1]));
    }
    gpu.set_base(random_key_in(1 << 70, 1 << 71));
    let t = gpu.submit(2, &[0; 20], false)?; // warm up
    gpu.wait(t)?;
    for (name, d) in kinds {
        let ms: Result<Vec<f64>, String> = (0..5).map(|_| gpu.time_dispatch(d, 8).map(|s| s * 1e3)).collect();
        log!("  {name:<32} {:6.2} ms", median(ms?));
    }
    for fine in [false, true] {
        gpu.set_base(random_key_in(1 << 70, 1 << 71));
        let t = gpu.submit(1, &[0; 20], fine)?; // prologue
        gpu.wait(t)?;
        let steps = 4;
        let per_step: Result<Vec<f64>, String> = (0..5)
            .map(|_| {
                let b = gpu.submit(steps, &[0; 20], fine).and_then(|t| gpu.wait(t))?;
                Ok((b.gpu_end - b.gpu_start) / steps as f64)
            })
            .collect();
        let sec = median(per_step?);
        log!(
            "  whole step, {} slices ({} dispatches) {:6.2} ms = {} at 100% GPU",
            if fine { "fine" } else { "normal" },
            gpu.dispatches_per_step(fine),
            sec * 1e3,
            fmt_rate(cfg.keys_per_step() as f64 / sec)
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// scan

fn lock_dir(dir: &Path) -> Result<File, String> {
    let f = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join("hunter.lock"))
        .map_err(|e| e.to_string())?;
    if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err(format!("another hunter is already using {}", dir.display()));
    }
    Ok(f)
}

fn handle_found(p: &puzzles::Puzzle, key: u128, dir: &Path, db: &db::Db) -> Result<PathBuf, String> {
    let path = dir.join(format!("FOUND-puzzle-{}.txt", p.n));
    let body = format!(
        "Puzzle #{n}\nAddress: {addr}\nPrivate key (hex): {key:064x}\nWIF (compressed): {wif}\nFound: {ts}\n\n\
         DO NOT broadcast a spend through the public mempool: it reveals the public key and\n\
         bots can recompute this small-range key within seconds and outbid you (RBF).\n\
         Submit the signed transaction privately to a mining pool instead.\n",
        n = p.n,
        addr = p.address,
        wif = puzzles::key_to_wif(key),
        ts = timestamp()
    );
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(&path)
        .map_err(|e| e.to_string())?;
    f.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
    db.record_found(p.n, p.address).map_err(|e| e.to_string())?;
    log!("*** FOUND THE KEY FOR PUZZLE #{} *** written to {}", p.n, path.display());
    let _ = std::process::Command::new("/usr/bin/osascript")
        .arg("-e")
        .arg(format!(
            "display notification \"Puzzle #{} solved - see {}\" with title \"puzzle-hunter\" sound name \"Glass\"",
            p.n,
            dir.display()
        ))
        .status();
    Ok(path)
}

fn cmd_scan(a: ScanArgs) -> Result<(), String> {
    let p = check_huntable(a.puzzle, a.allow_solved)?;
    let cfg = a.gpu.config();
    let kps_bits = cfg.keys_per_step().trailing_zeros();
    if a.chunk_bits < kps_bits || a.chunk_bits > p.n - 1 {
        return Err(format!("--chunk-bits must be between {kps_bits} and {}", p.n - 1));
    }

    let dir = data_dir_path(a.data_dir.clone());
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let _lock = lock_dir(&dir)?;
    let db = db::Db::open(&dir.join("progress.db")).map_err(|e| e.to_string())?;

    // Live status for the GUI, from the very start (GPU init + self-test take a few seconds).
    let ctl = Arc::new(Control::new(a.active_duty.clamp(0.0, 1.0)));
    ctl.set_full_duty(a.full_duty);
    let live = Arc::new(status::Live::new());
    let (lo, hi) = p.range();
    let (base_keys, base_secs) = db.stats(p.n).map_err(|e| e.to_string())?;
    let writer = Arc::new(std::sync::Mutex::new(status::StatusWriter::new(
        dir.join("status.json"),
        live.clone(),
        ctl.clone(),
        p.n,
        p.address,
        a.chunk_bits,
        (hi - lo) as f64,
        base_keys as f64,
        base_secs,
    )));
    let status_thread = status::spawn(writer.clone());
    {
        let (ctl, live) = (ctl.clone(), live.clone());
        ctrlc::set_handler(move || {
            if ctl.stop.swap(true, Ordering::SeqCst) {
                std::process::exit(130);
            }
            live.phase.store(status::PHASE_STOPPING, Ordering::SeqCst);
            eprintln!("\nstopping after the current batch (Ctrl-C again to force)...");
        })
        .map_err(|e| e.to_string())?;
    }

    let result = hunt(&a, &p, cfg, &dir, &db, &ctl, &live);
    let phase = match &result {
        Ok(true) => status::PHASE_FOUND,
        Ok(false) => status::PHASE_STOPPED,
        Err(e) => {
            *live.error.lock().unwrap() = Some(e.clone());
            status::PHASE_ERROR
        }
    };
    status::finish(&writer, status_thread, phase);
    result.map(|_| ())
}

/// The scan loop proper. Returns Ok(true) if the key was found.
fn hunt(
    a: &ScanArgs,
    p: &puzzles::Puzzle,
    cfg: GpuConfig,
    dir: &Path,
    db: &db::Db,
    ctl: &Arc<Control>,
    live: &Arc<status::Live>,
) -> Result<bool, String> {
    let mut gpu = open_gpu(cfg)?;
    selftest(cfg, true)?;

    let base = governor::Settings {
        policy: a.mode.unwrap_or(if a.active_duty > 0.0 { governor::Policy::Auto } else { governor::Policy::IdleOnly }),
        active_duty: a.active_duty.clamp(0.0, 1.0),
        idle_after: a.idle_after,
        run_on_battery: a.run_on_battery,
        keep_awake: a.keep_awake,
        full_duty: a.full_duty.clamp(0.05, 1.0),
        ..Default::default()
    };
    // Without the governor: always full speed, control.json ignored.
    let mut _awake = governor::KeepAwake::new();
    let governor = if a.no_governor {
        _awake.set(a.keep_awake);
        ctl.set_info("always", "governor off (--no-governor)".into());
        None
    } else {
        Some(governor::spawn(ctl.clone(), base, dir.to_path_buf()))
    };
    let stop_governor = |g: Option<std::thread::JoinHandle<()>>| {
        ctl.stop.store(true, Ordering::SeqCst);
        if let Some(g) = g {
            let _ = g.join();
        }
    };

    let (lo, hi) = p.range();
    let bits = a.chunk_bits;
    let chunk_size = 1u128 << bits;
    let num_chunks = ((hi - lo) >> bits) as u64;
    let mut resume: VecDeque<(u64, u128)> = db.unfinished(p.n, bits).map_err(|e| e.to_string())?.into();
    log!(
        "hunting puzzle #{} ({}) | {} chunks of 2^{} keys | {} partial chunk(s) to resume",
        p.n, p.address, num_chunks, bits, resume.len()
    );
    if !ctl.stopped() {
        live.phase.store(status::PHASE_SCANNING, Ordering::SeqCst);
    }

    let mut engine = Engine::new(&mut gpu, ctl, p.hash160());
    let session_start = Instant::now();
    let mut session_keys = 0u128;
    let mut rng = rand::thread_rng();
    let mut result = Ok(false);

    while !ctl.stopped() {
        let (chunk, done) = match resume.pop_front() {
            Some(c) => c,
            None => loop {
                let c = rng.gen_range(0..num_chunks);
                if !db.is_known(p.n, bits, c).map_err(|e| e.to_string())? {
                    break (c, 0);
                }
            },
        };
        if done >= chunk_size {
            db.checkpoint(p.n, bits, chunk, chunk_size, true).map_err(|e| e.to_string())?;
            continue;
        }
        db.checkpoint(p.n, bits, chunk, done, false).map_err(|e| e.to_string())?;
        live.chunk_id.store(chunk, Ordering::Relaxed);
        live.chunk_done.store(done as u64, Ordering::Relaxed);
        let chunk_start = lo + ((chunk as u128) << bits);
        log!(
            "chunk {chunk} [{:#x} ..] {}",
            chunk_start,
            if done > 0 { format!("resuming at {:.1}%", done as f64 * 100.0 / chunk_size as f64) } else { String::new() }
        );

        let mut last_ckpt = Instant::now();
        let mut last_report = Instant::now();
        let (mut win_keys, mut stat_keys, mut stat_secs) = (0u128, 0u128, 0f64);
        let mut ckpt_err = None;
        let outcome = engine.scan_range(chunk_start + done, chunk_size - done, &mut |pr: &Progress| {
            session_keys += pr.batch_keys;
            win_keys += pr.batch_keys;
            stat_keys += pr.batch_keys;
            stat_secs += pr.gpu_time.as_secs_f64();
            live.session_keys.fetch_add(pr.batch_keys as u64, Ordering::Relaxed);
            live.gpu_nanos.fetch_add(pr.gpu_time.as_nanos() as u64, Ordering::Relaxed);
            live.chunk_done.store((done + pr.scanned) as u64, Ordering::Relaxed);
            if last_ckpt.elapsed() >= Duration::from_secs(30) {
                let r = db
                    .checkpoint(p.n, bits, chunk, done + pr.scanned, false)
                    .and_then(|_| db.add_stats(p.n, stat_keys, stat_secs));
                if let Err(e) = r {
                    ckpt_err = Some(e.to_string());
                }
                stat_keys = 0;
                stat_secs = 0.0;
                last_ckpt = Instant::now();
            }
            if last_report.elapsed() >= Duration::from_secs(a.report_secs) {
                let mode = ctl.mode.load(Ordering::Relaxed);
                log!(
                    "{} | chunk {:.1}% | session {} keys | {}",
                    fmt_rate(win_keys as f64 / last_report.elapsed().as_secs_f64()),
                    (done + pr.scanned) as f64 * 100.0 / chunk_size as f64,
                    fmt_count(session_keys as f64),
                    governor::mode_name(mode)
                );
                win_keys = 0;
                last_report = Instant::now();
            }
        });
        if let Some(e) = ckpt_err {
            log!("warning: checkpoint failed: {e}");
        }
        let save = |done_now: u128, finished: bool| -> Result<(), String> {
            db.checkpoint(p.n, bits, chunk, done_now, finished)
                .and_then(|_| db.add_stats(p.n, stat_keys, stat_secs))
                .map_err(|e| e.to_string())
        };
        match outcome {
            Ok(Outcome::Found(key)) => {
                save(chunk_size, false)?;
                let path = handle_found(p, key, dir, db)?;
                *live.found_file.lock().unwrap() = Some(path.display().to_string());
                result = Ok(true);
                ctl.stop.store(true, Ordering::SeqCst);
            }
            Ok(Outcome::Completed) => {
                save(chunk_size, true)?;
                log!("chunk {chunk} finished");
            }
            Ok(Outcome::Interrupted { scanned }) => {
                save(done + scanned, false)?;
                log!("chunk {chunk} saved at {:.1}%", (done + scanned) as f64 * 100.0 / chunk_size as f64);
            }
            Err(e) => {
                result = Err(e);
                ctl.stop.store(true, Ordering::SeqCst);
            }
        }
    }

    stop_governor(governor);
    let secs = session_start.elapsed().as_secs_f64();
    log!(
        "session: {} keys in {:.0}s (avg {} wall-clock)",
        fmt_count(session_keys as f64),
        secs,
        fmt_rate(session_keys as f64 / secs.max(1e-9))
    );
    result
}
