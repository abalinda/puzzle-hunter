//! CPU key scanner: the GPU kernel's algorithm (batch.rs) on CPU threads, with field
//! arithmetic on 4 x 64-bit limbs (field.rs) and HASH160 on the ARMv8 SHA-256 instructions
//! plus NEON (hash.rs).
//!
//! Work split. The range is cut into batches of 2H keys (one centre each) and the batches
//! into blocks of `block_batches`. Workers claim blocks in ascending order from a shared
//! counter, seed a centre with libsecp256k1 and walk the block batch by batch, publishing
//! how many batches of their current block are done. Blocks are disjoint contiguous
//! sub-ranges and faster cores simply claim more of them (P- and E-cores mix freely).
//!
//! Contiguous prefix. Every block below the claim counter is finished or held by exactly one
//! worker, so the keys checked contiguously from `start` are
//!     min( claimed blocks * block_batches,  min over held blocks (block * block_batches + done) )
//! batches (computed under the scheduler lock). On a stop each worker finishes its current
//! batch (~0.2 ms) and leaves its block held, so `Interrupted { scanned }` is exactly that
//! prefix: everything below it was checked, and work done above it (at most one partial block
//! per other worker) is simply redone on resume.
//!
//! Every candidate is re-verified with gpu::cpu_hash160 (libsecp256k1 + sha2 + ripemd)
//! before it becomes `Found`.

pub mod batch;
pub mod field;
pub mod hash;
pub mod selftest;

pub use crate::engine::Outcome;
use crate::gpu::cpu_hash160;
use batch::{Dbg, Table, Walker};
use hash::Hasher;
use secp256k1::Secp256k1;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Default H: 2H = 2048 keys per batch (one inversion each). Table (64 B per k) and chain
/// (32 B per k) take 96 KB, which fits a P-core's 128 KB L1D. Measured (`hunter cpu-bench
/// --half-log2`): one thread 13.7-14.1 M keys/s for H = 2^9 .. 2^13 (13.2 at 2^8), 14
/// threads best at 2^9 / 2^10 (~140 M), 2^11 ~5% lower.
pub const DEFAULT_HALF: u32 = 1024;
/// Default batches per claimed block: 2^18 keys, ~20 ms on a P-core.
pub const DEFAULT_BLOCK_BATCHES: u64 = 128;

/// Scheduling class of the worker threads. Measured with 14 threads on an M4 Pro (10P+4E),
/// otherwise idle: normal and low ~130 M keys/s, utility ~50-57 M (macOS runs utility-QoS
/// work at reduced throughput), background ~7 M with 4 threads (E-cores only, low clock).
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Priority {
    /// Unchanged (inherits the caller's).
    Normal,
    /// Default QoS (full clock, any core) but the pthread scheduling priority lowered by 10
    /// (`ps -M` shows the workers at 16 instead of 31), like `nice`: threads at default
    /// priority, such as the GPU feeder, and the UI (user-interactive QoS) preempt them.
    Low,
    /// QoS "utility": below default-QoS threads, but macOS also runs it at reduced
    /// throughput when many threads use it.
    Utility,
    /// QoS "background": efficiency cores only, lowest priority.
    Background,
}

#[derive(Clone, Copy)]
pub struct Opts<'a> {
    pub threads: usize,
    /// H: each batch checks 2H keys. Power of two >= 4.
    pub half: u32,
    pub block_batches: u64,
    pub priority: Priority,
    /// Use the portable hash code even if the SHA instructions are available.
    pub portable: bool,
    /// Debug hook: first HASH160 word of each key at dbg[key - start].
    pub dbg: Option<&'a [AtomicU32]>,
    /// Tests: don't stop at a verified hit (finish the range, then return Found).
    pub keep_going: bool,
    /// Tests: every candidate key (before verification), in no particular order.
    pub candidates: Option<&'a Mutex<Vec<u128>>>,
    /// Keys checked per worker (benchmarks). Needs at least `threads` entries.
    pub counters: Option<&'a [AtomicU64]>,
}

impl Default for Opts<'_> {
    fn default() -> Self {
        Opts {
            threads: default_threads(),
            half: DEFAULT_HALF,
            block_batches: DEFAULT_BLOCK_BATCHES,
            priority: Priority::Low,
            portable: false,
            dbg: None,
            keep_going: false,
            candidates: None,
            counters: None,
        }
    }
}

pub fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// Scan [start, start + len), rounded up to whole batches of 2H keys, on `threads` threads
/// at `Priority::Low`. `progress` is called (on this thread) with the number of keys from
/// `start` that are fully checked, whole batches, whenever that number grows.
pub fn scan_range(
    start: u128,
    len: u128,
    target: &[u8; 20],
    threads: usize,
    stop: &AtomicBool,
    progress: &mut dyn FnMut(u128),
) -> Outcome {
    scan_range_opts(start, len, target, &Opts { threads, ..Opts::default() }, stop, progress)
}

/// The precomputed table for H, shared by all scans.
pub fn table(half: u32) -> Arc<Table> {
    static CACHE: Mutex<Vec<Arc<Table>>> = Mutex::new(Vec::new());
    let mut cache = CACHE.lock().unwrap();
    if let Some(t) = cache.iter().find(|t| t.half == half) {
        return t.clone();
    }
    let t = Arc::new(Table::new(&Secp256k1::new(), half));
    cache.push(t.clone());
    t
}

struct Sched {
    /// Next block to claim.
    next: u128,
    /// Block each worker holds (unfinished), if any.
    held: Vec<Option<u128>>,
    /// Workers still running.
    running: usize,
    found: Option<u128>,
}

struct Shared<'a> {
    sched: Mutex<Sched>,
    wake: Condvar,
    /// Batches done of each worker's held block (reset to 0 under the lock when claiming).
    done: Vec<AtomicU64>,
    /// A verified hit (stops the workers unless keep_going).
    found: AtomicBool,
    stop: &'a AtomicBool,
    start: u128,
    total: u128, // batches
    nblocks: u128,
    bb: u128, // batches per block
}

impl Shared<'_> {
    /// Batches checked contiguously from the start (see the module comment).
    fn prefix(&self, st: &Sched) -> u128 {
        let mut p = st.next.min(self.nblocks) * self.bb;
        for (w, held) in st.held.iter().enumerate() {
            if let Some(b) = held {
                p = p.min(b * self.bb + self.done[w].load(Ordering::Acquire) as u128);
            }
        }
        p.min(self.total)
    }

    fn halted(&self, keep_going: bool) -> bool {
        self.stop.load(Ordering::Relaxed) || (!keep_going && self.found.load(Ordering::Relaxed))
    }
}

pub fn scan_range_opts(
    start: u128,
    len: u128,
    target: &[u8; 20],
    opts: &Opts,
    stop: &AtomicBool,
    progress: &mut dyn FnMut(u128),
) -> Outcome {
    assert!(start >= 1, "key 0 is not a valid private key");
    let tab = table(opts.half);
    let bk = 2 * opts.half as u128; // keys per batch
    let total = len.div_ceil(bk);
    let bb = opts.block_batches.max(1) as u128;
    let nblocks = total.div_ceil(bb);
    // Keys (and batch centres) stay below 2^127: valid scalars, and centre +- offset fits i128.
    assert!(
        total.checked_mul(bk).and_then(|n| start.checked_add(n)).is_some_and(|end| end <= 1 << 127),
        "range must end at or below 2^127"
    );
    let threads = opts.threads.clamp(1, 1024).min(nblocks.clamp(1, 1024) as usize);
    if let Some(c) = opts.counters {
        assert!(c.len() >= threads, "need a counter per thread");
    }
    let hasher = if opts.portable { Hasher::portable() } else { Hasher::new() };
    let secp = Secp256k1::new();
    let sh = Shared {
        sched: Mutex::new(Sched { next: 0, held: vec![None; threads], running: threads, found: None }),
        wake: Condvar::new(),
        done: (0..threads).map(|_| AtomicU64::new(0)).collect(),
        found: AtomicBool::new(false),
        stop,
        start,
        total,
        nblocks,
        bb,
    };

    std::thread::scope(|s| {
        for w in 0..threads {
            let (sh, tab, secp) = (&sh, &*tab, &secp);
            std::thread::Builder::new()
                .name(format!("cpu-worker-{w}"))
                .spawn_scoped(s, move || worker(w, sh, tab, secp, hasher, target, opts))
                .expect("spawn CPU worker");
        }
        let mut reported = 0u128;
        loop {
            let st = sh.lock();
            let running = st.running;
            let st = if running > 0 { sh.wake.wait_timeout(st, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0 } else { st };
            let p = sh.prefix(&st);
            drop(st);
            if p > reported {
                reported = p;
                progress((p * bk).min(len));
            }
            if running == 0 {
                break;
            }
        }
    });

    let st = sh.lock();
    if let Some(k) = st.found {
        return Outcome::Found(k);
    }
    let p = sh.prefix(&st);
    if p >= total {
        Outcome::Completed
    } else {
        Outcome::Interrupted { scanned: p * bk }
    }
}

impl Shared<'_> {
    /// The scheduler state, also after a worker panicked while holding the lock (its held
    /// block then stays unfinished, so the prefix stays correct).
    fn lock(&self) -> std::sync::MutexGuard<'_, Sched> {
        self.sched.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Counts a worker out when it returns or unwinds, so the coordinator never waits forever.
struct Exit<'a, 'b>(&'a Shared<'b>);

impl Drop for Exit<'_, '_> {
    fn drop(&mut self) {
        self.0.lock().running -= 1;
        self.0.wake.notify_all();
    }
}

fn worker(w: usize, sh: &Shared, tab: &Table, secp: &Secp256k1<secp256k1::All>, hasher: Hasher, target: &[u8; 20], opts: &Opts) {
    let _exit = Exit(sh);
    set_priority(opts.priority);
    let bk = 2 * tab.half as u128;
    let mut walker = Walker::new(tab, hasher, target);
    let mut hits = Vec::new();
    let dbg = opts.dbg.map(|words| Dbg { words, start: sh.start });
    loop {
        // Claim the next block (or leave).
        let block = {
            let mut st = sh.lock();
            if sh.halted(opts.keep_going) || st.next >= sh.nblocks {
                return;
            }
            let b = st.next;
            st.next += 1;
            sh.done[w].store(0, Ordering::Release);
            st.held[w] = Some(b);
            b
        };
        let first = block * sh.bb;
        let n = sh.bb.min(sh.total - first);
        walker.seed(secp, sh.start + first * bk);
        let mut j = 0u128;
        while j < n {
            if sh.halted(opts.keep_going) {
                // Leave the block held with j batches done: the prefix stops there.
                return;
            }
            hits.clear();
            walker.batch(secp, &mut hits, dbg);
            for &k in &hits {
                if let Some(c) = opts.candidates {
                    c.lock().unwrap().push(k);
                }
                if cpu_hash160(secp, k) == *target {
                    let mut st = sh.lock();
                    st.found = Some(st.found.map_or(k, |f| f.min(k)));
                    sh.found.store(true, Ordering::SeqCst);
                    sh.wake.notify_all();
                } else {
                    eprintln!("warning: CPU scanner reported a hit that failed verification: {k:#x}");
                }
            }
            j += 1;
            // Release: a hit in this batch (above) is recorded before the batch counts as done.
            sh.done[w].store(j as u64, Ordering::Release);
            if let Some(c) = opts.counters {
                c[w].fetch_add(bk as u64, Ordering::Relaxed);
            }
        }
        sh.lock().held[w] = None;
    }
}

/// Apply `p` to the calling thread.
pub fn set_priority(p: Priority) {
    #[cfg(target_os = "macos")]
    {
        // <pthread/qos.h> and <pthread.h>; not in the libc crate for Apple targets.
        #[repr(C)]
        struct SchedParam {
            sched_priority: i32,
            opaque: [u8; 4],
        }
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
            fn pthread_getschedparam(thread: libc::pthread_t, policy: *mut i32, param: *mut SchedParam) -> i32;
            fn pthread_setschedparam(thread: libc::pthread_t, policy: i32, param: *const SchedParam) -> i32;
        }
        const QOS_CLASS_UTILITY: u32 = 0x11;
        const QOS_CLASS_BACKGROUND: u32 = 0x09;
        // SAFETY: plain calls on the current thread with valid pointers.
        let rc = unsafe {
            match p {
                Priority::Normal => 0,
                Priority::Low => {
                    let me = libc::pthread_self();
                    let mut policy = 0;
                    let mut param = SchedParam { sched_priority: 0, opaque: [0; 4] };
                    let rc = pthread_getschedparam(me, &mut policy, &mut param);
                    if rc == 0 {
                        param.sched_priority = (param.sched_priority - 10).max(libc::sched_get_priority_min(policy));
                        pthread_setschedparam(me, policy, &param)
                    } else {
                        rc
                    }
                }
                Priority::Utility => pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0),
                Priority::Background => pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0),
            }
        };
        if rc != 0 {
            eprintln!("warning: could not set CPU worker priority {p:?}: error {rc}");
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        // Per-thread nice on Linux (setpriority on the calling thread's id).
        let nice = match p {
            Priority::Normal => return,
            Priority::Low | Priority::Utility => 10,
            Priority::Background => 19,
        };
        unsafe {
            libc::setpriority(libc::PRIO_PROCESS, 0, nice);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    fn opts<'a>() -> Opts<'a> {
        Opts { threads: 3, half: 8, block_batches: 3, priority: Priority::Normal, ..Opts::default() }
    }

    /// Every key of a small scan (H = 8: 16-key batches, blocks of 3) against libsecp256k1.
    #[test]
    fn small_scan_matches_libsecp() {
        let secp = Secp256k1::new();
        let start = rand::thread_rng().gen_range(1u128 << 70..1 << 71);
        let len = 50 * 16 + 5; // rounded up to 51 batches
        let words: Vec<AtomicU32> = (0..51 * 16).map(|_| AtomicU32::new(0)).collect();
        let stop = AtomicBool::new(false);
        let mut last = 0;
        let out = scan_range_opts(start, len, &[0; 20], &Opts { dbg: Some(&words), ..opts() }, &stop, &mut |p| last = p);
        assert_eq!(out, Outcome::Completed);
        assert_eq!(last, len);
        for (i, w) in words.iter().enumerate() {
            let h = cpu_hash160(&secp, start + i as u128);
            assert_eq!(w.load(Ordering::Relaxed), u32::from_le_bytes(h[..4].try_into().unwrap()), "key start + {i}");
        }
    }

    #[test]
    fn planted_keys_are_found_exactly() {
        let secp = Secp256k1::new();
        let start = rand::thread_rng().gen_range(1u128 << 70..1 << 71);
        let len = 20 * 16;
        for pos in [0, 1, 7, 8, 9, 15, 16, 47, 48, 49, len - 1] {
            let key = start + pos;
            let cands = Mutex::new(Vec::new());
            let stop = AtomicBool::new(false);
            let o = Opts { keep_going: true, candidates: Some(&cands), ..opts() };
            let out = scan_range_opts(start, len, &cpu_hash160(&secp, key), &o, &stop, &mut |_| {});
            assert_eq!(out, Outcome::Found(key), "position {pos}");
            assert_eq!(cands.into_inner().unwrap(), vec![key], "position {pos}");
        }
    }

    #[test]
    fn stopped_before_start_is_interrupted_at_zero() {
        let stop = AtomicBool::new(true);
        let mut calls = 0;
        let out = scan_range_opts(1 << 40, 1 << 20, &[0; 20], &opts(), &stop, &mut |_| calls += 1);
        assert_eq!((out, calls), (Outcome::Interrupted { scanned: 0 }, 0));
    }
}
