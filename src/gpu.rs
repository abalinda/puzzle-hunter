//! Metal host side: compiles the kernels, owns the GPU buffers, seeds the per-thread centre
//! points (with libsecp256k1 on the CPU) and runs steps as sequences of short dispatches.
//!
//! A step is never one long dispatch: a GPU thread that runs for ~100 ms keeps the window
//! server's render work off the shader cores and the UI stutters. Instead each step is H/slice
//! slices plus an inversion, each a few ms long, encoded back to back. The steps are
//! software-pipelined (kernel.metal, "Kernels"): each slice of step s also does step s+1's
//! forward pass over its indices, which costs less than separate forward dispatches.
//! That makes the GPU state between command buffers depend on how many steps ran since
//! `set_base` (`StepState`): the first command buffer after it starts with a prologue (step
//! 0's forward pass and inversion), and the slices alternate direction from step to step.
//! The slice length may change from one command buffer to the next (`fine`: shorter slices
//! while someone may be looking at the screen); the state doesn't depend on it.
//!
//! Several command buffers may be in flight at once (`submit` / `wait`); they share the
//! centre and scratch buffers, which is safe because command buffers on one queue execute in
//! order. Only the small hit buffers are per command buffer (a ring of `SLOTS`).

// objc 0.2's msg_send! expands to cfg(feature = "cargo-clippy"), which newer rustc flags.
#![allow(unexpected_cfgs)]

use metal::*;
use objc::rc::autoreleasepool;
use objc::runtime::Object;
use objc::{msg_send, sel, sel_impl};
use secp256k1::{All, PublicKey, Secp256k1, SecretKey};
use std::ffi::{c_char, c_void, CStr};
use std::mem::size_of;

const KERNEL_SRC: &str = include_str!("kernel.metal");
pub const MAX_HITS: usize = 64;
/// Hit buffers, one per command buffer in flight (the engine keeps at most 2 in flight).
pub const SLOTS: usize = 3;
/// A slot is [hit count, 3 x pad] followed by MAX_HITS x [thread, step, offset, pad].
const SLOT_HITS_OFFSET: u64 = 16;
const SLOT_BYTES: u64 = SLOT_HITS_OFFSET + MAX_HITS as u64 * 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    nthreads: u32,
    half: u32,
    step: u32,
    lo: u32,
    hi: u32,
    desc: u32,
    debug: u32,
    target: [u32; 5],
}

#[derive(Clone, Copy, Debug)]
pub struct GpuConfig {
    /// T: number of GPU threads (each owns one centre point). Power of two.
    pub threads: u32,
    /// H: each thread checks 2H consecutive keys per step. Power of two.
    pub half: u32,
    /// Threads per threadgroup (0 = pipeline maximum).
    pub threadgroup: u32,
    /// Indices per slice dispatch (each checks 2 keys per thread and does one forward-pass
    /// multiply for the next step). Must divide H.
    pub slice: u32,
    /// Indices per slice in `fine` command buffers (capped at `slice`): shorter dispatches,
    /// less UI latency, ~2.5% less throughput. Must divide H.
    pub fine_slice: u32,
    /// Forward-pass indices per prologue dispatch (0 = auto).
    pub fwd_chunk: u32,
}

impl Default for GpuConfig {
    fn default() -> Self {
        GpuConfig { threads: 1 << 16, half: 256, threadgroup: 0, slice: 16, fine_slice: 8, fwd_chunk: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Prologue only: part of step 0's forward pass.
    Forward = 0,
    /// The next step's inversion (and its next centre).
    Invert = 1,
    /// Backward slice of this step fused with the next step's forward pass.
    Slice = 2,
}

const KERNEL_NAMES: [&str; 3] = ["scan_forward", "scan_invert", "scan_slice"];

/// One dispatch: the kernel and the index range [lo, hi) it covers; slices walk it downward
/// if `desc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispatch {
    pub phase: Phase,
    pub lo: u32,
    pub hi: u32,
    pub desc: bool,
}

/// Where the per-thread GPU state stands between command buffers (host bookkeeping, reset by
/// `set_base`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepState {
    /// The current step's forward pass and inversion are done (false until the prologue ran).
    pub primed: bool,
    /// An odd number of steps ran since `set_base`: the next step's slices ascend.
    pub odd: bool,
}

impl GpuConfig {
    /// Keys covered by one step of all threads: T * 2H.
    pub fn keys_per_step(&self) -> u128 {
        self.threads as u128 * 2 * self.half as u128
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.threads.is_power_of_two() || !self.half.is_power_of_two() {
            return Err("threads and half must be powers of two".into());
        }
        for s in [self.slice, self.fine_slice] {
            if s == 0 || self.half % s != 0 {
                return Err(format!("slice {s} must divide H = {}", self.half));
            }
        }
        Ok(())
    }

    /// Indices per slice in a coarse or fine command buffer.
    pub fn slice_len(&self, fine: bool) -> u32 {
        if fine { self.fine_slice.min(self.slice) } else { self.slice }
    }

    /// Forward-pass indices per prologue dispatch. 0 = auto: a forward index costs about 1/8
    /// of a slice index (one multiply vs. nine plus two hashes, measured 10.3 ms vs 90 ms per
    /// step), so chunks of ~8 slices make forward dispatches about as long as slices.
    pub fn fwd_chunk_len(&self) -> u32 {
        let n = self.half + 1;
        if self.fwd_chunk != 0 {
            return self.fwd_chunk.min(n);
        }
        let chunks = ((n as f64 / (8.0 * self.slice as f64)).round() as u32).max(1);
        n.div_ceil(chunks)
    }

    /// Run once after `set_base`: step 0's forward pass over i = 0..=H (ascending, S last) in
    /// chunks, then step 0's inversion.
    pub fn prologue_plan(&self) -> Vec<Dispatch> {
        let h = self.half;
        let chunk = self.fwd_chunk_len();
        let mut plan = Vec::new();
        let mut lo = 0;
        while lo <= h {
            let hi = (lo + chunk).min(h + 1);
            plan.push(Dispatch { phase: Phase::Forward, lo, hi, desc: false });
            lo = hi;
        }
        plan.push(Dispatch { phase: Phase::Invert, lo: 0, hi: 0, desc: false });
        plan
    }

    /// One step (`odd`: an odd number of steps since `set_base`), in execution order: H/slice
    /// slices that walk i = H-1..0 on even steps and 0..H-1 on odd ones (this step's backward
    /// order = the next step's forward order), then the next step's inversion.
    pub fn step_plan(&self, odd: bool, fine: bool) -> Vec<Dispatch> {
        let (h, s) = (self.half, self.slice_len(fine));
        let mut plan: Vec<Dispatch> =
            (0..h / s).map(|k| Dispatch { phase: Phase::Slice, lo: k * s, hi: (k + 1) * s, desc: !odd }).collect();
        if !odd {
            plan.reverse();
        }
        plan.push(Dispatch { phase: Phase::Invert, lo: 0, hi: 0, desc: false });
        plan
    }

    /// The dispatches of a command buffer of `steps` steps starting from `state`, each with
    /// its step index within the command buffer; advances `state`.
    pub fn cb_plan(&self, state: &mut StepState, steps: u32, fine: bool) -> Vec<(u32, Dispatch)> {
        let mut plan = Vec::new();
        if !state.primed {
            plan.extend(self.prologue_plan().into_iter().map(|d| (0, d)));
            state.primed = true;
        }
        for step in 0..steps {
            plan.extend(self.step_plan(state.odd, fine).into_iter().map(|d| (step, d)));
            state.odd = !state.odd;
        }
        plan
    }
}

/// A match reported by the GPU, relative to the command buffer it was found in.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub thread: u32,
    pub step: u32,
    pub offset: i32,
}

/// A submitted command buffer. Must be passed to `Gpu::wait` (that frees its hit slot).
pub struct Ticket {
    cb: CommandBuffer,
    slot: usize,
    steps: u32,
}

/// Result of a finished command buffer. Times are GPUStartTime / GPUEndTime (seconds, same
/// clock as `host_time`).
pub struct Batch {
    pub hits: Vec<Hit>,
    pub steps: u32,
    pub gpu_start: f64,
    pub gpu_end: f64,
}

/// Host clock in the domain of GPUStartTime / GPUEndTime (mach_absolute_time, in seconds).
pub fn host_time() -> f64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

pub struct Gpu {
    pub cfg: GpuConfig,
    pub device_name: String,
    queue: CommandQueue,
    pipes: [ComputePipelineState; 3],
    /// Threadgroup size used for each pipeline, and each pipeline's maximum.
    tg: [u64; 3],
    max_tg: [u64; 3],
    /// State of the step pipeline after the command buffers encoded so far.
    state: StepState,
    device: Device,
    cx: Buffer,
    cy: Buffer,
    gtab: Buffer,
    chain: Buffer,
    accb: Buffer,
    accf: Buffer,
    nx: Buffer,
    ny: Buffer,
    slots: Vec<Buffer>,
    busy: [bool; SLOTS],
    dbg: Buffer,
    secp: Secp256k1<All>,
}

/// 128-bit scalar -> affine point as two little-endian 8x32-bit limb arrays.
pub fn point_limbs(secp: &Secp256k1<All>, k: u128) -> ([u32; 8], [u32; 8]) {
    let sk = SecretKey::from_slice(&crate::puzzles::key_to_bytes32(k)).expect("valid scalar");
    let raw = PublicKey::from_secret_key(secp, &sk).serialize_uncompressed();
    let limbs = |be: &[u8]| {
        let mut l = [0u32; 8];
        for (i, limb) in l.iter_mut().enumerate() {
            let off = 32 - 4 * (i + 1);
            *limb = u32::from_be_bytes(be[off..off + 4].try_into().unwrap());
        }
        l
    };
    (limbs(&raw[1..33]), limbs(&raw[33..65]))
}

impl Gpu {
    pub fn new(cfg: GpuConfig) -> Result<Gpu, String> {
        cfg.validate()?;
        autoreleasepool(|| {
            let device = Device::system_default().ok_or("no Metal device found")?;
            let opts = CompileOptions::new();
            // HUNTER_KERNEL=path lets you experiment with kernel variants without rebuilding.
            let src = match std::env::var("HUNTER_KERNEL") {
                Ok(path) => std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?,
                Err(_) => KERNEL_SRC.to_string(),
            };
            let lib = device.new_library_with_source(&src, &opts)?;
            let pipe = |name: &str| -> Result<ComputePipelineState, String> {
                let func = lib.get_function(name, None).map_err(|e| format!("{name}: {e}"))?;
                device.new_compute_pipeline_state_with_function(&func)
            };
            let pipes = [pipe(KERNEL_NAMES[0])?, pipe(KERNEL_NAMES[1])?, pipe(KERNEL_NAMES[2])?];
            let max_tg = pipes.each_ref().map(|p| p.max_total_threads_per_threadgroup());
            let tg = max_tg.map(|m| if cfg.threadgroup == 0 { m } else { (cfg.threadgroup as u64).min(m) });

            let shared = MTLResourceOptions::StorageModeShared;
            let t = cfg.threads as u64;
            let h = cfg.half as u64;
            let buf = |bytes: u64| device.new_buffer(bytes.max(4), shared);
            let gpu = Gpu {
                cfg,
                device_name: device.name().to_string(),
                queue: device.new_command_queue(),
                cx: buf(t * 8 * 4),
                cy: buf(t * 8 * 4),
                gtab: buf((h + 1) * 16 * 4),
                chain: buf((h + 1) * 8 * t * 4),
                accb: buf(t * 8 * 4),
                accf: buf(t * 8 * 4),
                nx: buf(t * 8 * 4),
                ny: buf(t * 8 * 4),
                slots: (0..SLOTS).map(|_| buf(SLOT_BYTES)).collect(),
                busy: [false; SLOTS],
                dbg: buf(4),
                tg,
                max_tg,
                state: StepState::default(),
                pipes,
                device,
                secp: Secp256k1::new(),
            };
            gpu.write_table();
            Ok(gpu)
        })
    }

    /// Smallest threadgroup size used by any of the pipelines.
    pub fn threadgroup_size(&self) -> u64 {
        *self.tg.iter().min().unwrap()
    }

    /// Per-pipeline maxTotalThreadsPerThreadgroup, e.g. "forward 1024, invert 1024, slice 512".
    pub fn pipeline_info(&self) -> String {
        let names = ["forward", "invert", "slice"];
        names.iter().zip(self.max_tg).map(|(n, m)| format!("{n} {m}")).collect::<Vec<_>>().join(", ")
    }

    /// Dispatches per step (in steady state, i.e. without the prologue).
    pub fn dispatches_per_step(&self, fine: bool) -> usize {
        self.cfg.step_plan(false, fine).len()
    }

    /// Command buffers submitted and not yet waited for.
    pub fn in_flight(&self) -> usize {
        self.busy.iter().filter(|&&b| b).count()
    }

    /// Table of i*G for i = 1..=H followed by S = (T*2H)*G, each as x||y limbs.
    fn write_table(&self) {
        let h = self.cfg.half as usize;
        let tab = self.gtab.contents() as *mut u32;
        let tab = unsafe { std::slice::from_raw_parts_mut(tab, (h + 1) * 16) };
        for i in 0..=h {
            let k = if i < h { (i + 1) as u128 } else { self.cfg.keys_per_step() };
            let (x, y) = point_limbs(&self.secp, k);
            tab[i * 16..i * 16 + 8].copy_from_slice(&x);
            tab[i * 16 + 8..i * 16 + 16].copy_from_slice(&y);
        }
    }

    /// Seed thread t with centre key  base + t*2H + H, so one step covers
    /// [base, base + T*2H) contiguously. Uses all CPU cores (~65k scalar mults). The next
    /// command buffer starts with the prologue. Nothing may be in flight: the GPU reads
    /// these buffers.
    pub fn set_base(&mut self, base: u128) {
        assert_eq!(self.in_flight(), 0, "set_base while command buffers are in flight");
        self.state = StepState::default();
        let t_count = self.cfg.threads as usize;
        let h2 = 2 * self.cfg.half as u128;
        let half = self.cfg.half as u128;
        let cx = unsafe { std::slice::from_raw_parts_mut(self.cx.contents() as *mut u32, t_count * 8) };
        let cy = unsafe { std::slice::from_raw_parts_mut(self.cy.contents() as *mut u32, t_count * 8) };

        let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let per = t_count.div_ceil(workers);
        let secp = &self.secp;
        let points: Vec<([u32; 8], [u32; 8])> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|w| {
                    s.spawn(move || {
                        let lo = w * per;
                        let hi = ((w + 1) * per).min(t_count);
                        (lo..hi)
                            .map(|t| point_limbs(secp, base + t as u128 * h2 + half))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        for (t, (x, y)) in points.iter().enumerate() {
            for limb in 0..8 {
                cx[limb * t_count + t] = x[limb];
                cy[limb * t_count + t] = y[limb];
            }
        }
    }

    /// Encode `steps` steps from the current centres into one command buffer and commit it,
    /// with the fine or the normal slice length. Returns immediately; the centres advance on
    /// the GPU, in submission order.
    pub fn submit(&mut self, steps: u32, target: &[u8; 20], fine: bool) -> Result<Ticket, String> {
        self.commit(steps, target, false, fine)
    }

    fn commit(&mut self, steps: u32, target: &[u8; 20], debug: bool, fine: bool) -> Result<Ticket, String> {
        let slot = self.busy.iter().position(|&b| !b).ok_or("all hit slots are in flight")?;
        let plan = self.cfg.cb_plan(&mut self.state, steps, fine);
        self.encode(&plan, slot, target, debug, steps)
    }

    /// Encode the dispatches (step index within the command buffer, dispatch) into one command
    /// buffer using hit slot `slot`, and commit it.
    fn encode(&mut self, plan: &[(u32, Dispatch)], slot: usize, target: &[u8; 20], debug: bool, steps: u32) -> Result<Ticket, String> {
        unsafe { *(self.slots[slot].contents() as *mut u32) = 0 };
        let mut tw = [0u32; 5];
        for (i, w) in tw.iter_mut().enumerate() {
            *w = u32::from_le_bytes(target[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let base = Params {
            nthreads: self.cfg.threads,
            half: self.cfg.half,
            step: 0,
            lo: 0,
            hi: 0,
            desc: 0,
            debug: debug as u32,
            target: tw,
        };
        let cb = autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            // Bindings persist across pipeline changes, so bind once (layout: kernel.metal).
            let shared = [&self.cx, &self.cy, &self.gtab, &self.chain, &self.accb, &self.nx, &self.ny];
            for (i, b) in shared.into_iter().enumerate() {
                enc.set_buffer(i as u64, Some(b), 0);
            }
            enc.set_buffer(7, Some(&self.slots[slot]), 0);
            enc.set_buffer(8, Some(&self.slots[slot]), SLOT_HITS_OFFSET);
            enc.set_buffer(10, Some(&self.dbg), 0);
            enc.set_buffer(11, Some(&self.accf), 0);
            let grid = MTLSize::new(self.cfg.threads as u64, 1, 1);
            for &(step, d) in plan {
                let k = d.phase as usize;
                let p = Params { step, lo: d.lo, hi: d.hi, desc: d.desc as u32, ..base };
                enc.set_compute_pipeline_state(&self.pipes[k]);
                enc.set_bytes(9, size_of::<Params>() as u64, &p as *const Params as *const c_void);
                enc.dispatch_threads(grid, MTLSize::new(self.tg[k], 1, 1));
            }
            enc.end_encoding();
            cb.commit();
            cb.to_owned()
        });
        self.busy[slot] = true;
        Ok(Ticket { cb, slot, steps })
    }

    /// Block until a submitted command buffer has finished; return its hits and GPU times.
    pub fn wait(&mut self, t: Ticket) -> Result<Batch, String> {
        t.cb.wait_until_completed();
        self.busy[t.slot] = false;
        let cb: &CommandBufferRef = &t.cb;
        check_completed(cb)?;
        let (gpu_start, gpu_end): (f64, f64) = unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };

        let words = unsafe { std::slice::from_raw_parts(self.slots[t.slot].contents() as *const u32, SLOT_BYTES as usize / 4) };
        let n = words[0] as usize;
        let raw = &words[SLOT_HITS_OFFSET as usize / 4..];
        let hits = (0..n.min(MAX_HITS))
            .map(|i| Hit { thread: raw[i * 4], step: raw[i * 4 + 1], offset: raw[i * 4 + 2] as i32 })
            .collect();
        Ok(Batch { hits, steps: t.steps, gpu_start, gpu_end })
    }

    /// Run `steps` steps from the current centres (which then advance) and wait. Returns raw
    /// hits. With `debug`, also returns the first HASH160 word of every key in the batch,
    /// indexed by (key - batch_start).
    pub fn run(&mut self, steps: u32, target: &[u8; 20], debug: bool, fine: bool) -> Result<(Vec<Hit>, Vec<u32>), String> {
        let dbg_len = steps as u64 * self.cfg.keys_per_step() as u64;
        if debug {
            if self.dbg.length() < dbg_len * 4 {
                self.dbg = self.device.new_buffer(dbg_len * 4, MTLResourceOptions::StorageModeShared);
            }
            // Clear it, so a key the kernel skips can't pass with a stale word.
            unsafe { std::ptr::write_bytes(self.dbg.contents() as *mut u32, 0xff, dbg_len as usize) };
        }
        let ticket = self.commit(steps, target, debug, fine)?;
        let batch = self.wait(ticket)?;
        let dbg = if debug {
            unsafe { std::slice::from_raw_parts(self.dbg.contents() as *const u32, dbg_len as usize) }.to_vec()
        } else {
            Vec::new()
        };
        Ok((batch.hits, dbg))
    }

    /// Profiling: GPU seconds per dispatch of `d`, from one command buffer that runs it `reps`
    /// times back to back. This scrambles the per-thread state: call `set_base` before scanning.
    pub fn time_dispatch(&mut self, d: Dispatch, reps: u32) -> Result<f64, String> {
        let slot = self.busy.iter().position(|&b| !b).ok_or("all hit slots are in flight")?;
        self.state = StepState::default();
        let t = self.encode(&vec![(0, d); reps as usize], slot, &[0; 20], false, 0)?;
        let b = self.wait(t)?;
        Ok((b.gpu_end - b.gpu_start) / reps as f64)
    }

    /// Key for a hit, given the key at which the batch's first step started.
    pub fn hit_key(&self, batch_start: u128, hit: &Hit) -> u128 {
        hit_key(&self.cfg, batch_start, hit)
    }

    pub fn secp(&self) -> &Secp256k1<All> {
        &self.secp
    }
}

/// Key for a hit: thread t's centre in step s is batch_start + s*T*2H + t*2H + H.
pub fn hit_key(cfg: &GpuConfig, batch_start: u128, hit: &Hit) -> u128 {
    let kps = cfg.keys_per_step();
    let h = cfg.half as i128;
    let k = batch_start as i128 + hit.step as i128 * kps as i128 + hit.thread as i128 * 2 * h + h + hit.offset as i128;
    k as u128
}

/// Err with the status and the command buffer's error description unless it completed.
fn check_completed(cb: &CommandBufferRef) -> Result<(), String> {
    let status = cb.status();
    if status == MTLCommandBufferStatus::Completed {
        return Ok(());
    }
    let detail = autoreleasepool(|| unsafe {
        let err: *mut Object = msg_send![cb, error];
        if err.is_null() {
            return String::new();
        }
        let desc: *mut Object = msg_send![err, localizedDescription];
        let s: *const c_char = if desc.is_null() { std::ptr::null() } else { msg_send![desc, UTF8String] };
        if s.is_null() { String::new() } else { format!(": {}", CStr::from_ptr(s).to_string_lossy()) }
    });
    Err(format!("GPU command buffer failed: {status:?}{detail}"))
}

/// HASH160 of the compressed public key for `k`, computed independently on the CPU.
pub fn cpu_hash160(secp: &Secp256k1<All>, k: u128) -> [u8; 20] {
    use ripemd::Ripemd160;
    use sha2::{Digest, Sha256};
    let sk = SecretKey::from_slice(&crate::puzzles::key_to_bytes32(k)).expect("valid scalar");
    let pk = PublicKey::from_secret_key(secp, &sk).serialize();
    Ripemd160::digest(Sha256::digest(pk)).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expand a step plan into the slice indices it visits, in order, and check its shape.
    fn slice_visits(cfg: &GpuConfig, odd: bool, fine: bool) -> Vec<u32> {
        let plan = cfg.step_plan(odd, fine);
        let (last, slices) = plan.split_last().unwrap();
        assert_eq!(last.phase, Phase::Invert, "a step ends with the next step's inversion");
        let len = cfg.slice_len(fine);
        assert_eq!(slices.len() as u32, cfg.half / len);
        let mut v = Vec::new();
        for d in slices {
            assert_eq!((d.phase, d.desc, d.hi - d.lo), (Phase::Slice, !odd, len));
            if d.desc {
                v.extend((d.lo..d.hi).rev());
            } else {
                v.extend(d.lo..d.hi);
            }
        }
        // The kernel's first / last slice tests (centre check, S and centre move).
        let first = |d: &Dispatch| if d.desc { d.hi == cfg.half } else { d.lo == 0 };
        let last = |d: &Dispatch| if d.desc { d.lo == 0 } else { d.hi == cfg.half };
        assert!(first(&slices[0]) && last(slices.last().unwrap()));
        assert_eq!(slices.iter().filter(|d| first(d)).count() + slices.iter().filter(|d| last(d)).count(), 2);
        v
    }

    const CONFIGS: [(u32, u32, u32); 7] = [(256, 16, 0), (256, 4, 86), (256, 256, 1), (8, 1, 3), (2, 2, 0), (256, 1, 257), (2, 1, 1)];

    /// A test config: the fine slice is half the normal one (or equal when that is 1).
    fn config(half: u32, slice: u32, fwd_chunk: u32) -> GpuConfig {
        GpuConfig { half, slice, fine_slice: (slice / 2).max(1), fwd_chunk, ..GpuConfig::default() }
    }

    #[test]
    fn plans_visit_every_index_once_in_order() {
        for (half, slice, fwd_chunk) in CONFIGS {
            let cfg = config(half, slice, fwd_chunk);
            cfg.validate().unwrap();
            // Even steps walk down, odd steps up (the next step's forward order), either slicing.
            for fine in [false, true] {
                assert_eq!(slice_visits(&cfg, false, fine), (0..half).rev().collect::<Vec<_>>(), "{cfg:?}");
                assert_eq!(slice_visits(&cfg, true, fine), (0..half).collect::<Vec<_>>(), "{cfg:?}");
            }
            // Prologue: step 0's forward pass 0..=H ascending in chunks, then the inversion.
            let pro = cfg.prologue_plan();
            let (inv, fwd) = pro.split_last().unwrap();
            assert_eq!(inv.phase, Phase::Invert);
            assert!(fwd.iter().all(|d| d.phase == Phase::Forward && !d.desc));
            let idx: Vec<u32> = fwd.iter().flat_map(|d| d.lo..d.hi).collect();
            assert_eq!(idx, (0..=half).collect::<Vec<_>>());
            assert_eq!(fwd.len() as u32, (half + 1).div_ceil(cfg.fwd_chunk_len()));
        }
        // Defaults: prologue of 2 forward chunks (129 + 128) + 1 invert; 16 slices + 1 invert per step.
        assert_eq!(GpuConfig::default().fwd_chunk_len(), 129);
        assert_eq!(GpuConfig::default().prologue_plan().len(), 3);
        assert_eq!(GpuConfig::default().step_plan(false, false).len(), 17);
        // Fine: 32 slices of 8 + 1 invert. A fine slice longer than the normal one is capped.
        assert_eq!(GpuConfig::default().step_plan(true, true).len(), 33);
        assert_eq!(GpuConfig { slice: 4, ..GpuConfig::default() }.slice_len(true), 4);
    }

    #[test]
    fn prologue_only_after_set_base_and_parity_alternates() {
        let cfg = config(8, 4, 0);
        let pro = cfg.prologue_plan();
        let mut st = StepState::default();
        let mut total = 0;
        // Fine and coarse command buffers mixed: the parity carries over either way.
        for (steps, fine) in [(1, false), (2, true), (3, false), (1, true), (4, true), (1, false)] {
            let plan = cfg.cb_plan(&mut st, steps, fine);
            let expect_pro = total == 0;
            let body = if expect_pro { &plan[pro.len()..] } else { &plan[..] };
            assert_eq!(expect_pro, plan.len() > body.len());
            assert!(body.iter().all(|(_, d)| d.phase != Phase::Forward), "no prologue without set_base");
            let per = cfg.step_plan(false, fine).len();
            assert_eq!(body.len(), steps as usize * per);
            for (k, chunk) in body.chunks(per).enumerate() {
                let odd = (total + k) % 2 == 1;
                let want: Vec<(u32, Dispatch)> = cfg.step_plan(odd, fine).into_iter().map(|d| (k as u32, d)).collect();
                assert_eq!(chunk, &want[..], "step {} of the range", total + k);
            }
            total += steps as usize;
            assert_eq!(st, StepState { primed: true, odd: total % 2 == 1 });
        }
        // set_base resets the state: prologue again, even parity.
        st = StepState::default();
        let plan = cfg.cb_plan(&mut st, 1, true);
        assert_eq!(&plan[..pro.len()], &pro.iter().map(|&d| (0, d)).collect::<Vec<_>>()[..]);
    }

    /// The kernels' data flow for one thread, over the field mod 2^61-1 instead of secp256k1:
    /// same chain slots, accf / accb / nx and index orders as kernel.metal, with dx_i =
    /// tab_i - c. Every inverse the backward pass derives must be right, and each step must
    /// check every offset -H..H-1 exactly once.
    struct Mock {
        h: u32,
        c: u64,
        n: u64,
        chain: Vec<u64>,
        accb: u64,
        accf: u64,
        checked: Vec<(u32, i32)>,
    }

    const P: u64 = (1 << 61) - 1;
    fn mul(a: u64, b: u64) -> u64 {
        (a as u128 * b as u128 % P as u128) as u64
    }
    fn inv(a: u64) -> u64 {
        let (mut r, mut b, mut e) = (1, a, P - 2);
        while e > 0 {
            if e & 1 == 1 {
                r = mul(r, b);
            }
            b = mul(b, b);
            e >>= 1;
        }
        r
    }

    impl Mock {
        fn tab(i: u32) -> u64 {
            (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) % P
        }
        fn dx(i: u32, c: u64) -> u64 {
            (Self::tab(i) + P - c) % P
        }
        fn set_base(&mut self, c: u64) {
            self.c = c;
        }
        fn run(&mut self, step: u32, d: Dispatch) {
            let h = self.h;
            match d.phase {
                Phase::Forward => {
                    let mut acc = if d.lo == 0 { 1 } else { self.accf };
                    for i in d.lo..d.hi {
                        self.chain[i as usize] = acc;
                        acc = mul(acc, Self::dx(i, self.c));
                    }
                    self.accf = acc;
                }
                Phase::Invert => {
                    let mut iv = inv(self.accf);
                    assert_eq!(mul(mul(iv, self.chain[h as usize]), Self::dx(h, self.c)), 1, "1/dx_H");
                    iv = mul(iv, Self::dx(h, self.c));
                    self.accb = iv;
                    self.n = mul(self.c, 3) + 7; // stands in for x(C + S)
                }
                Phase::Slice => {
                    let first = if d.desc { d.hi == h } else { d.lo == 0 };
                    let last = if d.desc { d.lo == 0 } else { d.hi == h };
                    let (mut iv, mut acc) = (self.accb, if first { 1 } else { self.accf });
                    if first {
                        self.checked.push((step, 0));
                    }
                    for k in d.lo..d.hi {
                        let i = if d.desc { d.lo + d.hi - 1 - k } else { k };
                        let di = mul(iv, self.chain[i as usize]);
                        assert_eq!(mul(di, Self::dx(i, self.c)), 1, "1/dx_{i} in step {step}");
                        iv = mul(iv, Self::dx(i, self.c));
                        self.chain[i as usize] = acc;
                        acc = mul(acc, Self::dx(i, self.n));
                        self.checked.push((step, -(i as i32 + 1)));
                        if i + 1 < h {
                            self.checked.push((step, i as i32 + 1));
                        }
                    }
                    if last {
                        self.chain[h as usize] = acc;
                        acc = mul(acc, Self::dx(h, self.n));
                        self.c = self.n;
                    } else {
                        self.accb = iv;
                    }
                    self.accf = acc;
                }
            }
        }
    }

    #[test]
    fn pipelined_inversion_algebra() {
        for (half, slice, fwd_chunk) in CONFIGS {
            let cfg = config(half, slice, fwd_chunk);
            let mut m = Mock { h: half, c: 0, n: 0, chain: vec![0; half as usize + 1], accb: 0, accf: 0, checked: vec![] };
            // Two ranges; the second set_base comes after an odd number of steps. Command
            // buffers switch between fine and coarse slices before even and odd steps.
            let (c, f) = (false, true);
            let ranges = [(12345u64, &[(1u32, c), (2, f), (1, c), (3, f), (2, f)][..]), (777, &[(2, c), (1, f), (2, c)])];
            for (base, cbs) in ranges {
                m.set_base(base);
                let mut st = StepState::default(); // what Gpu::set_base does
                let mut centres = vec![base];
                for &(steps, fine) in cbs {
                    m.checked.clear();
                    for (step, d) in cfg.cb_plan(&mut st, steps, fine) {
                        m.run(step, d);
                    }
                    let mut want: Vec<(u32, i32)> =
                        (0..steps).flat_map(|s| (-(half as i32)..half as i32).map(move |o| (s, o))).collect();
                    want.sort();
                    m.checked.sort();
                    assert_eq!(m.checked, want, "{cfg:?}: every key of every step once");
                    for _ in 0..steps {
                        let c = *centres.last().unwrap();
                        centres.push(mul(c, 3) + 7);
                    }
                    assert_eq!(m.c, *centres.last().unwrap(), "centre after the command buffer");
                }
            }
        }
    }

    #[test]
    fn slices_must_divide_half() {
        assert!(GpuConfig { slice: 3, ..GpuConfig::default() }.validate().is_err());
        assert!(GpuConfig { slice: 0, ..GpuConfig::default() }.validate().is_err());
        assert!(GpuConfig { slice: 512, ..GpuConfig::default() }.validate().is_err());
        assert!(GpuConfig { slice: 256, ..GpuConfig::default() }.validate().is_ok());
        assert!(GpuConfig { fine_slice: 3, ..GpuConfig::default() }.validate().is_err());
        assert!(GpuConfig { fine_slice: 0, ..GpuConfig::default() }.validate().is_err());
    }

    #[test]
    fn hit_key_arithmetic() {
        let cfg = GpuConfig { threads: 4, half: 8, ..GpuConfig::default() };
        let kps = cfg.keys_per_step(); // 64
        let at = |thread, step, offset| hit_key(&cfg, 1000, &Hit { thread, step, offset });
        assert_eq!(at(0, 0, -8), 1000); // first key of the batch
        assert_eq!(at(0, 0, 0), 1008); // thread 0's centre
        assert_eq!(at(0, 0, 7), 1015);
        assert_eq!(at(1, 0, -8), 1016); // groups are contiguous across threads
        assert_eq!(at(3, 0, 7), 1000 + kps - 1); // last key of the step
        assert_eq!(at(0, 1, -8), 1000 + kps); // next step continues right after
        assert_eq!(at(3, 2, 7), 1000 + 3 * kps - 1);
    }
}
