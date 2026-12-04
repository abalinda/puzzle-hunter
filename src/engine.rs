//! Drives the GPU over a key range: pipelined command buffers, duty-cycle pacing from GPU
//! timestamps, hit verification and pausing.
//!
//! UI responsiveness comes from the short dispatches (see gpu.rs), not from gaps; `Control::fine`
//! picks the shorter (fine) slices while someone may be looking at the screen. The duty
//! cycle only limits how much of the GPU we take: at d >= FULL_DUTY two command buffers are
//! kept in flight so the GPU never waits for the host; below it one is in flight and the GPU
//! is left idle between them so that busy / (busy + idle) = d, measured with GPU timestamps.

use crate::gpu::{cpu_hash160, host_time, Gpu, Ticket};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::Duration;

pub const MODE_FULL: u8 = 0;
pub const MODE_THROTTLE: u8 = 1;
pub const MODE_PAUSE: u8 = 2;

/// Default cap on GPU busy time in MODE_FULL (the user asked for "~95%").
pub const DEFAULT_FULL_DUTY: f64 = 0.95;
/// Duties at or above this run unpaced, with two command buffers in flight.
pub const FULL_DUTY: f64 = 0.999;

pub struct Control {
    pub stop: AtomicBool,
    /// MODE_FULL / MODE_THROTTLE / MODE_PAUSE, set by the governor.
    pub mode: AtomicU8,
    /// Someone may be looking at the screen: use the fine (shorter) slices, for UI latency.
    /// Set by the governor (false while the user is away); read before every submit.
    pub fine: AtomicBool,
    /// Fraction of wall time the GPU may be busy in MODE_THROTTLE (0..1], as f64 bits.
    duty_bits: AtomicU64,
    /// Fraction of wall time the GPU may be busy in MODE_FULL (0.05..1], as f64 bits.
    full_duty_bits: AtomicU64,
    /// Measured share of recent wall time the GPU spent on our work, as f64 bits.
    busy_bits: AtomicU64,
    /// (policy name, human-readable reason for the current mode), for status.json.
    info: Mutex<(String, String)>,
}

impl Control {
    pub fn new(throttle_duty: f64) -> Control {
        Control {
            stop: AtomicBool::new(false),
            mode: AtomicU8::new(MODE_FULL),
            fine: AtomicBool::new(true),
            duty_bits: AtomicU64::new(throttle_duty.to_bits()),
            full_duty_bits: AtomicU64::new(DEFAULT_FULL_DUTY.to_bits()),
            busy_bits: AtomicU64::new(0f64.to_bits()),
            info: Mutex::new((String::new(), "starting".into())),
        }
    }
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
    pub fn throttle_duty(&self) -> f64 {
        f64::from_bits(self.duty_bits.load(Ordering::Relaxed))
    }
    pub fn set_throttle_duty(&self, d: f64) {
        self.duty_bits.store(d.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }
    /// GPU busy cap in MODE_FULL.
    pub fn full_duty(&self) -> f64 {
        f64::from_bits(self.full_duty_bits.load(Ordering::Relaxed))
    }
    pub fn set_full_duty(&self, d: f64) {
        self.full_duty_bits.store(d.clamp(0.05, 1.0).to_bits(), Ordering::Relaxed);
    }
    /// The duty cycle to apply right now; None when paused.
    pub fn effective_duty(&self) -> Option<f64> {
        match self.mode.load(Ordering::Relaxed) {
            MODE_PAUSE => None,
            MODE_THROTTLE => Some(self.throttle_duty().max(0.01)),
            _ => Some(self.full_duty()),
        }
    }
    /// Achieved GPU busy fraction over the last few seconds (0 while paused), from GPU
    /// timestamps. Updated after every command buffer.
    pub fn gpu_busy(&self) -> f64 {
        f64::from_bits(self.busy_bits.load(Ordering::Relaxed))
    }
    fn set_gpu_busy(&self, f: f64) {
        self.busy_bits.store(f.to_bits(), Ordering::Relaxed);
    }
    pub fn set_info(&self, policy: &str, reason: String) {
        *self.info.lock().unwrap() = (policy.to_string(), reason);
    }
    pub fn info(&self) -> (String, String) {
        self.info.lock().unwrap().clone()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Found(u128),
    Completed,
    /// Stopped early; `scanned` keys from the range start are done (whole steps).
    Interrupted { scanned: u128 },
}

pub struct Progress {
    /// Keys finished so far in this range (from its start).
    pub scanned: u128,
    /// Keys finished by the last command buffer.
    pub batch_keys: u128,
    /// GPU busy time of the last command buffer (GPUEndTime - GPUStartTime).
    pub gpu_time: Duration,
}

/// Pacing for d < FULL_DUTY, one command buffer in flight. After a command buffer that kept
/// the GPU busy for b seconds the GPU owes an idle gap of b(1-d)/d. We submit the next one at
/// host time  gpu_end + gap - latency, where latency (submit -> GPUStartTime, including sleep
/// overshoot) is a running estimate, and carry each gap's measured error into the next gap,
/// so the long-run busy fraction is exact even when the estimate is off.
#[derive(Default)]
pub struct Pacer {
    latency: f64,
    carry: f64,
}

impl Pacer {
    pub fn owed_gap(busy: f64, d: f64) -> f64 {
        busy * (1.0 - d) / d
    }
    /// Host time at which to submit, given the previous command buffer's GPU end time and
    /// the gap it owes.
    pub fn deadline(&self, prev_end: f64, owed: f64) -> f64 {
        prev_end + (owed + self.carry).max(0.0) - self.latency
    }
    /// After a paced command buffer has run: `owed` is the gap it was paced for, `gap` the
    /// measured GPU idle time before it, `latency` its GPUStartTime minus the planned submit time.
    pub fn record(&mut self, owed: f64, gap: f64, latency: f64) {
        // At most one gap's worth of catch-up either way (e.g. after a long host stall).
        self.carry = (self.carry + owed - gap).clamp(-owed, owed);
        let latency = latency.clamp(0.0, 0.05);
        self.latency = if self.latency == 0.0 { latency } else { 0.8 * self.latency + 0.2 * latency };
    }
}

/// Exponentially weighted (~3 s) share of wall time the GPU spent on our command buffers.
#[derive(Default)]
pub struct BusyMeter {
    busy: f64,
    span: f64,
    last_end: Option<f64>,
}

impl BusyMeter {
    const TAU: f64 = 3.0;
    /// Add a finished command buffer; returns (its busy time excluding any overlap with the
    /// previous one, the updated busy fraction).
    pub fn add(&mut self, start: f64, end: f64) -> (f64, f64) {
        let from = self.last_end.map_or(start, |e| e.min(end));
        let busy = (end - start.max(from)).max(0.0);
        let span = (end - from).max(0.0);
        let k = (-span / Self::TAU).exp();
        self.busy = self.busy * k + busy;
        self.span = self.span * k + span;
        self.last_end = Some(end);
        (busy, if self.span > 0.0 { self.busy / self.span } else { 0.0 })
    }
    /// Forget the last end time (after a pause the idle time is not ours to count).
    pub fn reset(&mut self) {
        *self = BusyMeter::default();
    }
}

struct InFlight {
    ticket: Ticket,
    /// Key at which this command buffer's first step starts.
    first_key: u128,
    /// For a paced command buffer: the gap it owed and its planned submit time (host clock).
    paced: Option<(f64, f64)>,
}

pub struct Engine<'a> {
    pub gpu: &'a mut Gpu,
    pub ctl: &'a Control,
    pub target: [u8; 20],
    /// Steps per command buffer; adapted so each takes about `cb_target` of GPU time. The
    /// length doesn't affect UI latency (dispatches are short); it sets how fast stop/pause
    /// and duty changes take effect.
    pub steps_per_cb: u32,
    pub cb_target: Duration,
    pacer: Pacer,
    meter: BusyMeter,
    /// GPU end time and busy time of the last finished command buffer (None after a pause).
    prev: Option<(f64, f64)>,
}

impl<'a> Engine<'a> {
    pub fn new(gpu: &'a mut Gpu, ctl: &'a Control, target: [u8; 20]) -> Self {
        Engine {
            gpu,
            ctl,
            target,
            steps_per_cb: 1,
            cb_target: Duration::from_millis(100),
            pacer: Pacer::default(),
            meter: BusyMeter::default(),
            prev: None,
        }
    }

    /// Scan [start, start + len), rounded up to whole steps of T*2H keys.
    pub fn scan_range(
        &mut self,
        start: u128,
        len: u128,
        on_progress: &mut dyn FnMut(&Progress),
    ) -> Result<Outcome, String> {
        self.gpu.set_base(start);
        let mut q = VecDeque::new();
        let res = self.pump(start, len.div_ceil(self.gpu.cfg.keys_per_step()), &mut q, on_progress);
        // Drain whatever is still in flight (after Found or an error): the next set_base
        // writes buffers those command buffers use.
        for f in q.drain(..) {
            let _ = self.gpu.wait(f.ticket);
        }
        res
    }

    fn pump(
        &mut self,
        start: u128,
        total: u128,
        q: &mut VecDeque<InFlight>,
        on_progress: &mut dyn FnMut(&Progress),
    ) -> Result<Outcome, String> {
        let kps = self.gpu.cfg.keys_per_step();
        let (mut submitted, mut done) = (0u128, 0u128); // steps
        loop {
            // Top up the pipeline unless stopping. Mode and duty are re-read before every
            // submission, so control changes apply within one command buffer.
            if submitted < total && !self.ctl.stopped() {
                match self.ctl.effective_duty() {
                    None if q.is_empty() => {
                        self.prev = None;
                        self.meter.reset();
                        self.ctl.set_gpu_busy(0.0);
                        std::thread::sleep(Duration::from_millis(500));
                        continue;
                    }
                    None => {} // paused: just drain
                    Some(d) => {
                        let depth = if d >= FULL_DUTY { 2 } else { 1 };
                        if q.len() < depth {
                            let paced = match (depth, self.prev) {
                                (1, Some((end, busy))) => match self.pace(end, busy) {
                                    Some(p) => Some(p),
                                    None => continue, // stop, pause or duty change: re-evaluate
                                },
                                _ => None,
                            };
                            let n = (self.steps_per_cb as u128).min(total - submitted) as u32;
                            let fine = self.ctl.fine.load(Ordering::Relaxed);
                            let ticket = self.gpu.submit(n, &self.target, fine)?;
                            q.push_back(InFlight { ticket, first_key: start + submitted * kps, paced });
                            submitted += n as u128;
                            continue;
                        }
                    }
                }
            }

            let Some(f) = q.pop_front() else { break };
            let b = self.gpu.wait(f.ticket)?;
            if let (Some((owed, planned)), Some((prev_end, _))) = (f.paced, self.prev) {
                self.pacer.record(owed, b.gpu_start - prev_end, b.gpu_start - planned);
            }
            let (busy, frac) = self.meter.add(b.gpu_start, b.gpu_end);
            self.ctl.set_gpu_busy(frac);
            self.prev = Some((b.gpu_end, busy));

            for hit in &b.hits {
                let k = self.gpu.hit_key(f.first_key, hit);
                if cpu_hash160(self.gpu.secp(), k) == self.target {
                    return Ok(Outcome::Found(k));
                }
                eprintln!("warning: GPU reported a hit that failed CPU verification: {hit:?} -> {k:#x}");
            }
            done += b.steps as u128;
            on_progress(&Progress {
                scanned: done * kps,
                batch_keys: b.steps as u128 * kps,
                gpu_time: Duration::from_secs_f64(busy),
            });

            // Adapt the command buffer length toward the target GPU time.
            let per_step = busy / b.steps as f64;
            if per_step > 0.0 {
                let want = (self.cb_target.as_secs_f64() / per_step).round();
                self.steps_per_cb = (want as u32).clamp(1, 256);
            }
        }
        Ok(if done >= total { Outcome::Completed } else { Outcome::Interrupted { scanned: done * kps } })
    }

    /// Wait until the next command buffer is due under the current duty cycle (one in flight,
    /// the previous one ended on the GPU at `prev_end` after `busy` seconds of work). Returns
    /// (owed gap, planned submit time), or None if stop, pause or a switch to full duty
    /// interrupted the wait.
    fn pace(&self, prev_end: f64, busy: f64) -> Option<(f64, f64)> {
        let mut slept = false;
        loop {
            let d = self.ctl.effective_duty().filter(|&d| d < FULL_DUTY && !self.ctl.stopped())?;
            let owed = Pacer::owed_gap(busy, d);
            let deadline = self.pacer.deadline(prev_end, owed);
            let now = host_time();
            if now >= deadline {
                // Measure latency from the deadline if we slept, so oversleeping is learned too.
                return Some((owed, if slept { deadline } else { now }));
            }
            std::thread::sleep(Duration::from_secs_f64((deadline - now).min(0.02)));
            slept = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulate paced command buffers against a fake GPU: each runs `busy` seconds and starts
    /// `lat` after its submit (+ jitter); the host oversleeps a little. The achieved busy
    /// fraction must converge to d.
    fn simulate(d: f64, busy: f64, lat: f64, overshoot: f64) -> f64 {
        let mut p = Pacer::default();
        let (mut t_end, mut total_busy, mut total_idle) = (0.0f64, 0.0, 0.0);
        let mut host = 0.0005; // host wakes 0.5 ms after the GPU finishes
        for i in 0..200 {
            let owed = Pacer::owed_gap(busy, d);
            let deadline = p.deadline(t_end, owed);
            let planned = deadline.max(host);
            let submit = if deadline > host { deadline + overshoot } else { host };
            let jitter = if i % 3 == 0 { 0.0002 } else { 0.0 };
            let start = submit + lat + jitter;
            p.record(owed, start - t_end, start - planned);
            if i >= 20 {
                total_idle += start - t_end;
                total_busy += busy;
            }
            t_end = start + busy;
            host = t_end + 0.0005;
        }
        total_busy / (total_busy + total_idle)
    }

    #[test]
    fn pacing_hits_the_duty_cycle() {
        for d in [0.25, 0.5, 0.75, 0.9, 0.95] {
            for (busy, lat, over) in [(0.1, 0.0003, 0.0001), (0.1, 0.002, 0.001), (0.03, 0.001, 0.0)] {
                let got = simulate(d, busy, lat, over);
                assert!((got - d).abs() < 0.005, "d {d} busy {busy} lat {lat}: got {got}");
            }
        }
        // The plain gap formula: busy / (busy + gap) = d.
        let g = Pacer::owed_gap(0.1, 0.8);
        assert!((0.1 / (0.1 + g) - 0.8).abs() < 1e-12);
    }

    #[test]
    fn busy_meter() {
        let mut m = BusyMeter::default();
        // Back to back: 100% busy.
        let mut t = 100.0;
        for _ in 0..50 {
            let (b, f) = m.add(t, t + 0.1);
            assert!((b - 0.1).abs() < 1e-9 && (f - 1.0).abs() < 1e-9);
            t += 0.1;
        }
        // 0.1 s on, 0.1 s off converges to 50%.
        for _ in 0..200 {
            t += 0.1;
            m.add(t, t + 0.1);
            t += 0.1;
        }
        let (_, f) = m.add(t + 0.1, t + 0.2);
        assert!((f - 0.5).abs() < 0.01, "{f}");
        // Overlap with the previous command buffer is not double counted.
        let (b, _) = m.add(t + 0.15, t + 0.3);
        assert!((b - 0.1).abs() < 1e-9);
        m.reset();
        let (_, f) = m.add(1000.0, 1000.1);
        assert!((f - 1.0).abs() < 1e-9);
    }
}
