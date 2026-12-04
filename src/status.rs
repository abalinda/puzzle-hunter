//! Live status for the GUI: `<data-dir>/status.json`, rewritten atomically every 2 seconds.

use crate::engine::Control;
use crate::governor::{mode_name, published, SignalsReport};
use serde::Serialize;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const PHASE_STARTING: u8 = 0;
pub const PHASE_SCANNING: u8 = 1;
pub const PHASE_STOPPING: u8 = 2;
pub const PHASE_STOPPED: u8 = 3;
pub const PHASE_FOUND: u8 = 4;
pub const PHASE_ERROR: u8 = 5;

fn phase_name(p: u8) -> &'static str {
    match p {
        PHASE_STARTING => "starting",
        PHASE_SCANNING => "scanning",
        PHASE_STOPPING => "stopping",
        PHASE_STOPPED => "stopped",
        PHASE_FOUND => "found",
        _ => "error",
    }
}

/// Counters the scan loop updates and the status thread reads.
pub struct Live {
    pub phase: AtomicU8,
    pub session_keys: AtomicU64,
    pub gpu_nanos: AtomicU64,
    /// u64::MAX while no chunk is active.
    pub chunk_id: AtomicU64,
    /// Keys done in the current chunk.
    pub chunk_done: AtomicU64,
    pub found_file: Mutex<Option<String>>,
    pub error: Mutex<Option<String>>,
    done: AtomicBool,
}

impl Live {
    pub fn new() -> Live {
        Live {
            phase: AtomicU8::new(PHASE_STARTING),
            session_keys: AtomicU64::new(0),
            gpu_nanos: AtomicU64::new(0),
            chunk_id: AtomicU64::new(u64::MAX),
            chunk_done: AtomicU64::new(0),
            found_file: Mutex::new(None),
            error: Mutex::new(None),
            done: AtomicBool::new(false),
        }
    }
}

#[derive(Serialize)]
struct StatusOut<'a> {
    pid: u32,
    puzzle: u32,
    address: &'a str,
    phase: &'static str,
    mode: &'static str,
    policy: String,
    reason: String,
    /// Current cap on GPU busy fraction in full-speed mode (0.05..=1.0).
    full_duty: f64,
    /// The user's setting: GPU duty while throttled (the "while you use the Mac" share).
    active_duty: f64,
    /// Effective target GPU busy fraction right now (0 when paused), as decided by the governor.
    duty: f64,
    /// Achieved GPU busy fraction over the last few seconds (from GPU timestamps).
    gpu_busy: f64,
    /// What the governor sees; absent when the governor is off.
    #[serde(skip_serializing_if = "Option::is_none")]
    signals: Option<SignalsReport>,
    /// keys/s over the last ~6 seconds of wall time
    rate: f64,
    chunk_id: Option<u64>,
    chunk_bits: u32,
    chunk_pct: f64,
    session_keys: u64,
    total_keys: f64,
    gpu_seconds: f64,
    range_keys: f64,
    coverage: f64,
    started_at: u64,
    updated_at: u64,
    found: bool,
    found_file: Option<String>,
    error: Option<String>,
}

pub struct StatusWriter {
    pub path: PathBuf,
    pub live: Arc<Live>,
    pub ctl: Arc<Control>,
    pub puzzle: u32,
    pub address: String,
    pub chunk_bits: u32,
    pub range_keys: f64,
    /// Totals already in the DB when this session started.
    pub base_keys: f64,
    pub base_secs: f64,
    started_at: u64,
    samples: VecDeque<(Instant, u64)>,
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()
}

impl StatusWriter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        path: PathBuf,
        live: Arc<Live>,
        ctl: Arc<Control>,
        puzzle: u32,
        address: &str,
        chunk_bits: u32,
        range_keys: f64,
        base_keys: f64,
        base_secs: f64,
    ) -> Self {
        StatusWriter {
            path,
            live,
            ctl,
            puzzle,
            address: address.to_string(),
            chunk_bits,
            range_keys,
            base_keys,
            base_secs,
            started_at: unix_now(),
            samples: VecDeque::new(),
        }
    }

    pub fn write(&mut self) {
        let l = &self.live;
        let now = Instant::now();
        let keys = l.session_keys.load(Ordering::Relaxed);
        self.samples.push_back((now, keys));
        while self.samples.len() > 2 && now.duration_since(self.samples[0].0) > Duration::from_secs(6) {
            self.samples.pop_front();
        }
        let (t0, k0) = self.samples[0];
        let dt = now.duration_since(t0).as_secs_f64();
        let rate = if dt > 0.5 { (keys - k0) as f64 / dt } else { 0.0 };

        let phase = l.phase.load(Ordering::Relaxed);
        let chunk = l.chunk_id.load(Ordering::Relaxed);
        let chunk_done = l.chunk_done.load(Ordering::Relaxed) as f64;
        let total_keys = self.base_keys + keys as f64;
        let (policy, reason) = self.ctl.info();
        let found_file = l.found_file.lock().unwrap().clone();
        let published = published();
        let out = StatusOut {
            pid: std::process::id(),
            puzzle: self.puzzle,
            address: &self.address,
            phase: phase_name(phase),
            mode: if phase == PHASE_SCANNING { mode_name(self.ctl.mode.load(Ordering::Relaxed)) } else { "paused" },
            policy,
            reason,
            full_duty: self.ctl.full_duty(),
            active_duty: published.as_ref().map_or_else(|| self.ctl.throttle_duty(), |p| p.active_duty),
            duty: match &published {
                _ if phase != PHASE_SCANNING => 0.0,
                Some(p) => p.duty,
                None => self.ctl.effective_duty().unwrap_or(0.0),
            },
            gpu_busy: self.ctl.gpu_busy(),
            signals: published.map(|p| p.signals),
            rate: if phase == PHASE_SCANNING { rate } else { 0.0 },
            chunk_id: (chunk != u64::MAX).then_some(chunk),
            chunk_bits: self.chunk_bits,
            chunk_pct: chunk_done * 100.0 / 2f64.powi(self.chunk_bits as i32),
            session_keys: keys,
            total_keys,
            gpu_seconds: self.base_secs + l.gpu_nanos.load(Ordering::Relaxed) as f64 / 1e9,
            range_keys: self.range_keys,
            coverage: total_keys / self.range_keys,
            started_at: self.started_at,
            updated_at: unix_now(),
            found: found_file.is_some(),
            found_file,
            error: l.error.lock().unwrap().clone(),
        };
        let tmp = self.path.with_extension("json.tmp");
        if let Ok(json) = serde_json::to_vec_pretty(&out) {
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, &self.path);
            }
        }
    }
}

/// Rewrite status.json every 2 s until `finish` is called.
pub fn spawn(writer: Arc<Mutex<StatusWriter>>) -> std::thread::JoinHandle<()> {
    let live = writer.lock().unwrap().live.clone();
    std::thread::spawn(move || {
        while !live.done.load(Ordering::Relaxed) {
            writer.lock().unwrap().write();
            for _ in 0..8 {
                if live.done.load(Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        }
    })
}

/// Set the final phase, stop the thread and write one last status.
pub fn finish(writer: &Arc<Mutex<StatusWriter>>, handle: std::thread::JoinHandle<()>, phase: u8) {
    let live = writer.lock().unwrap().live.clone();
    live.phase.store(phase, Ordering::SeqCst);
    live.done.store(true, Ordering::SeqCst);
    let _ = handle.join();
    writer.lock().unwrap().write();
}
