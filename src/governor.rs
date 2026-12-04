//! Decides how hard the GPU may work. Settings come from the CLI flags, overridden live by
//! `<data-dir>/control.json` (written by the GUI). The decision itself is the pure function in
//! `policy.rs`; this file reads the Mac's state (`signals.rs`) and publishes the result.
//!
//! Timing: input idle and screen lock are polled at 10 Hz (cheap CoreGraphics calls), the
//! rest of the signals and control.json (only when its mtime changed) once per second.

use crate::engine::{Control, MODE_FULL, MODE_THROTTLE};
use crate::log;
use crate::policy::{self, Decision, Inputs, State, Tuning};
use crate::signals::{GpuSample, Reader, Signals};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// What the user asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    /// Full speed when idle, paused while you use the Mac.
    IdleOnly,
    /// Full speed when idle, throttled (active_duty) while you use the Mac.
    Auto,
    /// Full speed regardless of activity (battery rule still applies).
    Always,
    /// Process stays alive, GPU idle.
    Paused,
}

impl Policy {
    pub fn name(&self) -> &'static str {
        match self {
            Policy::IdleOnly => "idle_only",
            Policy::Auto => "auto",
            Policy::Always => "always",
            Policy::Paused => "paused",
        }
    }
}

pub const DEFAULT_RAMP_SECS: f64 = 45.0;
/// Process names never counted as GPU contention (none by default).
pub const DEFAULT_GPU_IGNORE: [&str; 0] = [];

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub policy: Policy,
    /// GPU duty cycle while the user is active, in Auto (0..1).
    pub active_duty: f64,
    /// Seconds without keyboard/mouse input before the Mac counts as idle.
    pub idle_after: f64,
    pub run_on_battery: bool,
    /// Hold a "prevent system sleep on AC" assertion (caffeinate -s).
    pub keep_awake: bool,
    /// Max fraction of time the GPU is busy in full-speed mode (0.05..=1.0).
    pub full_duty: f64,
    /// Seconds to climb from the active duty to full speed once the user is away.
    pub ramp_secs: f64,
    /// Back off to a trickle while another app does heavy GPU work.
    pub yield_to_gpu_apps: bool,
    /// Process names never counted as "another app doing GPU work".
    pub gpu_ignore: Vec<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            policy: Policy::Auto,
            active_duty: 0.25,
            idle_after: 120.0,
            run_on_battery: false,
            keep_awake: false,
            full_duty: crate::engine::DEFAULT_FULL_DUTY,
            ramp_secs: DEFAULT_RAMP_SECS,
            yield_to_gpu_apps: true,
            gpu_ignore: DEFAULT_GPU_IGNORE.iter().map(|s| s.to_string()).collect(),
        }
    }
}

/// Contents of control.json. Every field is optional; unknown fields are ignored.
#[derive(Deserialize, Default, Debug)]
pub struct ControlFile {
    mode: Option<Policy>,
    active_duty: Option<f64>,
    idle_after: Option<f64>,
    run_on_battery: Option<bool>,
    keep_awake: Option<bool>,
    full_duty: Option<f64>,
    ramp_secs: Option<f64>,
    yield_to_gpu_apps: Option<bool>,
}

impl Settings {
    pub fn with_file(&self, f: &ControlFile) -> Settings {
        Settings {
            policy: f.mode.unwrap_or(self.policy),
            active_duty: f.active_duty.unwrap_or(self.active_duty).clamp(0.0, 1.0),
            idle_after: f.idle_after.unwrap_or(self.idle_after).max(0.0),
            run_on_battery: f.run_on_battery.unwrap_or(self.run_on_battery),
            keep_awake: f.keep_awake.unwrap_or(self.keep_awake),
            full_duty: f.full_duty.unwrap_or(self.full_duty).clamp(0.05, 1.0),
            ramp_secs: f.ramp_secs.unwrap_or(self.ramp_secs).clamp(0.0, 3600.0),
            yield_to_gpu_apps: f.yield_to_gpu_apps.unwrap_or(self.yield_to_gpu_apps),
            gpu_ignore: self.gpu_ignore.clone(),
        }
    }
}

/// Ok(None) if there is no control file; Err if it exists but can't be parsed.
pub fn read_control(dir: &Path) -> Result<Option<ControlFile>, String> {
    match std::fs::read_to_string(dir.join("control.json")) {
        Ok(s) => serde_json::from_str(&s).map(Some).map_err(|e| e.to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

pub fn mode_name(m: u8) -> &'static str {
    match m {
        MODE_FULL => "full speed",
        MODE_THROTTLE => "throttled",
        _ => "paused",
    }
}

// ---------------------------------------------------------------------------------------
// published for status.json

/// The `signals` object of status.json.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SignalsReport {
    pub idle_s: Option<f64>,
    pub on_ac: Option<bool>,
    pub locked: Option<bool>,
    pub display_asleep: Option<bool>,
    pub media_app: Option<String>,
    pub thermal: Option<&'static str>,
    pub low_power: Option<bool>,
    pub other_gpu_pct: Option<f64>,
    pub other_gpu_app: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Published {
    /// Effective target GPU busy fraction (0 when paused).
    pub duty: f64,
    /// The user's "while you use the Mac" setting (status.json `active_duty`).
    pub active_duty: f64,
    pub signals: SignalsReport,
}

static PUBLISHED: Mutex<Option<Published>> = Mutex::new(None);

/// Latest governor output, None until the governor has made its first decision (or when it's off).
pub fn published() -> Option<Published> {
    PUBLISHED.lock().ok().and_then(|g| g.clone())
}

fn report(sig: &Signals, d: &Decision, gpu_known: bool) -> SignalsReport {
    SignalsReport {
        idle_s: sig.idle_s,
        on_ac: sig.on_ac,
        locked: sig.locked,
        display_asleep: sig.display_asleep,
        media_app: sig.media_app.clone(),
        thermal: sig.thermal.map(|t| t.name()),
        low_power: sig.low_power,
        other_gpu_pct: gpu_known.then_some((d.other_gpu_pct * 10.0).round() / 10.0),
        other_gpu_app: d.other_gpu_app.clone(),
    }
}

// ---------------------------------------------------------------------------------------
// the polling core, shared by the governor thread and `hunter signals`

pub struct Core {
    pub reader: Reader,
    pub tuning: Tuning,
    pub st: State,
    pub sig: Signals,
    gpu: Option<GpuSample>,
    last_gpu_t: f64,
    last_slow: f64,
}

pub struct Tick {
    pub decision: Decision,
    /// True when this tick also did the 1 Hz full read.
    pub slow: bool,
    /// True when a GPU sample was taken this tick.
    pub sampled_gpu: bool,
}

impl Core {
    pub fn new() -> Core {
        Core {
            reader: Reader::new(),
            tuning: Tuning::default(),
            st: State::default(),
            sig: Signals::default(),
            gpu: None,
            last_gpu_t: f64::NEG_INFINITY,
            last_slow: f64::NEG_INFINITY,
        }
    }

    /// True when the next tick will do the 1 Hz full read.
    pub fn slow_due(&self) -> bool {
        self.reader.now() - self.last_slow >= 1.0
    }

    pub fn gpu_known(&self) -> bool {
        self.gpu.is_some()
    }

    /// One 10 Hz step: fast read always, full read every second, GPU sample on schedule.
    pub fn tick(&mut self, s: &Settings, own_busy: f64) -> Tick {
        let now = self.reader.now();
        self.reader.fast(&mut self.sig);
        let slow = now - self.last_slow >= 1.0;
        if slow {
            self.reader.slow(&mut self.sig);
            self.last_slow = now;
        }

        let yield_on = s.yield_to_gpu_apps && matches!(s.policy, Policy::Auto | Policy::IdleOnly);
        let mut sampled = false;
        if yield_on {
            let t = &self.tuning;
            // During a quiet check sample exactly twice: once after the settle time (the
            // baseline) and once at the end, so the window covers only the quiet part.
            let due = match self.st.quiet_start {
                Some(qs) => {
                    let (a, b) = (qs + t.quiet_settle_secs, qs + t.quiet_secs);
                    (now >= a && self.last_gpu_t < a) || (now >= b && self.last_gpu_t < b)
                }
                None => now - self.last_gpu_t >= 1.0,
            };
            if due {
                self.last_gpu_t = now;
                sampled = true;
                if let Some(g) = self.reader.gpu() {
                    // A window much longer than a second (feature was off, system slept) says nothing.
                    if g.at - g.window_start <= 3.0 {
                        self.gpu = Some(g);
                    }
                }
            }
        } else {
            self.gpu = None;
        }

        let inp = Inputs { sig: &self.sig, gpu: self.gpu.as_ref(), own_busy };
        let decision = policy::decide(s, &self.tuning, &inp, &mut self.st, now);
        Tick { decision, slow, sampled_gpu: sampled }
    }
}

// ---------------------------------------------------------------------------------------

/// Holds a `caffeinate -s -w <our pid>` child while enabled ("no system sleep on AC").
pub struct KeepAwake(Option<Child>);

impl KeepAwake {
    pub fn new() -> Self {
        KeepAwake(None)
    }
    pub fn set(&mut self, on: bool) {
        if on && self.0.is_none() {
            self.0 = Command::new("/usr/bin/caffeinate")
                .args(["-s", "-w", &std::process::id().to_string()])
                .spawn()
                .ok();
        } else if !on {
            if let Some(mut c) = self.0.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }
}

impl Drop for KeepAwake {
    fn drop(&mut self) {
        self.set(false);
    }
}

/// Re-reads control.json only when its mtime/size changed.
struct ControlWatcher {
    dir: PathBuf,
    stamp: Option<(SystemTime, u64)>,
    seen: bool,
    warned: bool,
}

impl ControlWatcher {
    fn new(dir: PathBuf) -> Self {
        ControlWatcher { dir, stamp: None, seen: false, warned: false }
    }

    /// Some(new settings) when the file changed (or on the first call).
    fn poll(&mut self, base: &Settings) -> Option<Settings> {
        let stamp = std::fs::metadata(self.dir.join("control.json")).and_then(|m| Ok((m.modified()?, m.len()))).ok();
        if self.seen && stamp == self.stamp {
            return None;
        }
        self.seen = true;
        self.stamp = stamp;
        Some(match read_control(&self.dir) {
            Ok(Some(f)) => {
                self.warned = false;
                base.with_file(&f)
            }
            Ok(None) => base.clone(),
            Err(e) => {
                if !self.warned {
                    log!("control.json ignored (using command-line settings): {e}");
                    self.warned = true;
                }
                // Forget the stamp so a half-written file is retried on the next poll.
                self.stamp = None;
                self.seen = false;
                base.clone()
            }
        })
    }
}

fn log_settings(s: &Settings) {
    log!(
        "settings: mode {} | {:.0}% GPU while active | idle after {:.0}s | ramp {:.0}s | max {:.0}% GPU at full speed | battery {} | keep awake {} | pause for GPU apps {}",
        s.policy.name(),
        s.active_duty * 100.0,
        s.idle_after,
        s.ramp_secs,
        s.full_duty * 100.0,
        if s.run_on_battery { "run" } else { "pause" },
        if s.keep_awake { "on" } else { "off" },
        if s.yield_to_gpu_apps { "on" } else { "off" }
    );
}

/// Poll at 10 Hz: decide, publish the mode + duty + reason into `ctl`. Returns after `ctl.stop`.
pub fn spawn(ctl: Arc<Control>, base: Settings, dir: PathBuf) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut awake = KeepAwake::new();
        let mut core = Core::new();
        let mut watcher = ControlWatcher::new(dir);
        let mut settings = base.clone();
        let mut logged: Option<Settings> = None;
        let mut last: Option<(u8, &'static str)> = None;
        let mut last_reason = String::new();
        let step = Duration::from_millis(100);
        let mut next = Instant::now();
        while !ctl.stopped() {
            // Settings: cheap mtime check once per second (aligned with the full read).
            if core.slow_due() {
                if let Some(s) = watcher.poll(&base) {
                    settings = s;
                }
                if logged.as_ref() != Some(&settings) {
                    log_settings(&settings);
                    logged = Some(settings.clone());
                }
                ctl.set_full_duty(settings.full_duty);
                awake.set(settings.keep_awake);
            }

            let Tick { decision: d, slow, sampled_gpu } = core.tick(&settings, ctl.gpu_busy());
            // Short GPU slices (less UI latency, ~2.5% less throughput) unless the user is away.
            ctl.fine.store(!core.st.away(), Ordering::Relaxed);

            // Publish. Duty first, then the mode, so the engine never sees a stale duty.
            if d.mode == MODE_THROTTLE {
                ctl.set_throttle_duty(d.duty);
            }
            ctl.mode.store(d.mode, Ordering::Relaxed);
            let changed = last != Some((d.mode, d.tag));
            if changed {
                log!("governor: {} ({})", mode_name(d.mode), d.reason);
                last = Some((d.mode, d.tag));
            }
            if d.reason != last_reason {
                ctl.set_info(settings.policy.name(), d.reason.clone());
                last_reason = d.reason.clone();
            }
            if slow || sampled_gpu || changed {
                if let Ok(mut p) = PUBLISHED.lock() {
                    *p = Some(Published {
                        duty: d.duty,
                        active_duty: settings.active_duty,
                        signals: report(&core.sig, &d, core.gpu_known()),
                    });
                }
            }

            next += step;
            let now = Instant::now();
            if next > now {
                std::thread::sleep(next - now);
            } else {
                next = now; // fell behind (system sleep): don't burst to catch up
            }
        }
    })
}

// ---------------------------------------------------------------------------------------
// `hunter signals`

/// Diagnostic: print the readings and the decision twice per second for `seconds`.
pub fn cmd_signals(seconds: f64, settings: Settings) -> Result<(), String> {
    let mut core = Core::new();
    let (mut fast_n, mut fast_t) = (0u32, Duration::ZERO);
    let (mut slow_n, mut slow_t) = (0u32, Duration::ZERO);
    let (mut gpu_n, mut gpu_t) = (0u32, Duration::ZERO);
    println!(
        "policy {} | idle after {:.0}s | active {:.0}% | full {:.0}% | ramp {:.0}s | yield to GPU apps {} (reads only; no GPU work is started)",
        settings.policy.name(),
        settings.idle_after,
        settings.active_duty * 100.0,
        settings.full_duty * 100.0,
        settings.ramp_secs,
        settings.yield_to_gpu_apps
    );
    let start = Instant::now();
    let mut next = start;
    let mut i = 0u32;
    while start.elapsed().as_secs_f64() < seconds {
        let t0 = Instant::now();
        let tick = core.tick(&settings, 0.0);
        let took = t0.elapsed();
        if tick.slow {
            slow_n += 1;
            slow_t += took;
        } else if tick.sampled_gpu {
            gpu_n += 1;
            gpu_t += took;
        } else {
            fast_n += 1;
            fast_t += took;
        }
        if i % 5 == 0 {
            let s = &core.sig;
            let b = |v: Option<bool>| v.map_or("?".to_string(), |x| x.to_string());
            println!(
                "t={:4.1}s idle={} ({}) ac={} locked={} display_asleep={} media={} thermal={} low_power={} | other GPU {} | {} duty {:.0}% | {}",
                start.elapsed().as_secs_f64(),
                s.idle_s.map_or("?".into(), |v| format!("{v:.1}s")),
                core.reader.idle_source,
                b(s.on_ac),
                b(s.locked),
                b(s.display_asleep),
                s.media_app.as_deref().unwrap_or("-"),
                s.thermal.map_or("?", |t| t.name()),
                b(s.low_power),
                if core.gpu_known() {
                    format!("{:.1}%{}", tick.decision.other_gpu_pct, tick.decision.other_gpu_app.as_ref().map_or(String::new(), |a| format!(" ({a})")))
                } else {
                    "?".into()
                },
                mode_name(tick.decision.mode),
                tick.decision.duty * 100.0,
                tick.decision.reason
            );
        }
        i += 1;
        next += Duration::from_millis(100);
        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
        }
    }
    let avg = |n: u32, t: Duration| if n == 0 { 0.0 } else { t.as_secs_f64() * 1e6 / n as f64 };
    println!(
        "cost per tick: fast poll (idle + lock + decide) {:.0} us (n={}), tick with the 1 Hz full read {:.0} us (n={}), tick with a GPU sample {:.0} us (n={})",
        avg(fast_n, fast_t),
        fast_n,
        avg(slow_n, slow_t),
        slow_n,
        avg(gpu_n, gpu_t),
        gpu_n
    );
    // Individual costs (median of 200 calls), for tuning the poll budget.
    let med = |f: &mut dyn FnMut()| {
        let mut v: Vec<f64> = (0..200)
            .map(|_| {
                let t = Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let mut r = Reader::new();
    let mut sig = Signals::default();
    let idle = med(&mut || {
        r.idle();
    });
    let lock = med(&mut || {
        crate::signals::read_locked();
    });
    let slow = med(&mut || r.slow(&mut sig));
    r.gpu();
    let gpu = med(&mut || {
        r.gpu();
    });
    println!("median cost: idle {idle:.0} us | screen-lock {lock:.0} us | 1 Hz read (power, display, media, thermal, LPM) {slow:.0} us | GPU per-process sample {gpu:.0} us");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> ControlFile {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn full_duty_missing_keeps_base() {
        let b = Settings::default();
        assert_eq!(b.with_file(&parse("{}")), b);
    }

    #[test]
    fn full_duty_present_is_applied_and_clamped() {
        let b = Settings::default();
        assert_eq!(b.with_file(&parse(r#"{"full_duty":0.8}"#)).full_duty, 0.8);
        assert_eq!(b.with_file(&parse(r#"{"full_duty":0.0}"#)).full_duty, 0.05);
        assert_eq!(b.with_file(&parse(r#"{"full_duty":7}"#)).full_duty, 1.0);
        assert_eq!(b.with_file(&parse(r#"{"full_duty":1.0}"#)).full_duty, 1.0);
    }

    #[test]
    fn old_gui_format_still_parses() {
        let json = r#"{"mode":"always","active_duty":0.25,"idle_after":120,"keep_awake":true,"puzzle":71,"run_on_battery":false}"#;
        let s = Settings::default().with_file(&parse(json));
        assert_eq!(s.policy, Policy::Always);
        assert_eq!(s.active_duty, 0.25);
        assert_eq!(s.idle_after, 120.0);
        assert!(s.keep_awake);
        assert!(!s.run_on_battery);
        assert_eq!(s.full_duty, 0.95);
        assert_eq!(s.ramp_secs, 45.0);
        assert!(s.yield_to_gpu_apps);
    }

    #[test]
    fn ramp_secs_is_clamped() {
        let b = Settings::default();
        assert_eq!(b.with_file(&parse(r#"{"ramp_secs":-5}"#)).ramp_secs, 0.0);
        assert_eq!(b.with_file(&parse(r#"{"ramp_secs":1e9}"#)).ramp_secs, 3600.0);
    }

    #[test]
    fn watcher_reads_once_then_only_on_change() {
        let dir = std::env::temp_dir().join(format!("hunter-ctl-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let base = Settings::default();
        let mut w = ControlWatcher::new(dir.clone());
        assert_eq!(w.poll(&base), Some(base.clone())); // no file: base, once
        assert_eq!(w.poll(&base), None);
        std::fs::write(dir.join("control.json"), r#"{"mode":"always","yield_to_gpu_apps":false}"#).unwrap();
        let s = w.poll(&base).expect("file appeared");
        assert_eq!(s.policy, Policy::Always);
        assert!(!s.yield_to_gpu_apps);
        assert_eq!(w.poll(&base), None);
        std::fs::write(dir.join("control.json"), "{ not json").unwrap();
        assert_eq!(w.poll(&base), Some(base.clone())); // bad file: base settings, retried next time
        std::fs::remove_dir_all(&dir).ok();
    }
}
