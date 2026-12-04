//! The governor's decision function. Pure: (settings, signals, state, now) -> decision, so
//! every rule is unit-tested without touching the machine. Times are seconds on any monotonic
//! clock. Called at 10 Hz by `governor::spawn`.
//!
//! Rules, in priority order:
//!  1. policy paused                         -> pause
//!  2. on battery (unless run_on_battery)    -> pause
//!  3. Low Power Mode                        -> pause
//!  4. thermal serious/critical              -> pause, and for 60 s after it clears
//!  5. presence (not in `always`): away = input idle >= idle_after, screen locked or display
//!     asleep; a display-sleep assertion held by another app (video, call) counts as present
//!     unless locked / asleep
//!       auto:      away -> active_duty ramping to full_duty over `ramp_secs`; present -> active_duty
//!       idle_only: away -> 0 ramping to full_duty;                              present -> pause
//!       always:    full_duty regardless
//!  6. caps (most restrictive names the reason): thermal "fair" -> max(active_duty, 0.5)
//!     (a 6-minute full GPU + all-core CPU run stayed "nominal", so "fair" is a real warning,
//!     but dropping to 25% would throw away most of the idle throughput); another app doing
//!     heavy GPU work (auto / idle_only) -> 0.10
//!  7. duty only moves up at full_duty/ramp_secs per second after an automatic pause or cap;
//!     it always moves down at once.

use crate::engine::{MODE_FULL, MODE_PAUSE, MODE_THROTTLE};
use crate::governor::{Policy, Settings};
use crate::signals::{GpuSample, Signals, Thermal};

#[derive(Clone, Debug)]
pub struct Tuning {
    /// Duty while another app uses the GPU heavily.
    pub contention_duty: f64,
    pub enter_pct: f64,
    pub exit_pct: f64,
    pub enter_secs: f64,
    pub exit_secs: f64,
    pub exit_max_secs: f64,
    /// Entries within this window double the exit hold.
    pub reentry_memory_secs: f64,
    /// Other apps' GPU time is trusted directly while our own busy share is below this (0..1).
    pub trust_below_own_busy: f64,
    pub quiet_secs: f64,
    /// Readings from a quiet check count only if their window starts this long after it began.
    pub quiet_settle_secs: f64,
    pub quiet_cooldown_secs: f64,
    pub quiet_cooldown_max_secs: f64,
    pub thermal_hold_secs: f64,
    /// Largest time step credited to the up-ramp limiter (protects against stalls).
    pub max_rate_step_secs: f64,
    /// Below this duty we pause rather than run a uselessly small slice.
    pub min_duty: f64,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            contention_duty: 0.10,
            enter_pct: 25.0,
            exit_pct: 10.0,
            enter_secs: 1.0,
            exit_secs: 15.0,
            exit_max_secs: 600.0,
            reentry_memory_secs: 600.0,
            trust_below_own_busy: 0.20,
            quiet_secs: 1.5,
            quiet_settle_secs: 0.6,
            quiet_cooldown_secs: 60.0,
            quiet_cooldown_max_secs: 900.0,
            thermal_hold_secs: 60.0,
            max_rate_step_secs: 2.0,
            min_duty: 0.01,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct State {
    away_since: Option<f64>,
    prev_duty: Option<f64>,
    resuming: bool,
    last_update: Option<f64>,
    thermal_hold_until: Option<f64>,
    // other apps on the GPU
    contended: bool,
    contention_app: Option<String>,
    above_since: Option<f64>,
    below_since: Option<f64>,
    entries: Vec<f64>,
    // quiet check
    pub quiet_start: Option<f64>,
    quiet_readings: Vec<f64>,
    quiet_top: Option<String>,
    quiet_last_sample: Option<f64>,
    quiet_trigger: f64,
    cooldown_until: Option<f64>,
    false_alarms: u32,
    explained: Option<f64>,
}

impl State {
    /// The user is away (as decided by the last `decide`): nobody is looking at the screen.
    pub fn away(&self) -> bool {
        self.away_since.is_some()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub mode: u8,
    /// Target GPU busy fraction (0 when paused).
    pub duty: f64,
    pub reason: String,
    /// Category of the reason, for logging only when it changes.
    pub tag: &'static str,
    /// Biggest other GPU user and its share, for diagnostics.
    pub other_gpu_pct: f64,
    pub other_gpu_app: Option<String>,
}

/// What the policy needs to know besides settings and signals.
pub struct Inputs<'a> {
    pub sig: &'a Signals,
    /// Latest per-process GPU sample (may be up to a second old).
    pub gpu: Option<&'a GpuSample>,
    /// Our own achieved GPU busy fraction (0..1).
    pub own_busy: f64,
}

/// (sum, top app) of the other processes' GPU percent that count as contention.
pub fn foreign_gpu(sample: &GpuSample, ignore: &[String]) -> (f64, Option<String>) {
    let mut sum = 0.0;
    let mut top: Option<(&str, f64)> = None;
    for c in &sample.clients {
        if c.pid == sample.own_pid || c.name == "WindowServer" || ignore.iter().any(|p| crate::signals::name_matches(&c.name, p)) {
            continue;
        }
        sum += c.percent;
        if c.percent > top.map_or(0.0, |t| t.1) {
            top = Some((&c.name, c.percent));
        }
    }
    (sum, top.filter(|t| t.1 >= 1.0).map(|t| t.0.to_string()))
}

#[derive(Debug, PartialEq)]
enum Gpu {
    None,
    QuietCheck,
    Yield(Option<String>),
}

fn cap_note(s: &Settings) -> String {
    if s.full_duty < 1.0 {
        format!(" ({:.0}% GPU cap)", s.full_duty * 100.0)
    } else {
        String::new()
    }
}

fn fmt_dur(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    if s < 60 {
        format!("{s} s")
    } else if s < 3600 {
        format!("{} min", s / 60)
    } else {
        format!("{} h {} min", s / 3600, s % 3600 / 60)
    }
}

pub fn mode_for(duty: f64, full_duty: f64, t: &Tuning) -> u8 {
    if duty < t.min_duty {
        MODE_PAUSE
    } else if duty >= full_duty - 1e-9 {
        MODE_FULL
    } else {
        MODE_THROTTLE
    }
}

pub fn decide(s: &Settings, t: &Tuning, inp: &Inputs, st: &mut State, now: f64) -> Decision {
    let sig = inp.sig;
    let dt = st.last_update.map_or(0.0, |u| (now - u).clamp(0.0, t.max_rate_step_secs));
    st.last_update = Some(now);
    let full = s.full_duty;
    let mut other = (0.0, None);

    // Hard pause with a reason. `auto` marks automatic pauses, after which duty ramps back up.
    let pause = |st: &mut State, tag: &'static str, why: String, auto: bool, other: (f64, Option<String>)| {
        if auto {
            st.resuming = true;
        }
        st.prev_duty = Some(0.0);
        Decision { mode: MODE_PAUSE, duty: 0.0, reason: why, tag, other_gpu_pct: other.0, other_gpu_app: other.1 }
    };

    // Thermal state is tracked in every mode so the hold survives mode switches.
    let hot = sig.thermal.is_some_and(|x| x.hot());
    if hot {
        st.thermal_hold_until = Some(now + t.thermal_hold_secs);
    }
    let cooling = !hot && st.thermal_hold_until.is_some_and(|u| now < u);

    // Presence is tracked in every mode too (switching to auto is then seamless).
    let locked = sig.locked == Some(true);
    let asleep = sig.display_asleep == Some(true);
    let idle_away = sig.idle_s.is_some_and(|i| i >= s.idle_after);
    let watching = idle_away && !locked && !asleep && sig.media_app.is_some();
    let away = (locked || asleep || idle_away) && !watching;
    if away {
        st.away_since.get_or_insert(now);
    } else {
        st.away_since = None;
    }

    // Other apps on the GPU: evaluated first so the state machine runs in every mode.
    let yields = s.yield_to_gpu_apps && matches!(s.policy, Policy::Auto | Policy::IdleOnly);
    let policy_runs = match s.policy {
        Policy::Paused => false,
        Policy::Always => true,
        Policy::Auto => away || s.active_duty > 0.0,
        Policy::IdleOnly => away,
    };
    let we_run = policy_runs
        && !(!s.run_on_battery && sig.on_ac == Some(false))
        && sig.low_power != Some(true)
        && !hot
        && !cooling;
    let gpu = assess_gpu(s, t, inp, st, now, yields, we_run, &mut other);

    if s.policy == Policy::Paused {
        st.resuming = false;
        st.prev_duty = Some(0.0);
        return Decision { mode: MODE_PAUSE, duty: 0.0, reason: "paused by you".into(), tag: "paused", other_gpu_pct: other.0, other_gpu_app: other.1 };
    }
    if !s.run_on_battery && sig.on_ac == Some(false) {
        return pause(st, "battery", "on battery".into(), false, other);
    }
    if sig.low_power == Some(true) {
        return pause(st, "low_power", "Low Power Mode".into(), false, other);
    }
    if hot {
        let name = sig.thermal.map_or("hot", |x| x.name());
        return pause(st, "thermal", format!("Mac is too hot ({name})"), true, other);
    }
    if cooling {
        return pause(st, "thermal", "cooling down after overheating".into(), true, other);
    }
    if gpu == Gpu::QuietCheck {
        // Not a real pause: prev_duty stays, so we snap back to where we were.
        return Decision {
            mode: MODE_PAUSE,
            duty: 0.0,
            reason: "checking whether another app needs the GPU".into(),
            tag: "quiet_check",
            other_gpu_pct: other.0,
            other_gpu_app: other.1,
        };
    }

    // Target from policy and presence.
    let (mut target, mut reason, mut tag): (f64, String, &'static str);
    match s.policy {
        Policy::Always => {
            target = full;
            reason = format!("always full speed{}", cap_note(s));
            tag = "always";
        }
        _ => {
            let lo = if s.policy == Policy::Auto { s.active_duty } else { 0.0 };
            if away {
                let since = st.away_since.unwrap_or(now);
                let why = if locked {
                    "screen locked".to_string()
                } else if asleep {
                    "display asleep".to_string()
                } else {
                    format!("idle {}", fmt_dur((now - since).max(sig.idle_s.unwrap_or(0.0))))
                };
                let p = if s.ramp_secs <= 0.0 { 1.0 } else { ((now - since) / s.ramp_secs).clamp(0.0, 1.0) };
                target = lo + (full - lo) * p;
                if p >= 1.0 {
                    reason = format!("{why}, full speed{}", cap_note(s));
                    tag = "away_full";
                } else {
                    reason = format!("{why}, ramping up ({:.0}%)", target * 100.0);
                    tag = "away_ramp";
                }
            } else if watching {
                target = lo;
                let app = sig.media_app.as_deref().unwrap_or("an app");
                reason = if lo > 0.0 { format!("media playing ({app}), {:.0}% GPU", lo * 100.0) } else { format!("media playing ({app})") };
                tag = "media";
            } else {
                target = lo;
                reason = if lo > 0.0 { format!("you're using the Mac, {:.0}% GPU", lo * 100.0) } else { "you're using the Mac".into() };
                tag = "present";
            }
        }
    }
    target = target.min(full);

    // Caps: the most restrictive one names the reason.
    let cap = |limit: f64, why: String, ctag: &'static str, target: &mut f64, reason: &mut String, tag: &mut &'static str| {
        if limit < *target - 1e-9 {
            *target = limit;
            *reason = why;
            *tag = ctag;
        }
    };
    if sig.thermal == Some(Thermal::Fair) {
        let limit = s.active_duty.max(0.5);
        cap(limit, format!("Mac is warm, {:.0}% GPU", limit * 100.0), "thermal_fair", &mut target, &mut reason, &mut tag);
    }
    if let Gpu::Yield(app) = &gpu {
        let who = app.clone().map_or("another app".to_string(), |a| a);
        cap(
            t.contention_duty,
            format!("{who} is using the GPU"),
            "gpu_contention",
            &mut target,
            &mut reason,
            &mut tag,
        );
        // Whatever caused the cap, coming back up should be gradual.
        st.resuming = true;
    }

    // Fast down, slow up (up-ramp only after an automatic pause or cap; away ramps are already slow).
    let mut duty = target.clamp(0.0, 1.0);
    if let Some(prev) = st.prev_duty {
        if duty <= prev {
            // down: immediate; nothing to hold back
        } else if st.resuming && s.ramp_secs > 0.0 {
            let up = full / s.ramp_secs * dt;
            let limited = (prev + up).min(duty);
            if limited < duty - 1e-9 {
                reason = format!("{reason} (resuming, {:.0}%)", limited * 100.0);
            }
            duty = limited;
        }
    }
    if duty >= target - 1e-9 && !matches!(gpu, Gpu::Yield(_)) {
        st.resuming = false;
    }
    st.prev_duty = Some(duty);
    let mode = mode_for(duty, full, t);
    if mode == MODE_PAUSE {
        duty = 0.0;
    }
    Decision { mode, duty, reason, tag, other_gpu_pct: other.0, other_gpu_app: other.1 }
}

/// Other apps doing heavy GPU work. Enter above `enter_pct` for `enter_secs`; leave below
/// `exit_pct` for a hold that doubles on repeated entries. Our own load inflates other
/// processes' GPU time, so readings are trusted only while our busy share is small; otherwise a
/// quiet check (duty 0) measures them cleanly first.
#[allow(clippy::too_many_arguments)]
fn assess_gpu(
    s: &Settings,
    t: &Tuning,
    inp: &Inputs,
    st: &mut State,
    now: f64,
    enabled: bool,
    we_run: bool,
    other: &mut (f64, Option<String>),
) -> Gpu {
    let (foreign, top) = match inp.gpu {
        Some(g) => foreign_gpu(g, &s.gpu_ignore),
        None => (0.0, None),
    };
    *other = (foreign, top.clone());
    if !enabled {
        // Feature off or a policy it doesn't apply to: forget everything.
        st.contended = false;
        st.quiet_start = None;
        st.above_since = None;
        st.below_since = None;
        return Gpu::None;
    }

    // 1. A quiet check in progress: collect clean readings, then decide.
    if let Some(qs) = st.quiet_start {
        if let Some(g) = inp.gpu {
            if g.window_start >= qs + t.quiet_settle_secs - 1e-9 && st.quiet_last_sample != Some(g.at) {
                st.quiet_readings.push(foreign);
                st.quiet_last_sample = Some(g.at);
                if top.is_some() {
                    st.quiet_top = top.clone();
                }
            }
        }
        let elapsed = now - qs;
        let have = !st.quiet_readings.is_empty();
        if elapsed < t.quiet_secs - 1e-9 || (!have && elapsed < 3.0 * t.quiet_secs) {
            return Gpu::QuietCheck;
        }
        let mean = if have { st.quiet_readings.iter().sum::<f64>() / st.quiet_readings.len() as f64 } else { foreign };
        let app = st.quiet_top.take().or(top.clone());
        st.quiet_start = None;
        st.quiet_readings.clear();
        if mean >= t.enter_pct {
            enter(st, app, t, now);
            st.false_alarms = 0;
            st.cooldown_until = None;
        } else {
            // It was our own load inflating the numbers. Don't ask again soon.
            st.false_alarms += 1;
            st.explained = Some(st.quiet_trigger);
            let cool = (t.quiet_cooldown_secs * 2f64.powi(st.false_alarms as i32 - 1)).min(t.quiet_cooldown_max_secs);
            st.cooldown_until = Some(now + cool);
            st.above_since = None;
        }
    }

    let explained = st.cooldown_until.is_some_and(|u| now < u);
    let trusted = !we_run || inp.own_busy < t.trust_below_own_busy;
    let mut want_quiet = false;

    if !st.contended {
        let high = foreign >= t.enter_pct && !(explained && foreign <= st.explained.unwrap_or(0.0) * 1.5 + 10.0);
        if high {
            let since = *st.above_since.get_or_insert(now);
            if now - since >= t.enter_secs {
                if trusted {
                    enter(st, top.clone(), t, now);
                } else if !explained {
                    want_quiet = true;
                }
            }
        } else {
            st.above_since = None;
        }
    } else if foreign < t.exit_pct {
        let since = *st.below_since.get_or_insert(now);
        let recent = st.entries.iter().filter(|e| now - **e < t.reentry_memory_secs).count();
        let hold = (t.exit_secs * 2f64.powi(recent.saturating_sub(1) as i32)).min(t.exit_max_secs);
        if now - since >= hold {
            st.contended = false;
            st.above_since = None;
            st.below_since = None;
        }
    } else {
        st.below_since = None;
        if top.is_some() {
            st.contention_app = top.clone();
        }
    }

    if want_quiet && !st.contended {
        st.quiet_start = Some(now);
        st.quiet_readings.clear();
        st.quiet_top = None;
        st.quiet_last_sample = None;
        st.quiet_trigger = foreign;
        return Gpu::QuietCheck;
    }
    if st.contended {
        Gpu::Yield(st.contention_app.clone())
    } else {
        Gpu::None
    }
}

fn enter(st: &mut State, app: Option<String>, t: &Tuning, now: f64) {
    st.contended = true;
    st.contention_app = app;
    st.below_since = None;
    st.entries.retain(|e| now - *e < t.reentry_memory_secs);
    st.entries.push(now);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{MODE_FULL, MODE_PAUSE, MODE_THROTTLE};
    use crate::signals::GpuClient;

    fn settings() -> Settings {
        Settings { policy: Policy::Auto, idle_after: 120.0, ..Settings::default() }
    }

    fn sig(idle: f64) -> Signals {
        Signals {
            idle_s: Some(idle),
            on_ac: Some(true),
            locked: Some(false),
            display_asleep: Some(false),
            media_app: None,
            thermal: Some(Thermal::Nominal),
            low_power: Some(false),
        }
    }

    struct Sim {
        s: Settings,
        t: Tuning,
        st: State,
        now: f64,
        sig: Signals,
        gpu: Option<GpuSample>,
        own_busy: f64,
    }

    impl Sim {
        fn new(s: Settings) -> Sim {
            Sim { s, t: Tuning::default(), st: State::default(), now: 1000.0, sig: sig(0.0), gpu: None, own_busy: 0.0 }
        }
        fn step(&mut self) -> Decision {
            let inp = Inputs { sig: &self.sig, gpu: self.gpu.as_ref(), own_busy: self.own_busy };
            decide(&self.s, &self.t, &inp, &mut self.st, self.now)
        }
        /// Advance in 0.1 s steps (idle advances with time unless `hold_idle`), return the last decision.
        fn run(&mut self, secs: f64) -> Decision {
            let n = (secs / 0.1).round() as usize;
            let mut d = self.step();
            for _ in 0..n {
                self.now += 0.1;
                if let Some(i) = self.sig.idle_s.as_mut() {
                    *i += 0.1;
                }
                d = self.step();
            }
            d
        }
        fn user_returns(&mut self) -> Decision {
            self.now += 0.1;
            self.sig.idle_s = Some(0.0);
            self.step()
        }
        fn set_gpu(&mut self, clients: &[(i32, &str, f64)]) {
            let start = self.gpu.as_ref().map_or(self.now - 1.0, |g| g.at);
            self.gpu = Some(GpuSample {
                at: self.now,
                window_start: start,
                own_pid: 99,
                clients: clients.iter().map(|(p, n, c)| GpuClient { pid: *p, name: n.to_string(), percent: *c }).collect(),
            });
        }
    }

    fn away_sim(s: Settings) -> Sim {
        let mut sim = Sim::new(s);
        sim.sig = sig(200.0);
        sim
    }

    #[test]
    fn present_throttles_in_auto_and_pauses_in_idle_only() {
        let mut sim = Sim::new(settings());
        let d = sim.run(1.0);
        assert_eq!((d.mode, d.duty), (MODE_THROTTLE, 0.25));
        assert!(d.reason.contains("using the Mac"), "{}", d.reason);
        sim.s.policy = Policy::IdleOnly;
        let d = sim.run(0.2);
        assert_eq!(d.mode, MODE_PAUSE);
        assert_eq!(d.reason, "you're using the Mac");
        sim.s.policy = Policy::Auto;
        sim.s.active_duty = 0.0;
        assert_eq!(sim.run(0.2).mode, MODE_PAUSE);
    }

    #[test]
    fn idle_threshold_switches_to_away_and_ramps_from_active_duty() {
        let mut sim = Sim::new(settings());
        sim.sig.idle_s = Some(119.0);
        let d = sim.run(0.5);
        assert_eq!(d.mode, MODE_THROTTLE);
        assert_eq!(d.duty, 0.25);
        // crosses 120 s: ramp starts at active_duty
        let d = sim.run(1.0);
        assert_eq!(d.tag, "away_ramp");
        assert!(d.duty > 0.25 && d.duty < 0.30, "{}", d.duty);
        let d = sim.run(22.5);
        let mid = (0.25 + 0.95) / 2.0;
        assert!((d.duty - mid).abs() < 0.04, "{} vs {}", d.duty, mid);
        let d = sim.run(30.0);
        assert_eq!((d.mode, d.duty), (MODE_FULL, 0.95));
        assert!(d.reason.contains("full speed (95% GPU cap)"), "{}", d.reason);
    }

    #[test]
    fn idle_only_ramps_from_zero() {
        let mut s = settings();
        s.policy = Policy::IdleOnly;
        let mut sim = away_sim(s);
        let d = sim.run(0.0);
        assert_eq!(d.mode, MODE_PAUSE);
        let d = sim.run(0.3);
        assert_eq!(d.mode, MODE_PAUSE); // duty below 1% is a pause
        let d = sim.run(22.0);
        assert!((d.duty - 0.475).abs() < 0.04, "{}", d.duty);
        assert_eq!(d.mode, MODE_THROTTLE);
        assert_eq!(sim.run(30.0).mode, MODE_FULL);
    }

    #[test]
    fn ramp_secs_setting_changes_ramp_length() {
        let mut s = settings();
        s.ramp_secs = 10.0;
        let mut sim = away_sim(s);
        sim.run(0.0);
        assert_eq!(sim.run(10.5).mode, MODE_FULL);
        let mut s = settings();
        s.ramp_secs = 0.0;
        let mut sim = away_sim(s);
        assert_eq!(sim.run(0.0).mode, MODE_FULL);
    }

    #[test]
    fn user_return_drops_instantly_and_restarts_ramp() {
        let mut sim = away_sim(settings());
        assert_eq!(sim.run(60.0).mode, MODE_FULL);
        let d = sim.user_returns();
        assert_eq!((d.mode, d.duty), (MODE_THROTTLE, 0.25));
        // idle again after the threshold: the ramp starts over, not at full speed
        sim.s.idle_after = 5.0;
        let d = sim.run(5.3);
        assert_eq!(d.tag, "away_ramp");
        assert!(d.duty < 0.3, "{}", d.duty);
        // idle_only: return pauses at once
        sim.s.policy = Policy::IdleOnly;
        sim.run(40.0);
        sim.user_returns();
        assert_eq!(sim.step().mode, MODE_PAUSE);
    }

    #[test]
    fn locked_or_asleep_screen_is_away_even_with_fresh_input() {
        let mut sim = Sim::new(settings());
        sim.sig.locked = Some(true);
        let d = sim.run(0.1);
        assert_eq!(d.tag, "away_ramp");
        assert!(d.reason.starts_with("screen locked"), "{}", d.reason);
        sim.sig.locked = Some(false);
        sim.sig.display_asleep = Some(true);
        let d = sim.run(0.1);
        assert!(d.reason.starts_with("display asleep"), "{}", d.reason);
        sim.sig.display_asleep = Some(false);
        assert_eq!(sim.run(0.1).tag, "present");
    }

    #[test]
    fn media_counts_as_present_unless_locked() {
        let mut sim = away_sim(settings());
        sim.sig.media_app = Some("zoom.us".into());
        let d = sim.run(1.0);
        assert_eq!((d.mode, d.duty, d.tag), (MODE_THROTTLE, 0.25, "media"));
        assert!(d.reason.starts_with("media playing (zoom.us)"), "{}", d.reason);
        // idle_only: paused with the media reason
        sim.s.policy = Policy::IdleOnly;
        let d = sim.run(0.2);
        assert_eq!(d.mode, MODE_PAUSE);
        assert_eq!(d.reason, "media playing (zoom.us)");
        // locked wins over the assertion
        sim.s.policy = Policy::Auto;
        sim.sig.locked = Some(true);
        assert_eq!(sim.run(0.1).tag, "away_ramp");
        // media stops: away ramp begins
        sim.sig.locked = Some(false);
        sim.sig.media_app = None;
        assert_eq!(sim.run(0.1).tag, "away_ramp");
    }

    #[test]
    fn battery_and_low_power_pause_every_active_policy() {
        for p in [Policy::Auto, Policy::IdleOnly, Policy::Always] {
            let mut s = settings();
            s.policy = p;
            let mut sim = away_sim(s);
            sim.run(60.0);
            sim.sig.on_ac = Some(false);
            let d = sim.run(0.1);
            assert_eq!((d.mode, d.reason.as_str()), (MODE_PAUSE, "on battery"), "{p:?}");
            sim.s.run_on_battery = true;
            assert_ne!(sim.run(0.1).mode, MODE_PAUSE, "{p:?}");
            sim.s.run_on_battery = false;
            sim.sig.on_ac = Some(true);
            sim.sig.low_power = Some(true);
            assert_eq!(sim.run(0.1).reason, "Low Power Mode", "{p:?}");
        }
        // unknown power source counts as AC
        let mut sim = away_sim(settings());
        sim.sig.on_ac = None;
        assert_ne!(sim.run(60.0).mode, MODE_PAUSE);
    }

    #[test]
    fn paused_policy_always_pauses() {
        let mut s = settings();
        s.policy = Policy::Paused;
        let mut sim = away_sim(s);
        let d = sim.run(10.0);
        assert_eq!((d.mode, d.reason.as_str()), (MODE_PAUSE, "paused by you"));
    }

    #[test]
    fn thermal_serious_pauses_holds_60s_then_ramps() {
        let mut sim = away_sim(settings());
        assert_eq!(sim.run(60.0).mode, MODE_FULL);
        sim.sig.thermal = Some(Thermal::Serious);
        let d = sim.run(0.1);
        assert_eq!(d.mode, MODE_PAUSE);
        assert!(d.reason.contains("too hot"), "{}", d.reason);
        sim.run(20.0);
        sim.sig.thermal = Some(Thermal::Critical);
        assert_eq!(sim.run(5.0).mode, MODE_PAUSE);
        sim.sig.thermal = Some(Thermal::Nominal);
        let d = sim.run(30.0);
        assert_eq!((d.mode, d.tag), (MODE_PAUSE, "thermal"));
        let d = sim.run(29.0); // 59 s after it cleared
        assert_eq!(d.mode, MODE_PAUSE);
        let d = sim.run(2.0); // 61 s
        assert_eq!(d.mode, MODE_THROTTLE);
        assert!(d.duty < 0.2, "ramps up from low: {}", d.duty);
        let d = sim.run(46.0);
        assert_eq!(d.mode, MODE_FULL);
    }

    #[test]
    fn thermal_fair_caps_duty() {
        let mut sim = away_sim(settings());
        sim.run(60.0);
        sim.sig.thermal = Some(Thermal::Fair);
        let d = sim.run(0.1);
        assert_eq!((d.mode, d.duty), (MODE_THROTTLE, 0.5));
        assert!(d.reason.contains("warm"), "{}", d.reason);
        // always: also at least 0.5
        sim.s.policy = Policy::Always;
        sim.s.active_duty = 0.25;
        let d = sim.run(0.1);
        assert_eq!(d.duty, 0.5);
        sim.s.active_duty = 0.7;
        assert_eq!(sim.run(0.1).duty, 0.7);
    }

    #[test]
    fn always_ignores_presence_and_gpu_contention() {
        let mut s = settings();
        s.policy = Policy::Always;
        let mut sim = Sim::new(s);
        let d = sim.run(1.0);
        assert_eq!((d.mode, d.duty), (MODE_FULL, 0.95));
        assert_eq!(d.reason, "always full speed (95% GPU cap)");
        sim.set_gpu(&[(5, "Blender", 90.0)]);
        let d = sim.run(5.0);
        assert_eq!(d.mode, MODE_FULL);
        sim.s.full_duty = 1.0;
        assert_eq!(sim.run(0.1).reason, "always full speed");
    }

    #[test]
    fn active_duty_cannot_exceed_full_duty() {
        let mut s = settings();
        s.active_duty = 1.0;
        let mut sim = Sim::new(s);
        let d = sim.run(0.5);
        assert_eq!((d.mode, d.duty), (MODE_FULL, 0.95));
    }

    // ---- other apps on the GPU

    #[test]
    fn heavy_foreign_gpu_caps_duty_after_one_second_when_readings_are_trusted() {
        let mut sim = away_sim(settings());
        sim.run(60.0);
        sim.own_busy = 0.1; // we barely use the GPU, so the reading is trusted
        sim.set_gpu(&[(7, "Final Cut Pro", 40.0), (1, "WindowServer", 5.0)]);
        assert_eq!(sim.run(0.5).mode, MODE_FULL);
        let d = sim.run(1.0);
        assert_eq!((d.mode, d.duty, d.tag), (MODE_THROTTLE, 0.10, "gpu_contention"));
        assert_eq!(d.reason, "Final Cut Pro is using the GPU");
    }

    #[test]
    fn window_server_own_pid_and_ignored_apps_do_not_count() {
        let mut sim = away_sim(settings());
        sim.run(60.0);
        sim.own_busy = 0.0;
        sim.set_gpu(&[(1, "WindowServer", 80.0), (99, "hunter", 80.0)]);
        assert_eq!(sim.run(5.0).mode, MODE_FULL);
        // a user-supplied ignore list works too
        sim.s.gpu_ignore = vec!["Blender".into()];
        sim.set_gpu(&[(5, "Blender", 90.0)]);
        assert_eq!(sim.run(5.0).mode, MODE_FULL);
    }

    #[test]
    fn small_foreign_load_is_ignored_and_feature_can_be_disabled() {
        let mut sim = away_sim(settings());
        sim.run(60.0);
        sim.set_gpu(&[(7, "Safari", 15.0)]);
        assert_eq!(sim.run(5.0).mode, MODE_FULL);
        sim.set_gpu(&[(7, "Safari", 70.0)]);
        sim.s.yield_to_gpu_apps = false;
        assert_eq!(sim.run(5.0).mode, MODE_FULL);
    }

    #[test]
    fn contention_exit_needs_15s_below_10_percent_then_ramps_up() {
        let mut sim = away_sim(settings());
        sim.run(60.0);
        sim.set_gpu(&[(7, "Safari", 40.0)]);
        sim.run(1.5);
        assert_eq!(sim.step().duty, 0.10);
        // 12 % is between the thresholds: stays capped forever
        sim.set_gpu(&[(7, "Safari", 12.0)]);
        assert_eq!(sim.run(30.0).duty, 0.10);
        sim.set_gpu(&[(7, "Safari", 3.0)]);
        assert_eq!(sim.run(14.0).duty, 0.10);
        let d = sim.run(2.0);
        assert!(d.duty > 0.10 && d.duty < 0.3, "ramping, not jumping: {}", d.duty);
        assert_eq!(sim.run(60.0).mode, MODE_FULL);
    }

    #[test]
    fn exit_hold_doubles_on_repeated_entries() {
        let mut sim = away_sim(settings());
        sim.run(60.0);
        let mut holds = vec![];
        for _ in 0..3 {
            sim.set_gpu(&[(7, "Safari", 40.0)]);
            sim.run(1.5);
            assert_eq!(sim.step().duty, 0.10);
            sim.set_gpu(&[(7, "Safari", 1.0)]);
            let t0 = sim.now;
            while sim.step().tag == "gpu_contention" {
                sim.now += 0.1;
                assert!(sim.now - t0 < 700.0);
            }
            holds.push((sim.now - t0).round());
            sim.run(60.0);
        }
        assert_eq!(holds, vec![15.0, 30.0, 60.0]);
    }

    #[test]
    fn untrusted_reading_triggers_quiet_check_and_real_load_enters() {
        let mut sim = away_sim(settings());
        sim.run(60.0);
        sim.own_busy = 0.9; // our own load inflates the readings
        sim.set_gpu(&[(7, "Safari", 40.0)]);
        sim.run(1.0);
        let d = sim.run(0.2);
        assert_eq!((d.mode, d.tag), (MODE_PAUSE, "quiet_check"));
        let qs = sim.st.quiet_start.expect("quiet check started");
        // readings taken before the settle time are discarded: a clean sample covers the quiet part
        sim.now = qs + 0.6;
        sim.set_gpu(&[(7, "Safari", 0.0)]); // baseline sample
        assert_eq!(sim.step().tag, "quiet_check");
        sim.now = qs + 1.5;
        sim.set_gpu(&[(7, "Safari", 38.0)]); // still busy with us quiet: real
        let d = sim.step();
        assert_eq!((d.tag, d.duty), ("gpu_contention", 0.10));
        assert_eq!(d.reason, "Safari is using the GPU");
    }

    #[test]
    fn quiet_check_false_alarm_sets_doubling_cooldown() {
        let mut sim = away_sim(settings());
        sim.run(60.0);
        sim.own_busy = 0.9;
        let mut starts = vec![];
        let mut cooldowns = vec![];
        // each reading must exceed the previous explained one by 1.5x + 10 to be re-examined
        for level in [40.0, 90.0, 160.0] {
            sim.set_gpu(&[(7, "Safari", level)]);
            let mut guard = 0;
            while sim.st.quiet_start.is_none() {
                sim.run(0.1);
                guard += 1;
                assert!(guard < 6000, "no quiet check");
                sim.set_gpu(&[(7, "Safari", level)]);
            }
            let qs = sim.st.quiet_start.unwrap();
            starts.push(qs);
            sim.now = qs + 0.6;
            sim.set_gpu(&[(7, "Safari", 0.0)]);
            sim.step();
            sim.now = qs + 1.5;
            sim.set_gpu(&[(7, "Safari", 2.0)]); // quiet: it was our own load
            let d = sim.step();
            assert_eq!(d.mode, MODE_FULL, "false alarm returns to full speed: {d:?}");
            cooldowns.push(sim.st.cooldown_until.unwrap() - sim.now);
        }
        let near = |a: f64, b: f64| (a - b).abs() < 0.5;
        assert!(near(cooldowns[0], 60.0) && near(cooldowns[1], 120.0) && near(cooldowns[2], 240.0), "{cooldowns:?}");
        assert!(starts[1] - starts[0] >= 60.0 && starts[2] - starts[1] >= 120.0, "{starts:?}");
    }

    #[test]
    fn explained_reading_does_not_retrigger_but_a_bigger_one_does_after_cooldown() {
        let mut sim = away_sim(settings());
        sim.run(60.0);
        sim.own_busy = 0.9;
        sim.set_gpu(&[(7, "Safari", 40.0)]);
        sim.run(1.2);
        let qs = sim.st.quiet_start.unwrap();
        sim.now = qs + 0.6;
        sim.set_gpu(&[(7, "Safari", 0.0)]);
        sim.step();
        sim.now = qs + 1.5;
        sim.set_gpu(&[(7, "Safari", 0.0)]);
        sim.step();
        assert!(sim.st.quiet_start.is_none());
        // same inflated reading for 30 s: no new check
        sim.set_gpu(&[(7, "Safari", 45.0)]);
        sim.run(30.0);
        assert!(sim.st.quiet_start.is_none());
        // far above the explained level but still inside the cooldown: waits for the cooldown
        sim.set_gpu(&[(7, "Safari", 95.0)]);
        sim.run(10.0);
        assert!(sim.st.quiet_start.is_none());
        sim.run(21.9); // ~62 s after the false alarm, 60 s cooldown over
        assert!(sim.st.quiet_start.is_some());
    }

    #[test]
    fn user_return_cancels_nothing_about_contention_but_still_drops_instantly() {
        let mut sim = away_sim(settings());
        sim.run(60.0);
        sim.own_busy = 0.0;
        sim.set_gpu(&[(7, "Safari", 40.0)]);
        sim.run(1.5);
        assert_eq!(sim.step().duty, 0.10);
        let d = sim.user_returns();
        assert_eq!((d.mode, d.duty), (MODE_THROTTLE, 0.10)); // min(active 0.25, contention 0.10)
        sim.s.policy = Policy::IdleOnly;
        assert_eq!(sim.step().mode, MODE_PAUSE);
    }

    // ---- control.json compatibility

    #[test]
    fn old_control_json_formats_parse() {
        use crate::governor::ControlFile;
        let base = Settings::default();
        let old = r#"{"mode":"always","active_duty":0.25,"idle_after":120,"keep_awake":true,"puzzle":71,"run_on_battery":false}"#;
        let f: ControlFile = serde_json::from_str(old).unwrap();
        let s = base.with_file(&f);
        assert_eq!(s.policy, Policy::Always);
        assert_eq!(s.ramp_secs, 45.0);
        assert!(s.yield_to_gpu_apps);
        assert_eq!(s.full_duty, base.full_duty);
        let new = r#"{"mode":"auto","ramp_secs":20,"yield_to_gpu_apps":false,"future_field":[1,2]}"#;
        let s = base.with_file(&serde_json::from_str::<ControlFile>(new).unwrap());
        assert_eq!(s.ramp_secs, 20.0);
        assert!(!s.yield_to_gpu_apps);
        let s = base.with_file(&serde_json::from_str::<ControlFile>("{}").unwrap());
        assert_eq!(s, base);
    }
}
