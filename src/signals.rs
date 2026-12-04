//! Native readings of the Mac's state for the governor: input idle time, power source, screen
//! lock, display sleep, media/call assertions, thermal state, Low Power Mode and per-process
//! GPU time. Everything goes through public IOKit / CoreGraphics / Foundation calls: no
//! subprocesses and no TCC permission. Every reading is optional (None when the API fails).
//!
//! The unsafe code is confined to small FFI wrappers at the bottom of each section; each one
//! documents the ownership rule (create/get) of the CF objects it touches.

#![allow(unexpected_cfgs)] // objc 0.2's msg_send! expands to cfg(feature = "cargo-clippy")

use core_foundation::array::CFArray;
use core_foundation::base::{CFType, TCFType};
use core_foundation::boolean::CFBoolean;
use core_foundation::dictionary::CFDictionary;
use core_foundation::number::CFNumber;
use core_foundation::string::CFString;
use objc::runtime::Object;
use objc::{class, msg_send, sel, sel_impl};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CString};
use std::time::Instant;

// ---------------------------------------------------------------------------------------
// data

/// Thermal pressure as NSProcessInfo reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thermal {
    Nominal,
    Fair,
    Serious,
    Critical,
}

impl Thermal {
    pub fn name(&self) -> &'static str {
        match self {
            Thermal::Nominal => "nominal",
            Thermal::Fair => "fair",
            Thermal::Serious => "serious",
            Thermal::Critical => "critical",
        }
    }
    pub fn hot(&self) -> bool {
        matches!(self, Thermal::Serious | Thermal::Critical)
    }
}

/// The cheap-to-read state of the Mac. `None` = unknown.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Signals {
    /// Seconds since the last keyboard/mouse/trackpad event.
    pub idle_s: Option<f64>,
    pub on_ac: Option<bool>,
    pub locked: Option<bool>,
    pub display_asleep: Option<bool>,
    /// Name of another process holding a display-sleep assertion (video, call, slides).
    pub media_app: Option<String>,
    pub thermal: Option<Thermal>,
    pub low_power: Option<bool>,
}

/// GPU time of one process (all its IOAccelerator clients) over a sampling window.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuClient {
    pub pid: i32,
    /// As IOKit records it (truncated to 16 characters).
    pub name: String,
    /// Share of the window the GPU ran this process's work, in percent (can exceed 100).
    pub percent: f64,
}

/// Per-process GPU usage between two samples (times are seconds on the `Reader` clock).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSample {
    pub at: f64,
    /// When the previous sample was taken: the window this sample covers is (window_start, at].
    pub window_start: f64,
    pub own_pid: i32,
    /// Every process with GPU time in the window, our own included, biggest first.
    pub clients: Vec<GpuClient>,
}

// ---------------------------------------------------------------------------------------
// pure parsing

/// "pid 413, WindowServer" -> (413, "WindowServer"). Unparseable -> (-1, whole string).
pub fn parse_creator(s: &str) -> (i32, String) {
    let Some(rest) = s.strip_prefix("pid ") else { return (-1, s.to_string()) };
    let Some((pid, name)) = rest.split_once(',') else { return (-1, s.to_string()) };
    match pid.trim().parse::<i32>() {
        Ok(p) => (p, name.trim().to_string()),
        Err(_) => (-1, s.to_string()),
    }
}

/// Case-insensitive process-name match. IOKit creator names are cut to 16 characters
/// (MAXCOMLEN), so a 15/16-character name also matches a longer pattern it is a prefix of.
pub fn name_matches(name: &str, pattern: &str) -> bool {
    let a = name.to_lowercase();
    let b = pattern.trim().to_lowercase();
    if b.is_empty() {
        return false;
    }
    a == b || (a.chars().count() >= 15 && b.starts_with(&a))
}

/// Per-process percentages from two cumulative-nanosecond snapshots.
/// `prev`/`cur` map a client's registry ID to its accumulated GPU ns; a client that appeared
/// mid-window counts from now. `info` maps registry ID to (pid, name).
pub fn diff_clients(
    prev: &HashMap<u64, u64>,
    cur: &HashMap<u64, u64>,
    info: &HashMap<u64, (i32, String)>,
    wall_secs: f64,
) -> Vec<GpuClient> {
    let mut by_pid: HashMap<i32, GpuClient> = HashMap::new();
    for (id, &ns) in cur {
        let before = prev.get(id).copied().unwrap_or(ns);
        if ns <= before {
            continue;
        }
        let Some((pid, name)) = info.get(id) else { continue };
        let pct = (ns - before) as f64 / (wall_secs.max(1e-6) * 1e9) * 100.0;
        by_pid
            .entry(*pid)
            .and_modify(|c| c.percent += pct)
            .or_insert(GpuClient { pid: *pid, name: name.clone(), percent: pct });
    }
    let mut v: Vec<GpuClient> = by_pid.into_values().collect();
    v.sort_by(|a, b| b.percent.partial_cmp(&a.percent).unwrap_or(std::cmp::Ordering::Equal));
    v
}

// ---------------------------------------------------------------------------------------
// FFI declarations

type CFTypeRef = *const c_void;
type IoObject = u32;

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGEventSourceSecondsSinceLastEventType(state_id: i32, event_type: u32) -> f64;
    fn CGSessionCopyCurrentDictionary() -> CFTypeRef;
    fn CGMainDisplayID() -> u32;
    fn CGDisplayIsAsleep(display: u32) -> u32;
}

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IOPSCopyPowerSourcesInfo() -> CFTypeRef;
    fn IOPSGetProvidingPowerSourceType(snapshot: CFTypeRef) -> CFTypeRef;
    fn IOPMCopyAssertionsByProcess(out: *mut CFTypeRef) -> i32;
    fn IOServiceMatching(name: *const c_char) -> CFTypeRef;
    fn IOServiceGetMatchingService(main_port: u32, matching: CFTypeRef) -> IoObject;
    fn IOServiceGetMatchingServices(main_port: u32, matching: CFTypeRef, iter: *mut IoObject) -> i32;
    fn IOIteratorNext(iter: IoObject) -> IoObject;
    fn IOObjectRelease(obj: IoObject) -> i32;
    fn IORegistryEntryGetChildIterator(entry: IoObject, plane: *const c_char, iter: *mut IoObject) -> i32;
    fn IORegistryEntryCreateCFProperty(entry: IoObject, key: CFTypeRef, alloc: CFTypeRef, options: u32) -> CFTypeRef;
    fn IORegistryEntryGetRegistryEntryID(entry: IoObject, id: *mut u64) -> i32;
}

// Makes sure the Foundation classes (NSProcessInfo) are loaded.
#[link(name = "Foundation", kind = "framework")]
extern "C" {}

const HID_SYSTEM_STATE: i32 = 1; // kCGEventSourceStateHIDSystemState
const ANY_INPUT_EVENT: u32 = !0; // kCGAnyInputEventType

// ---------------------------------------------------------------------------------------
// small CF helpers

/// Wrap a +1 (Create/Copy rule) CF object; None for null.
unsafe fn owned(r: CFTypeRef) -> Option<CFType> {
    if r.is_null() {
        None
    } else {
        Some(CFType::wrap_under_create_rule(r))
    }
}

fn cf_i64(t: &CFType) -> Option<i64> {
    t.downcast::<CFNumber>().and_then(|n| n.to_i64())
}

fn cf_string(t: &CFType) -> Option<String> {
    t.downcast::<CFString>().map(|s| s.to_string())
}

/// RAII for an io_object_t.
struct Io(IoObject);
impl Drop for Io {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe { IOObjectRelease(self.0) };
        }
    }
}

/// IORegistryEntryCreateCFProperty (Create rule).
fn io_property(entry: IoObject, key: &str) -> Option<CFType> {
    let k = CFString::new(key);
    unsafe { owned(IORegistryEntryCreateCFProperty(entry, k.as_concrete_TypeRef() as CFTypeRef, std::ptr::null(), 0)) }
}

// ---------------------------------------------------------------------------------------
// individual readings

/// Seconds since the last HID event via CoreGraphics. Needs no permission.
fn idle_cg() -> Option<f64> {
    let v = unsafe { CGEventSourceSecondsSinceLastEventType(HID_SYSTEM_STATE, ANY_INPUT_EVENT) };
    (v.is_finite() && v >= 0.0).then_some(v)
}

/// IOHIDSystem "HIDIdleTime" (ns) through an already-open service.
fn idle_iohid(svc: IoObject) -> Option<f64> {
    let v = io_property(svc, "HIDIdleTime")?;
    cf_i64(&v).map(|ns| ns as f64 / 1e9).filter(|s| *s >= 0.0)
}

/// true on AC (or anything but battery/UPS), false on battery, None when unknown.
pub fn read_on_ac() -> Option<bool> {
    unsafe {
        // Create rule for the snapshot; the type string is Get rule (owned by the snapshot).
        let snap = owned(IOPSCopyPowerSourcesInfo())?;
        let t = IOPSGetProvidingPowerSourceType(snap.as_CFTypeRef());
        if t.is_null() {
            return None;
        }
        let s = CFType::wrap_under_get_rule(t);
        match cf_string(&s)?.as_str() {
            "AC Power" => Some(true),
            "Battery Power" | "UPS Power" => Some(false),
            _ => None,
        }
    }
}

/// CGSessionCopyCurrentDictionary -> CGSSessionScreenIsLocked (the key exists only while locked).
/// None outside a GUI login session.
pub fn read_locked() -> Option<bool> {
    unsafe {
        let d = owned(CGSessionCopyCurrentDictionary())?;
        let d = d.downcast::<CFDictionary>()?;
        let key = CFString::new("CGSSessionScreenIsLocked");
        match d.find(key.as_concrete_TypeRef() as *const c_void) {
            None => Some(false),
            Some(v) => {
                let t = CFType::wrap_under_get_rule(*v);
                Some(t.downcast::<CFBoolean>().map(bool::from).or_else(|| cf_i64(&t).map(|n| n != 0)).unwrap_or(true))
            }
        }
    }
}

pub fn read_display_asleep() -> Option<bool> {
    let id = unsafe { CGMainDisplayID() };
    if id == 0 {
        return None;
    }
    Some(unsafe { CGDisplayIsAsleep(id) } != 0)
}

/// Another process holding a PreventUserIdleDisplaySleep / NoDisplaySleepAssertion: returns
/// Some(Some(name)) when held, Some(None) when not, None when the query fails.
pub fn read_media_assertion(own_pid: i32) -> Option<Option<String>> {
    unsafe {
        let mut out: CFTypeRef = std::ptr::null();
        if IOPMCopyAssertionsByProcess(&mut out) != 0 {
            return None;
        }
        let dict = owned(out)?.downcast::<CFDictionary>()?;
        let (keys, values) = dict.get_keys_and_values();
        for (k, v) in keys.into_iter().zip(values) {
            let pid = cf_i64(&CFType::wrap_under_get_rule(k as CFTypeRef)).unwrap_or(-1);
            if pid == own_pid as i64 {
                continue;
            }
            let Some(list) = CFType::wrap_under_get_rule(v as CFTypeRef).downcast::<CFArray>() else { continue };
            for item in list.get_all_values() {
                let Some(a) = CFType::wrap_under_get_rule(item as CFTypeRef).downcast::<CFDictionary>() else { continue };
                let get = |key: &str| {
                    let ks = CFString::new(key);
                    a.find(ks.as_concrete_TypeRef() as *const c_void).map(|p| CFType::wrap_under_get_rule(*p))
                };
                let Some(ty) = get("AssertType").and_then(|t| cf_string(&t)) else { continue };
                if ty != "PreventUserIdleDisplaySleep" && ty != "NoDisplaySleepAssertion" {
                    continue;
                }
                if get("AssertLevel").and_then(|t| cf_i64(&t)) == Some(0) {
                    continue;
                }
                let name = get("Process Name").and_then(|t| cf_string(&t)).or_else(|| get("AssertName").and_then(|t| cf_string(&t)));
                return Some(Some(name.unwrap_or_else(|| format!("pid {pid}"))));
            }
        }
        Some(None)
    }
}

/// NSProcessInfo.thermalState and isLowPowerModeEnabled.
pub fn read_thermal_and_lpm() -> (Option<Thermal>, Option<bool>) {
    unsafe {
        let pi: *mut Object = msg_send![class!(NSProcessInfo), processInfo];
        if pi.is_null() {
            return (None, None);
        }
        let t: isize = msg_send![pi, thermalState];
        let lpm: objc::runtime::BOOL = msg_send![pi, isLowPowerModeEnabled];
        let thermal = match t {
            0 => Thermal::Nominal,
            1 => Thermal::Fair,
            2 => Thermal::Serious,
            _ => Thermal::Critical, // 3, and any future state: be conservative
        };
        (Some(thermal), Some(lpm != objc::runtime::NO))
    }
}

// ---------------------------------------------------------------------------------------
// per-process GPU time

/// Sum of the "accumulatedGPUTime" entries of an "AppUsage" array, in ns.
fn app_usage_ns(usage: &CFType) -> Option<u64> {
    let arr = usage.downcast::<CFArray>()?;
    let mut total = 0u64;
    let mut any = false;
    for item in arr.get_all_values() {
        let Some(d) = (unsafe { CFType::wrap_under_get_rule(item as CFTypeRef) }).downcast::<CFDictionary>() else { continue };
        let k = CFString::new("accumulatedGPUTime");
        if let Some(v) = d.find(k.as_concrete_TypeRef() as *const c_void) {
            if let Some(n) = cf_i64(&unsafe { CFType::wrap_under_get_rule(*v) }) {
                total = total.wrapping_add(n.max(0) as u64);
                any = true;
            }
        }
    }
    any.then_some(total)
}

/// Diffs the IOAccelerator user clients' cumulative GPU time between calls.
pub struct GpuMonitor {
    last: HashMap<u64, u64>,
    last_at: Option<f64>,
}

impl GpuMonitor {
    pub fn new() -> Self {
        GpuMonitor { last: HashMap::new(), last_at: None }
    }

    /// None on the first call (no baseline yet) or when the registry can't be read.
    pub fn sample(&mut self, now: f64, own_pid: i32) -> Option<GpuSample> {
        let mut cur: HashMap<u64, u64> = HashMap::new();
        let mut info: HashMap<u64, (i32, String)> = HashMap::new();
        let ok = unsafe { self.collect(&mut cur, &mut info) };
        let prev = std::mem::replace(&mut self.last, cur);
        let prev_at = self.last_at.replace(now);
        if !ok {
            self.last_at = None;
            return None;
        }
        let start = prev_at?;
        if now <= start {
            return None;
        }
        Some(GpuSample { at: now, window_start: start, own_pid, clients: diff_clients(&prev, &self.last, &info, now - start) })
    }

    /// Walk IOAccelerator -> children with "AppUsage". True if the registry was readable.
    unsafe fn collect(&self, cur: &mut HashMap<u64, u64>, info: &mut HashMap<u64, (i32, String)>) -> bool {
        let name = CString::new("IOAccelerator").unwrap();
        let matching = IOServiceMatching(name.as_ptr()); // consumed by the call below
        if matching.is_null() {
            return false;
        }
        let mut iter: IoObject = 0;
        if IOServiceGetMatchingServices(0, matching, &mut iter) != 0 {
            return false;
        }
        let iter = Io(iter);
        let plane = CString::new("IOService").unwrap();
        loop {
            let accel = Io(IOIteratorNext(iter.0));
            if accel.0 == 0 {
                break;
            }
            let mut children: IoObject = 0;
            if IORegistryEntryGetChildIterator(accel.0, plane.as_ptr(), &mut children) != 0 {
                continue;
            }
            let children = Io(children);
            loop {
                let child = Io(IOIteratorNext(children.0));
                if child.0 == 0 {
                    break;
                }
                let Some(ns) = io_property(child.0, "AppUsage").and_then(|u| app_usage_ns(&u)) else { continue };
                let mut id = 0u64;
                if IORegistryEntryGetRegistryEntryID(child.0, &mut id) != 0 {
                    continue;
                }
                let creator = io_property(child.0, "IOUserClientCreator").and_then(|c| cf_string(&c)).unwrap_or_default();
                cur.insert(id, ns);
                info.insert(id, parse_creator(&creator));
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------------------
// the reader

/// Owns the caches (IOHIDSystem handle, GPU baseline) and the clock the policy runs on.
pub struct Reader {
    t0: Instant,
    pub own_pid: i32,
    hid: IoObject,
    gpu: GpuMonitor,
    /// Which API answered the last idle query (diagnostics).
    pub idle_source: &'static str,
}

impl Reader {
    pub fn new() -> Reader {
        let hid = unsafe {
            let name = CString::new("IOHIDSystem").unwrap();
            IOServiceGetMatchingService(0, IOServiceMatching(name.as_ptr()))
        };
        Reader { t0: Instant::now(), own_pid: std::process::id() as i32, hid, gpu: GpuMonitor::new(), idle_source: "none" }
    }

    /// Seconds on the reader's monotonic clock.
    pub fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }

    /// Input idle seconds: CoreGraphics HID state, falling back to IOHIDSystem.
    pub fn idle(&mut self) -> Option<f64> {
        if let Some(v) = idle_cg() {
            self.idle_source = "CGEventSource";
            return Some(v);
        }
        if self.hid != 0 {
            if let Some(v) = idle_iohid(self.hid) {
                self.idle_source = "IOHIDSystem";
                return Some(v);
            }
        }
        self.idle_source = "none";
        None
    }

    /// The 10 Hz poll: input idle and screen lock.
    pub fn fast(&mut self, s: &mut Signals) {
        s.idle_s = self.idle();
        s.locked = read_locked();
    }

    /// The 1 Hz read of everything else (not the GPU monitor).
    pub fn slow(&mut self, s: &mut Signals) {
        s.on_ac = read_on_ac();
        s.display_asleep = read_display_asleep();
        s.media_app = read_media_assertion(self.own_pid).flatten();
        let (t, l) = read_thermal_and_lpm();
        s.thermal = t;
        s.low_power = l;
    }

    pub fn gpu(&mut self) -> Option<GpuSample> {
        let now = self.now();
        self.gpu.sample(now, self.own_pid)
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        if self.hid != 0 {
            unsafe { IOObjectRelease(self.hid) };
        }
    }
}

// ---------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creator_parsing() {
        assert_eq!(parse_creator("pid 413, WindowServer"), (413, "WindowServer".into()));
        assert_eq!(parse_creator("pid 12345, Google Chrome He"), (12345, "Google Chrome He".into()));
        assert_eq!(parse_creator("pid x, Foo"), (-1, "pid x, Foo".into()));
        assert_eq!(parse_creator("kernel"), (-1, "kernel".into()));
        assert_eq!(parse_creator(""), (-1, String::new()));
    }

    #[test]
    fn name_matching() {
        assert!(name_matches("example-app", "Example-App"));
        assert!(name_matches("ExampleApp", "exampleapp"));
        assert!(!name_matches("Safari", "example-app"));
        assert!(!name_matches("x", ""));
        // 16-char truncation by IOKit
        assert!(name_matches("example-app-long", "example-app-long-name"));
        assert!(!name_matches("example", "example-app"));
    }

    #[test]
    fn client_diff() {
        let prev: HashMap<u64, u64> = [(1, 1_000_000_000), (2, 5_000_000_000), (3, 0)].into();
        // id 4 appears mid-window (counts from now), id 3 idle, id 1 and 2 belong to one pid
        let cur: HashMap<u64, u64> = [(1, 1_500_000_000), (2, 5_250_000_000), (3, 0), (4, 9_000_000_000)].into();
        let info: HashMap<u64, (i32, String)> = [
            (1, (10, "Safari".to_string())),
            (2, (10, "Safari".to_string())),
            (3, (11, "idle".to_string())),
            (4, (12, "new".to_string())),
        ]
        .into();
        let v = diff_clients(&prev, &cur, &info, 1.0);
        assert_eq!(v.len(), 1);
        assert_eq!(v[0].pid, 10);
        assert!((v[0].percent - 75.0).abs() < 1e-9);
    }

    #[test]
    fn counter_going_backwards_is_ignored() {
        let prev: HashMap<u64, u64> = [(1, 100)].into();
        let cur: HashMap<u64, u64> = [(1, 50)].into();
        let info: HashMap<u64, (i32, String)> = [(1, (1, "a".to_string()))].into();
        assert!(diff_clients(&prev, &cur, &info, 1.0).is_empty());
    }

    #[test]
    fn thermal_names() {
        assert!(Thermal::Serious.hot() && Thermal::Critical.hot());
        assert!(!Thermal::Fair.hot() && !Thermal::Nominal.hot());
        assert_eq!(Thermal::Fair.name(), "fair");
    }
}
