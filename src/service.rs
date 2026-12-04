//! `hunter service start|stop`: the per-user LaunchAgent that runs `hunter scan` in the
//! background. Used by the GUI and by scripts/install-service.sh.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

pub const LABEL: &str = "local.puzzle-hunter";

fn domain() -> String {
    format!("gui/{}", unsafe { libc::getuid() })
}

fn target() -> String {
    format!("{}/{}", domain(), LABEL)
}

pub fn plist_path() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
        .join("Library/LaunchAgents")
        .join(format!("{LABEL}.plist"))
}

pub fn is_loaded() -> bool {
    Command::new("/bin/launchctl")
        .args(["print", &target()])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn wait_unloaded(timeout: Duration) -> bool {
    let t = Instant::now();
    while t.elapsed() < timeout {
        if !is_loaded() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    !is_loaded()
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn bootout() {
    let _ = Command::new("/bin/launchctl").args(["bootout", &target()]).output();
}

/// Write the plist pointing at this executable and (re)load it.
pub fn start(puzzle: u32, data_dir: &Path) -> Result<(), String> {
    let exe = std::env::current_exe()
        .and_then(|p| p.canonicalize())
        .map_err(|e| format!("cannot locate hunter binary: {e}"))?;
    std::fs::create_dir_all(data_dir).map_err(|e| e.to_string())?;
    let plist = plist_path();
    std::fs::create_dir_all(plist.parent().unwrap()).map_err(|e| e.to_string())?;
    let log = data_dir.join("hunter.log");
    let args = [
        exe.display().to_string(),
        "scan".into(),
        "--puzzle".into(),
        puzzle.to_string(),
        "--keep-awake".into(),
        "--report-secs".into(),
        "300".into(),
        "--data-dir".into(),
        data_dir.display().to_string(),
    ];
    let args_xml: String = args.iter().map(|a| format!("    <string>{}</string>\n", xml_escape(a))).collect();
    let body = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{LABEL}</string>
  <key>ProgramArguments</key>
  <array>
{args_xml}  </array>
  <key>RunAtLoad</key><true/>
  <!-- Restart after crashes/errors, but not after a clean stop or a found key (exit 0). -->
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>60</integer>
  <key>Nice</key><integer>20</integer>
  <key>ProcessType</key><string>Standard</string>
  <key>LowPriorityIO</key><true/>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict>
</plist>
"#,
        log = xml_escape(&log.display().to_string())
    );
    std::fs::write(&plist, body).map_err(|e| format!("{}: {e}", plist.display()))?;

    if is_loaded() {
        bootout();
        if !wait_unloaded(Duration::from_secs(30)) {
            return Err("the previous hunter did not stop within 30s".into());
        }
    }
    let mut last_err = String::new();
    for _ in 0..5 {
        let out = Command::new("/bin/launchctl")
            .args(["bootstrap", &domain(), &plist.display().to_string()])
            .output()
            .map_err(|e| e.to_string())?;
        if out.status.success() {
            return Ok(());
        }
        last_err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        std::thread::sleep(Duration::from_secs(1));
    }
    Err(format!("launchctl bootstrap failed: {last_err}"))
}

/// Unload (SIGTERM -> the hunter saves its position) and remove the plist so it does not
/// come back at login. Returns whether it was running.
pub fn stop() -> Result<bool, String> {
    let was_loaded = is_loaded();
    if was_loaded {
        bootout();
        if !wait_unloaded(Duration::from_secs(30)) {
            return Err("hunter did not stop within 30s".into());
        }
    }
    let plist = plist_path();
    if plist.exists() {
        std::fs::remove_file(&plist).map_err(|e| format!("{}: {e}", plist.display()))?;
    }
    Ok(was_loaded)
}
