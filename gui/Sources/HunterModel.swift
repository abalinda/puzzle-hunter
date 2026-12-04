import AppKit
import Foundation
import SwiftUI

// MARK: - Files written by the hunter / the GUI

/// ~/.puzzle-hunter/status.json, rewritten by the hunter every 2 s.
struct HunterStatus: Decodable {
    var pid: Int32
    var puzzle: Int
    var address: String
    var phase: String       // starting | scanning | stopping | stopped | found | error
    var mode: String        // full speed | throttled | paused
    var policy: String
    var reason: String
    var rate: Double
    var chunk_id: Double?
    var chunk_bits: Int
    var chunk_pct: Double
    var session_keys: Double
    var total_keys: Double
    var gpu_seconds: Double
    var range_keys: Double
    var coverage: Double
    var updated_at: Double
    var found: Bool
    var found_file: String?
    var error: String?
}

/// `hunter status --json`: totals from the progress database (works while stopped).
struct DbSummary: Decodable {
    var puzzle: Int
    var address: String
    var range_keys: Double
    var keys: Double
    var gpu_seconds: Double
    var avg_rate: Double
    var coverage: Double
}

struct PuzzleInfo: Decodable, Identifiable, Hashable {
    var n: Int
    var address: String
    var solved: Bool
    var id: Int { n }
}

/// ~/.puzzle-hunter/control.json. The hunter re-reads it within 1 s; `puzzle` is GUI-only.
struct ControlSettings: Codable, Equatable {
    var mode = "auto"           // idle_only | auto | always | paused
    var active_duty = 0.25
    var idle_after = 120.0
    var run_on_battery = false
    var keep_awake = true
    var full_duty = 0.95        // max GPU share at full speed (0.5...1.0)
    var ramp_secs = 45.0        // seconds to climb to full speed once you are away (kept, not shown)
    var yield_to_gpu_apps = true // back off while another app does heavy GPU work
    var puzzle = 71

    init() {}

    init(from d: Decoder) throws {
        let c = try d.container(keyedBy: CodingKeys.self)
        let def = ControlSettings()
        mode = (try? c.decodeIfPresent(String.self, forKey: .mode)) ?? def.mode
        active_duty = (try? c.decodeIfPresent(Double.self, forKey: .active_duty)) ?? def.active_duty
        idle_after = (try? c.decodeIfPresent(Double.self, forKey: .idle_after)) ?? def.idle_after
        run_on_battery = (try? c.decodeIfPresent(Bool.self, forKey: .run_on_battery)) ?? def.run_on_battery
        keep_awake = (try? c.decodeIfPresent(Bool.self, forKey: .keep_awake)) ?? def.keep_awake
        full_duty = (try? c.decodeIfPresent(Double.self, forKey: .full_duty)) ?? def.full_duty
        ramp_secs = (try? c.decodeIfPresent(Double.self, forKey: .ramp_secs)) ?? def.ramp_secs
        yield_to_gpu_apps = (try? c.decodeIfPresent(Bool.self, forKey: .yield_to_gpu_apps)) ?? def.yield_to_gpu_apps
        puzzle = (try? c.decodeIfPresent(Int.self, forKey: .puzzle)) ?? def.puzzle
    }
}

enum RunState: Equatable {
    case stopped, starting, running, throttled, paused, stopping, found, error, notResponding

    var title: String {
        switch self {
        case .stopped: return "Stopped"
        case .starting: return "Starting…"
        case .running: return "Hunting at full speed"
        case .throttled: return "Hunting, throttled"
        case .paused: return "Paused"
        case .stopping: return "Stopping…"
        case .found: return "KEY FOUND"
        case .error: return "Error"
        case .notResponding: return "Not responding"
        }
    }

    var symbol: String {
        switch self {
        case .stopped: return "stop.circle"
        case .starting, .stopping: return "hourglass.circle"
        case .running: return "bolt.circle.fill"
        case .throttled: return "tortoise.circle.fill"
        case .paused: return "pause.circle.fill"
        case .found: return "checkmark.seal.fill"
        case .error, .notResponding: return "exclamationmark.triangle.fill"
        }
    }

    /// Menu-bar icon (outline vs filled makes running obvious at a glance).
    var menuSymbol: String {
        switch self {
        case .stopped: return "bitcoinsign.circle"
        case .starting, .stopping: return "hourglass"
        case .running: return "bitcoinsign.circle.fill"
        case .throttled: return "tortoise.fill"
        case .paused: return "pause.circle"
        case .found: return "checkmark.seal.fill"
        case .error, .notResponding: return "exclamationmark.triangle"
        }
    }

    var color: Color {
        switch self {
        case .stopped: return .secondary
        case .starting, .stopping: return .blue
        case .running: return .green
        case .throttled: return .yellow
        case .paused: return .orange
        case .found: return .green
        case .error, .notResponding: return .red
        }
    }
}

// MARK: - Shell helper

enum Shell {
    /// Run a program and return its exit code and combined stdout+stderr.
    static func run(_ path: String, _ args: [String]) -> (code: Int32, output: String) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: path)
        p.arguments = args
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        do { try p.run() } catch { return (-1, error.localizedDescription) }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return (p.terminationStatus, String(decoding: data, as: UTF8.self))
    }
}

struct GuiError: LocalizedError {
    var errorDescription: String?
    init(_ s: String) { errorDescription = s }
}

// MARK: - Model

@MainActor
final class HunterModel: ObservableObject {
    nonisolated static let label = "local.puzzle-hunter"

    @Published var settings: ControlSettings {
        didSet { if settings != oldValue { saveSettings() } }
    }
    @Published private(set) var status: HunterStatus?
    @Published private(set) var statusFresh = false
    @Published private(set) var agentLoaded = false
    @Published private(set) var db: DbSummary?
    @Published private(set) var puzzles: [PuzzleInfo] = []
    @Published private(set) var logLines: [String] = []
    @Published private(set) var foundFiles: [URL] = []
    @Published private(set) var busy: RunState? = nil   // .starting / .stopping while a command runs
    @Published var lastError: String?

    let dataDir = URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".puzzle-hunter")
    var installedBin: URL { dataDir.appendingPathComponent("bin/hunter") }
    var logURL: URL { dataDir.appendingPathComponent("hunter.log") }
    let repoBin: URL? = (Bundle.main.object(forInfoDictionaryKey: "HunterRepo") as? String)
        .map { URL(fileURLWithPath: $0).appendingPathComponent("target/release/hunter") }

    private var timer: Timer?
    private var tick = 0
    private var startRequestedAt: Date?
    private var agentCheckInFlight = false
    private var dbCheckInFlight = false

    init() {
        let url = URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".puzzle-hunter/control.json")
        if let data = try? Data(contentsOf: url), let s = try? JSONDecoder().decode(ControlSettings.self, from: data) {
            settings = s
        } else {
            settings = ControlSettings()
        }
        refresh()
        loadPuzzles()
        let t = Timer(timeInterval: 2.0, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refresh() }
        }
        RunLoop.main.add(t, forMode: .common)
        timer = t
    }

    // MARK: derived state

    /// True when the background service is loaded (or being started): show "Stop".
    var isActive: Bool { agentLoaded || busy == .starting }

    var runState: RunState {
        if !foundFiles.isEmpty { return .found }
        if let b = busy { return b }
        if let s = status, statusFresh {
            switch s.phase {
            case "starting": return .starting
            case "stopping": return .stopping
            case "scanning":
                switch s.mode {
                case "full speed": return .running
                case "throttled": return .throttled
                default: return .paused
                }
            default: break
            }
        }
        if agentLoaded {
            if let s = status, s.phase == "error" { return .error }
            if let t = startRequestedAt, Date().timeIntervalSince(t) < 20 { return .starting }
            return .notResponding
        }
        return .stopped
    }

    var stateDetail: String {
        switch runState {
        case .stopped: return "Not running. Press Start to hunt in the background."
        case .starting: return "Loading the GPU kernel and running a quick self-test…"
        case .stopping: return "Saving progress…"
        case .running, .throttled, .paused: return status.map { $0.reason.capitalizedFirst } ?? ""
        case .found: return "A private key was found. See below."
        case .error: return status?.error ?? lastError ?? "The hunter exited with an error. launchd retries every minute."
        case .notResponding: return "The background hunter isn't updating its status. Check the log."
        }
    }

    /// The puzzle being hunted right now, or the one selected for the next start.
    var displayPuzzle: Int { (statusFresh ? status?.puzzle : nil) ?? settings.puzzle }

    var displayAddress: String {
        if statusFresh, let s = status { return s.address }
        return puzzles.first(where: { $0.n == settings.puzzle })?.address ?? db?.address ?? ""
    }

    var liveRate: Double { statusFresh ? (status?.rate ?? 0) : 0 }

    // MARK: polling

    func refresh() {
        tick += 1
        readStatus()
        readLog()
        scanFoundFiles()
        refreshAgentState()
        if tick % 5 == 1 || !statusFresh { refreshDb() }
    }

    private func readStatus() {
        let url = dataDir.appendingPathComponent("status.json")
        guard let data = try? Data(contentsOf: url),
              let s = try? JSONDecoder().decode(HunterStatus.self, from: data) else {
            status = nil
            statusFresh = false
            return
        }
        status = s
        let age = Date().timeIntervalSince1970 - s.updated_at
        let alive = kill(s.pid, 0) == 0
        let live = ["starting", "scanning", "stopping"].contains(s.phase)
        statusFresh = live && alive && age < 10
    }

    private func readLog() {
        guard let h = try? FileHandle(forReadingFrom: logURL) else { logLines = []; return }
        defer { try? h.close() }
        let size = (try? h.seekToEnd()) ?? 0
        try? h.seek(toOffset: size > 12_288 ? size - 12_288 : 0)
        let text = String(decoding: (try? h.readToEnd()) ?? Data(), as: UTF8.self)
        var lines = text.split(separator: "\n", omittingEmptySubsequences: true).map(String.init)
        if size > 12_288, !lines.isEmpty { lines.removeFirst() } // partial line
        logLines = Array(lines.suffix(10))
    }

    private func scanFoundFiles() {
        let files = (try? FileManager.default.contentsOfDirectory(at: dataDir, includingPropertiesForKeys: nil)) ?? []
        foundFiles = files.filter { $0.lastPathComponent.hasPrefix("FOUND-puzzle-") }.sorted { $0.path < $1.path }
    }

    private func refreshAgentState() {
        guard !agentCheckInFlight else { return }
        agentCheckInFlight = true
        let target = "gui/\(getuid())/\(Self.label)"
        Task.detached {
            let loaded = Shell.run("/bin/launchctl", ["print", target]).code == 0
            await MainActor.run {
                self.agentLoaded = loaded
                self.agentCheckInFlight = false
            }
        }
    }

    /// The newest hunter binary we can find (the repo build may be newer than the installed copy).
    private func hunterBinaryForQueries() -> URL? {
        let fm = FileManager.default
        let candidates = [installedBin, repoBin].compactMap { $0 }.filter { fm.isExecutableFile(atPath: $0.path) }
        func mtime(_ u: URL) -> Date { (try? fm.attributesOfItem(atPath: u.path)[.modificationDate] as? Date) ?? .distantPast }
        return candidates.max { mtime($0) < mtime($1) }
    }

    func refreshDb() {
        guard !dbCheckInFlight, let bin = hunterBinaryForQueries() else { return }
        dbCheckInFlight = true
        let args = ["status", "--puzzle", "\(settings.puzzle)", "--json", "--data-dir", dataDir.path]
        Task.detached {
            let r = Shell.run(bin.path, args)
            let summary = r.code == 0 ? try? JSONDecoder().decode(DbSummary.self, from: Data(r.output.utf8)) : nil
            await MainActor.run {
                self.db = summary
                self.dbCheckInFlight = false
            }
        }
    }

    private func loadPuzzles() {
        guard let bin = hunterBinaryForQueries() else {
            puzzles = [PuzzleInfo(n: 71, address: "1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU", solved: false)]
            return
        }
        Task.detached {
            let r = Shell.run(bin.path, ["list", "--open", "--json"])
            let list = (try? JSONDecoder().decode([PuzzleInfo].self, from: Data(r.output.utf8))) ?? []
            await MainActor.run {
                self.puzzles = list.filter { $0.n <= 127 && !$0.solved }
                self.refreshDb()
            }
        }
    }

    // MARK: settings

    private func saveSettings() {
        do {
            try FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            try enc.encode(settings).write(to: dataDir.appendingPathComponent("control.json"), options: .atomic)
        } catch {
            lastError = "Could not save settings: \(error.localizedDescription)"
        }
        refreshDb()
    }

    // MARK: start / stop

    func start() {
        guard busy == nil, !agentLoaded else { return }
        busy = .starting
        lastError = nil
        startRequestedAt = Date()
        saveSettings()
        let puzzle = settings.puzzle
        let installed = installedBin
        let repo = repoBin
        let dir = dataDir
        Task.detached {
            var err: String?
            do {
                try HunterModel.installBinaryIfNeeded(installed: installed, repo: repo)
                let r = Shell.run(installed.path, ["service", "start", "--puzzle", "\(puzzle)", "--data-dir", dir.path])
                if r.code != 0 { err = r.output.trimmingCharacters(in: .whitespacesAndNewlines) }
            } catch {
                err = error.localizedDescription
            }
            let finalErr = err
            await MainActor.run {
                self.busy = nil
                self.lastError = finalErr
                self.refresh()
            }
        }
    }

    func stop() {
        guard busy == nil else { return }
        busy = .stopping
        lastError = nil
        startRequestedAt = nil
        let installed = installedBin
        Task.detached {
            var err: String?
            if FileManager.default.isExecutableFile(atPath: installed.path) {
                let r = Shell.run(installed.path, ["service", "stop"])
                if r.code != 0 { err = r.output.trimmingCharacters(in: .whitespacesAndNewlines) }
            } else {
                _ = Shell.run("/bin/launchctl", ["bootout", "gui/\(getuid())/\(HunterModel.label)"])
                let plist = URL(fileURLWithPath: NSHomeDirectory())
                    .appendingPathComponent("Library/LaunchAgents/\(HunterModel.label).plist")
                try? FileManager.default.removeItem(at: plist)
            }
            let finalErr = err
            await MainActor.run {
                self.busy = nil
                self.lastError = finalErr
                self.refresh()
            }
        }
    }

    /// Copy target/release/hunter into ~/.puzzle-hunter/bin when it's missing or older.
    /// Only called while the service is stopped; the copy is renamed into place atomically.
    nonisolated static func installBinaryIfNeeded(installed: URL, repo: URL?) throws {
        let fm = FileManager.default
        let repoExists = repo.map { fm.isExecutableFile(atPath: $0.path) } ?? false
        let installedExists = fm.isExecutableFile(atPath: installed.path)
        guard repoExists, let repo else {
            if installedExists { return }
            throw GuiError("No hunter binary found. Run `cargo build --release` in the project folder first.")
        }
        if installedExists {
            let rm = (try? fm.attributesOfItem(atPath: repo.path)[.modificationDate] as? Date) ?? .distantPast
            let im = (try? fm.attributesOfItem(atPath: installed.path)[.modificationDate] as? Date) ?? .distantPast
            if rm <= im { return }
        }
        try fm.createDirectory(at: installed.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmp = installed.appendingPathExtension("new")
        try? fm.removeItem(at: tmp)
        try fm.copyItem(at: repo, to: tmp)
        if installedExists {
            _ = try fm.replaceItemAt(installed, withItemAt: tmp)
        } else {
            try fm.moveItem(at: tmp, to: installed)
        }
    }
}

// MARK: - Formatting

enum Fmt {
    static func count(_ n: Double) -> String {
        let units: [(Double, String)] = [(1e18, "E"), (1e15, "P"), (1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")]
        for (scale, u) in units where n >= scale {
            return String(format: "%.2f %@", n / scale, u)
        }
        return String(format: "%.0f", n)
    }

    static func rate(_ r: Double) -> String {
        r >= 1e9 ? String(format: "%.2f G keys/s", r / 1e9) : String(format: "%.1f M keys/s", r / 1e6)
    }

    static func duration(_ secs: Double) -> String {
        guard secs.isFinite, secs > 0 else { return "—" }
        let years = secs / (365.25 * 86400)
        if years >= 1 { return "\(count(years)) years" }
        if secs >= 86400 { return String(format: "%.1f days", secs / 86400) }
        return String(format: "%.1f hours", secs / 3600)
    }
}

extension String {
    var capitalizedFirst: String { prefix(1).uppercased() + dropFirst() }
}
