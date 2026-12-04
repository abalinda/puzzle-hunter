import AppKit
import SwiftUI

struct PanelView: View {
    @ObservedObject var model: HunterModel
    var inWindow: Bool
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            if !model.foundFiles.isEmpty { foundBanner }
            controlButton
            if let err = model.lastError { errorBox(err) }
            stats
            Divider()
            settingsBox
            Divider()
            logBox
            Divider()
            footer
        }
        .padding(16)
        .frame(width: 460)
    }

    // MARK: header

    private var header: some View {
        HStack(alignment: .center, spacing: 12) {
            Image(systemName: model.runState.symbol)
                .font(.system(size: 30))
                .foregroundStyle(model.runState.color)
                .frame(width: 38)
            VStack(alignment: .leading, spacing: 2) {
                Text(model.runState.title).font(.title3.bold())
                Text(model.stateDetail)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 8)
            VStack(alignment: .trailing, spacing: 2) {
                Text("Puzzle #\(model.displayPuzzle)").font(.headline)
                Text(shortAddress(model.displayAddress))
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .help(model.displayAddress)
            }
        }
    }

    private func shortAddress(_ a: String) -> String {
        a.count > 16 ? "\(a.prefix(8))…\(a.suffix(6))" : a
    }

    // MARK: found

    private var foundBanner: some View {
        VStack(alignment: .leading, spacing: 8) {
            Label("Private key found!", systemImage: "checkmark.seal.fill")
                .font(.title2.bold())
                .foregroundStyle(.green)
            ForEach(model.foundFiles, id: \.self) { url in
                HStack {
                    Text(url.path)
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .lineLimit(2)
                    Spacer()
                    Button("Reveal in Finder") {
                        NSWorkspace.shared.activateFileViewerSelecting([url])
                    }
                }
            }
            Text("Do NOT spend it through the public mempool: the revealed public key lets bots recompute the key in seconds and outbid you. Sign offline and submit privately to a mining pool.")
                .font(.caption)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.green.opacity(0.15), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.green, lineWidth: 2))
    }

    // MARK: start / stop

    private var controlButton: some View {
        VStack(alignment: .leading, spacing: 6) {
            if model.isActive {
                Button(role: .destructive) {
                    model.stop()
                } label: {
                    Label("Stop hunting", systemImage: "stop.fill")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 4)
                }
                .buttonStyle(.borderedProminent)
                .tint(.red)
            } else {
                Button {
                    model.start()
                } label: {
                    Label("Start hunting", systemImage: "play.fill")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 4)
                }
                .buttonStyle(.borderedProminent)
                .tint(.green)
            }
            Text(model.isActive
                 ? "Runs as a background service, also after you quit this app or restart the Mac. Stop saves progress."
                 : "Starts a background service. Progress is saved and resumes where it left off.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .controlSize(.large)
        .disabled(model.busy != nil)
    }

    private func errorBox(_ err: String) -> some View {
        Text(err)
            .font(.caption.monospaced())
            .foregroundStyle(.red)
            .textSelection(.enabled)
            .padding(8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.red.opacity(0.1), in: RoundedRectangle(cornerRadius: 6))
    }

    // MARK: stats

    private var stats: some View {
        let s = model.statusFresh ? model.status : nil
        let total = s?.total_keys ?? model.db?.keys ?? 0
        let gpuSecs = s?.gpu_seconds ?? model.db?.gpu_seconds ?? 0
        let range = s?.range_keys ?? model.db?.range_keys ?? 0
        let rateForEta = model.liveRate > 0 ? model.liveRate : (model.db?.avg_rate ?? 0)
        return Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 6) {
            row("Speed", model.statusFresh ? Fmt.rate(model.liveRate) : "—", bold: true)
            row("Current chunk", s.flatMap { st in
                st.chunk_id.map { String(format: "#%.0f · %.1f%% of 2^%d keys", $0, st.chunk_pct, st.chunk_bits) }
            } ?? "—")
            row("This session", s.map { "\(Fmt.count($0.session_keys)) keys" } ?? "—")
            row("Total scanned", "\(Fmt.count(total)) keys · \(String(format: "%.1f", gpuSecs / 3600)) GPU-hours")
            row("Range covered", range > 0 ? String(format: "%.2e of 2^%d keys", total / range, max(model.displayPuzzle - 1, 0)) : "—")
            row("Whole range at this rate", rateForEta > 0 && range > 0 ? Fmt.duration(range / rateForEta) : "—")
        }
        .font(.callout)
    }

    private func row(_ label: String, _ value: String, bold: Bool = false) -> some View {
        GridRow {
            Text(label).foregroundStyle(.secondary)
            Text(value)
                .monospacedDigit()
                .fontWeight(bold ? .semibold : .regular)
                .textSelection(.enabled)
        }
    }

    // MARK: settings

    private var modeDescription: String {
        let cap = Int((model.settings.full_duty * 100).rounded())
        let full = cap < 100 ? "Full speed (up to \(cap)% of the GPU)" : "Full speed"
        let battery = model.settings.run_on_battery ? "Keeps running on battery." : "Pauses on battery."
        switch model.settings.mode {
        case "idle_only":
            return "\(full) after \(Int(model.settings.idle_after)) s without keyboard/mouse input; paused while you use the Mac. \(battery)"
        case "always":
            return "\(full) all the time, even while you use the Mac. \(battery)"
        case "paused":
            return "The hunter stays loaded but the GPU is idle."
        default:
            return "\(full) when idle; \(Int(model.settings.active_duty * 100))% of the GPU while you use the Mac. \(battery)"
        }
    }

    private var settingsBox: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("When to hunt").font(.headline)
                Spacer()
                Text("changes apply within 1 s").font(.caption2).foregroundStyle(.secondary)
            }
            Picker("Mode", selection: $model.settings.mode) {
                Text("Only when idle").tag("idle_only")
                Text("Auto").tag("auto")
                Text("Always").tag("always")
                Text("Paused").tag("paused")
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            Text(modeDescription)
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text("GPU share while you're using the Mac")
                    Spacer()
                    Text("\(Int((model.settings.active_duty * 100).rounded()))%").monospacedDigit()
                }
                Slider(value: $model.settings.active_duty, in: 0.05...1.0, step: 0.05)
            }
            .disabled(model.settings.mode != "auto")
            .opacity(model.settings.mode == "auto" ? 1 : 0.5)

            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text("Max GPU at full speed")
                    Spacer()
                    Text("\(Int((model.settings.full_duty * 100).rounded()))%").monospacedDigit()
                }
                Slider(value: $model.settings.full_duty, in: 0.5...1.0, step: 0.05)
                Text("Leaves headroom for other apps; the UI stays smooth either way.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .disabled(model.settings.mode == "paused")
            .opacity(model.settings.mode == "paused" ? 0.5 : 1)

            Stepper(value: $model.settings.idle_after, in: 30...3600, step: 30) {
                Text("Counts as idle after \(Int(model.settings.idle_after)) s without input")
            }
            .disabled(model.settings.mode == "always" || model.settings.mode == "paused")

            Toggle("Pause for heavy GPU apps", isOn: $model.settings.yield_to_gpu_apps)
                .help("Drops to a trickle while another app (video editing, games, renders) uses more than a quarter of the GPU. Not used in Always mode.")
                .disabled(model.settings.mode == "always" || model.settings.mode == "paused")
            Toggle("Run on battery", isOn: $model.settings.run_on_battery)
            Toggle("Keep Mac awake while on the charger", isOn: $model.settings.keep_awake)

            HStack {
                Text("Puzzle")
                Picker("Puzzle", selection: $model.settings.puzzle) {
                    ForEach(puzzleChoices) { p in
                        Text("#\(p.n)   \(p.address)").tag(p.n)
                    }
                }
                .labelsHidden()
                .disabled(model.isActive)
            }
            if model.isActive {
                Text("Stop hunting to switch puzzles.").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var puzzleChoices: [PuzzleInfo] {
        var list = model.puzzles
        if !list.contains(where: { $0.n == model.settings.puzzle }) {
            list.insert(PuzzleInfo(n: model.settings.puzzle, address: model.displayAddress, solved: false), at: 0)
        }
        return list
    }

    // MARK: log

    private var logBox: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Log").font(.headline)
                Spacer()
                Button("Open full log") { NSWorkspace.shared.open(model.logURL) }
                    .buttonStyle(.link)
            }
            ScrollView {
                Text(model.logLines.isEmpty ? "(no log yet)" : model.logLines.joined(separator: "\n"))
                    .font(.system(size: 10, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            .defaultScrollAnchor(.bottom)
            .frame(height: 130)
            .padding(6)
            .background(Color.secondary.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
        }
    }

    // MARK: footer

    private var footer: some View {
        HStack(alignment: .top) {
            if !inWindow {
                Button("Open window") {
                    openWindow(id: "main")
                    NSApp.activate(ignoringOtherApps: true)
                }
            }
            Button("Data folder") { NSWorkspace.shared.open(model.dataDir) }
            Spacer()
            VStack(alignment: .trailing, spacing: 2) {
                Button("Quit app") { NSApp.terminate(nil) }
                Text(model.isActive ? "Hunting continues without the app" : "Nothing is running")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
    }
}
