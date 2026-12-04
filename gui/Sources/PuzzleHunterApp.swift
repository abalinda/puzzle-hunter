import SwiftUI

/// Menu-bar controller for the background puzzle hunter. The hunter itself runs as the
/// LaunchAgent `local.puzzle-hunter`; quitting this app never stops it.
@main
struct PuzzleHunterApp: App {
    @StateObject private var model = HunterModel()

    var body: some Scene {
        MenuBarExtra {
            PanelView(model: model, inWindow: false)
        } label: {
            Image(systemName: model.runState.menuSymbol)
        }
        .menuBarExtraStyle(.window)

        Window("Puzzle Hunter", id: "main") {
            PanelView(model: model, inWindow: true)
        }
        .windowResizability(.contentSize)
        .defaultLaunchBehavior(.presented)
    }
}
