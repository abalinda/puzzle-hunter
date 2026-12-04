#!/bin/bash
# Install (or reinstall) the background hunter (LaunchAgent local.puzzle-hunter).
#   scripts/install-service.sh [puzzle-number]      (default 71)
# Same thing the GUI's "Start hunting" button does. How hard it works is controlled live by
# ~/.puzzle-hunter/control.json (the GUI writes it): by default full GPU when you've been idle
# for 2 min, 25% duty while you're using the Mac, paused on battery.
set -euo pipefail
cd "$(dirname "$0")/.."

PUZZLE="${1:-71}"
DATA="$HOME/.puzzle-hunter"
BIN="$DATA/bin/hunter"

export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
# Stop the running service first so its binary is never replaced underneath it.
if [ -x "$BIN" ]; then "$BIN" service stop >/dev/null || true; fi
mkdir -p "$DATA/bin"
cp target/release/hunter "$BIN.new" && mv "$BIN.new" "$BIN"
"$BIN" service start --puzzle "$PUZZLE"

echo "  log:     tail -f $DATA/hunter.log"
echo "  status:  $BIN status --puzzle $PUZZLE"
echo "  stop:    scripts/uninstall-service.sh   (or the GUI: gui/build/PuzzleHunter.app)"
