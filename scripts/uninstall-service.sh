#!/bin/bash
# Stop and remove the background hunter. Progress in ~/.puzzle-hunter is kept.
set -euo pipefail
LABEL="local.puzzle-hunter"
BIN="$HOME/.puzzle-hunter/bin/hunter"
if [ -x "$BIN" ]; then
  # SIGTERM -> the hunter saves its current chunk position and exits cleanly.
  "$BIN" service stop
else
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null && echo "stopped" || echo "was not running"
  rm -f "$HOME/Library/LaunchAgents/$LABEL.plist"
fi
echo "Progress kept in $HOME/.puzzle-hunter (delete it to start over)."
