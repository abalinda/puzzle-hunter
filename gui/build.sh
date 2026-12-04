#!/bin/bash
# Build gui/build/PuzzleHunter.app with swiftc (Command Line Tools are enough; no Xcode).
set -euo pipefail
cd "$(dirname "$0")"
REPO="$(cd .. && pwd)"
APP="build/PuzzleHunter.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

swiftc -O -swift-version 5 \
  -target arm64-apple-macos15.0 \
  -sdk "$(xcrun --show-sdk-path)" \
  -parse-as-library \
  Sources/*.swift \
  -o "$APP/Contents/MacOS/PuzzleHunter"

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key><string>local.puzzle-hunter.gui</string>
  <key>CFBundleName</key><string>Puzzle Hunter</string>
  <key>CFBundleDisplayName</key><string>Puzzle Hunter</string>
  <key>CFBundleExecutable</key><string>PuzzleHunter</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>15.0</string>
  <key>LSUIElement</key><true/>
  <key>NSHighResolutionCapable</key><true/>
  <!-- Where to find target/release/hunter when (re)installing the background binary. -->
  <key>HunterRepo</key><string>$REPO</string>
</dict>
</plist>
EOF

codesign --force --sign - "$APP" >/dev/null
echo "built $(pwd)/$APP"
