#!/bin/bash
# Build the measurement tools into target/tools/ (swiftc only, no Xcode needed).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target/tools
for src in tools/*.swift; do
  name="$(basename "$src" .swift)"
  swiftc -O -swift-version 5 "$src" -framework Metal -framework IOKit -o "target/tools/$name"
  echo "built target/tools/$name"
done
clang -O2 tools/cpu-stress.c -o target/tools/cpu-stress && echo "built target/tools/cpu-stress"
