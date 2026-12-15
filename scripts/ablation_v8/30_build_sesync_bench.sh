#!/usr/bin/env bash
# Builds sesync_bench inside your SE-Sync checkout (C++ part), next to SE-Sync's
# own command-line driver.  Idempotent.
#   SESYNC=~/SESync bash 30_build_sesync_bench.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESYNC="${SESYNC:-$HOME/SESync}"
SRC="$SESYNC/C++"
BUILD="${SESYNC_BUILD:-$SRC/build}"
[[ -f "$SRC/CMakeLists.txt" && -d "$SRC/examples" ]] || { echo "no SE-Sync C++ tree at $SRC (set SESYNC=...)"; exit 1; }
for sub in Optimization Preconditioners; do
  [[ -n "$(ls -A "$SRC/$sub" 2>/dev/null)" ]] || { echo "submodule $SRC/$sub is empty: run 'git -C $SESYNC submodule update --init C++/$sub'"; exit 1; }
done
cp "$HERE/files/sesync/sesync_bench.cpp" "$SRC/examples/sesync_bench.cpp"
grep -q "sesync_bench" "$SRC/examples/CMakeLists.txt" || cat "$HERE/files/sesync/install_snippet.cmake" >> "$SRC/examples/CMakeLists.txt"
cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DENABLE_VISUALIZATION=OFF -DBUILD_PYTHON_BINDINGS=OFF
cmake --build "$BUILD" -j"$(nproc)" --target sesync_bench
BIN="$(find "$BUILD" -type f -name sesync_bench -perm -u+x | head -1)"
echo "built: $BIN"
echo "export SESYNC_BENCH=$BIN   # 31_run_ablation.sh picks it up"
