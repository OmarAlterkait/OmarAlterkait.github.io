#!/bin/bash
# Build assets/optical/photon.wasm from tools/optical/photon.py:
#   1. trace + compile the per-photon function with tallymap (host backend) -> $TALLYMAP_CACHE/host/k_<hash>.cc
#   2. compile that C++ kernel to a zero-import wasm32 reactor with zig (pip package `ziglang`)
#   3. verify the wasm against native tallymap (tools/optical/verify.py)
# Env: BUILD (default /lscratch/$USER/optical_build) holds the venv (jax, tallymap, ziglang, wasmtime) and caches.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd); OUT="$ROOT/assets/optical"
BUILD=${BUILD:-/lscratch/$USER/optical_build}
. "$BUILD/venv/bin/activate"
export TALLYMAP_CACHE="$BUILD/tmcache" JAX_PLATFORMS=cpu PYTHONWARNINGS=ignore
rm -rf "$TALLYMAP_CACHE/host"
python "$HERE/photon.py" gen "$BUILD/gen"
K=$(ls -t "$TALLYMAP_CACHE"/host/k_*.cc | head -1)
cp "$K" "$BUILD/gen/kernel.cc"
python -m ziglang c++ -target wasm32-wasi -O3 -s -msimd128 -ffp-contract=off -mexec-model=reactor \
  -Wl,--export=sj_host_run -Wl,--export=malloc -Wl,--export=free -o "$OUT/photon.wasm" "$K"
chmod 644 "$OUT/photon.wasm"
cp "$BUILD/gen/meta.json" "$OUT/photon-meta.json"
python "$HERE/verify.py" "$OUT/photon.wasm" "$BUILD/gen"
ls -l "$OUT/photon.wasm"
