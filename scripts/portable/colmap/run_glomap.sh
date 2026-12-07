#!/bin/bash
# Global SfM with GLOMAP on the matched database. usage: bash colmap/run_glomap.sh [output_dir]     (run from the package folder)
# Uses a private local copy of the database: SQLite on a network filesystem can block on file locks.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); OUT=${1:-$R/colmap/sparse_glomap}; L=${LOCAL_TMP:-/dev/shm}/or_glomap_$$
mkdir -p "$L" "$OUT"; trap 'rm -rf "$L"' EXIT
cp "$R/colmap/database.db" "$L/database.db"
GPU=${USE_GPU_BA:-0}      # 1 only with a Ceres build that has CUDA + cuDSS
glomap mapper --database_path "$L/database.db" --image_path "$R/images" --output_path "$OUT" --log_to_stderr 1 \
  --GlobalPositioning.use_gpu $GPU --BundleAdjustment.use_gpu $GPU 2>&1 | grep --line-buffered -v "Loading Images" | tee "$OUT/log_glomap.txt"
colmap model_analyzer --path "$OUT/0" 2>&1 | grep -E "Cameras|Images|Registered|Points|Observations|Mean" || true
