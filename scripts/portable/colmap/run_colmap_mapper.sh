#!/bin/bash
# Incremental SfM with COLMAP 3.11.1 on the matched database. usage: bash colmap/run_colmap_mapper.sh [output_dir]
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); OUT=${1:-$R/colmap/sparse_raw}; L=${LOCAL_TMP:-/dev/shm}/or_mapper_$$; T=${THREADS:-$(nproc)}
mkdir -p "$L" "$OUT"; trap 'rm -rf "$L"' EXIT
cp "$R/colmap/database.db" "$L/database.db"
GPU=${USE_GPU_BA:-0}      # 1 only with a Ceres build that has CUDA + cuDSS
colmap mapper --database_path "$L/database.db" --image_path "$R/images" --output_path "$OUT" --Mapper.num_threads $T \
  --Mapper.ba_refine_principal_point 0 --Mapper.ba_global_images_ratio 1.2 --Mapper.ba_global_points_ratio 1.2 \
  --Mapper.ba_global_max_refinements 3 --Mapper.min_model_size 20 --Mapper.ba_use_gpu $GPU 2>&1 | tee "$OUT/log_mapper.txt" | grep -E "Registering image|Global bundle|num_reg" || true
for m in "$OUT"/*/; do echo "model $m"; colmap model_analyzer --path "$m" 2>&1 | grep -E "Cameras|Images|Registered|Points|Observations|Mean" || true; done
