#!/bin/bash
# 3DGUT + MCMC training (nv-tlabs/3dgrut), standalone entry point.
#     bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>
# Prerequisites: the environment from INSTALL.md is activated (python, nvcc, slangc on PATH) and the patched 3dgrut
# checkout is at $REPO_DIR (default: ./3dgrut, then <this folder>/3dgrut).
# Dataset : images/<group>/<name>.png, sparse/0/{cameras,images,points3D}.bin, sparse/0/test.txt (validation image
#           names incl. group folder), optional masks/<group>/<name>.png (255 = use, 0 = ignored in the loss)
# Outputs : <OUT_DIR>/export/model.ply (standard 3DGS PLY, dataset coordinates, best validation PSNR),
#           <OUT_DIR>/export/native/ (checkpoint, config, export_info.json), train_metrics.json, train.log, run/
# Environment overrides: MAX_STEPS (30000), EVAL_EVERY (2500), SAVE_EVERY (5000), MAX_GAUSSIANS (2000000),
#   NUM_WORKERS (10), EARLY_STOP (1), EARLY_STOP_MIN_DELTA (0.05 dB), EARLY_STOP_AFTER (default 25000 = end of the MCMC
#   relocation/addition phase), EXTRA (additional hydra overrides, normally empty).
# Exit code 0 only if <OUT_DIR>/export/model.ply exists.
set -u
if [ $# -lt 2 ]; then echo "usage: bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>" >&2; exit 2; fi
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DS=$(readlink -f "$1"); OUT=$2
mkdir -p "$OUT" || exit 2
OUT=$(readlink -f "$OUT")
if [ -z "${REPO_DIR:-}" ]; then
    if [ -f ./3dgrut/train.py ]; then REPO_DIR=./3dgrut; else REPO_DIR=$HERE/3dgrut; fi
fi
REPO_DIR=$(readlink -f "$REPO_DIR")
[ -f "$REPO_DIR/train.py" ] || { echo "ERROR: no 3dgrut checkout at REPO_DIR=$REPO_DIR" >&2; exit 2; }

# Build settings for the plugins that 3dgrut compiles at first start (see INSTALL.md); values already set are kept.
if [ -z "${CUDA_HOME:-}" ] && command -v nvcc >/dev/null; then export CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")"); fi
if [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" ]; then
    export CC=${CC:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc} CXX=${CXX:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++}
fi
export WANDB_MODE=disabled PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 COLUMNS=200 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

cd "$REPO_DIR" || exit 2
rm -f "$OUT/export/model.ply"
{
    echo "== train.sh $(date -Is) host $(hostname) DS=$DS OUT=$OUT REPO_DIR=$REPO_DIR"
    echo "== MAX_STEPS=${MAX_STEPS:-30000} EVAL_EVERY=${EVAL_EVERY:-2500} SAVE_EVERY=${SAVE_EVERY:-5000} MAX_GAUSSIANS=${MAX_GAUSSIANS:-2000000} EXTRA=${EXTRA:-}"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    for tool in python nvcc slangc; do command -v $tool >/dev/null || { echo "ERROR: $tool not on PATH (activate the environment, see INSTALL.md)"; exit 3; }; done
    for f in images sparse/0/cameras.bin sparse/0/images.bin sparse/0/points3D.bin sparse/0/test.txt; do
        [ -e "$DS/$f" ] || { echo "ERROR: missing $DS/$f"; exit 3; }
    done
    [ -d "$DS/masks" ] || echo "note: no masks folder in $DS, training without masks"
    python -u "$HERE/train_gut3d.py" "$DS" "$OUT" ${EXTRA:-}
    echo "== trainer exit code $? at $(date -Is)"
} 2>&1 | tee "$OUT/train.log"
if [ -s "$OUT/export/model.ply" ]; then
    echo "== OK: $OUT/export/model.ply ($(du -h "$OUT/export/model.ply" | cut -f1))" | tee -a "$OUT/train.log"
    exit 0
fi
echo "== FAILED: $OUT/export/model.ply was not written" | tee -a "$OUT/train.log"
exit 1
