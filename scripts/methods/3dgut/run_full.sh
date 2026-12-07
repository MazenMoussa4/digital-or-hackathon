#!/bin/bash
# 3DGUT + MCMC full training entry point (nv-tlabs/3dgrut). Call from inside a SLURM GPU job:
#     bash run_full.sh <DS> <OUT>
# <DS>  : images/<group>/<name>.png (undistorted), sparse/0/{cameras,images,points3D}.bin, sparse/0/test.txt (validation
#         names incl. group folder), optional masks/<group>/<name>.png (255 = use, 0 = ignored in the loss)
# <OUT> : export/model.ply (Inria 3DGS layout, dataset coordinates, best validation PSNR), export/native/ (checkpoint,
#         config, export_info.json), train_metrics.json, train.log, run/ (tensorboard, intermediate checkpoints)
# Environment overrides: MAX_STEPS (30000), EVAL_EVERY (2500), SAVE_EVERY (5000), MAX_GAUSSIANS (2000000),
#   NUM_WORKERS (10), EARLY_STOP (1), EARLY_STOP_MIN_DELTA (0.05 dB), EARLY_STOP_AFTER (default 25000 = end of MCMC
#   relocation/addition), EXTRA (additional hydra overrides, normally empty).
# Exit code 0 only if <OUT>/export/model.ply exists. Needs no internet and no display.
set -u
if [ $# -lt 2 ]; then echo "usage: bash run_full.sh <DS> <OUT>" >&2; exit 2; fi
DS=$(readlink -f "$1"); OUT=$2
M=/scratch/htc/skhawari/medtech_or/methods/3dgut
mkdir -p "$OUT" || exit 2
OUT=$(readlink -f "$OUT")
source $M/env.sh
export HYDRA_FULL_ERROR=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} COLUMNS=200
cd $GUT3D_SRC || exit 2
rm -f "$OUT/export/model.ply"
{
    echo "== run_full.sh $(date -Is) host $(hostname) DS=$DS OUT=$OUT"
    echo "== MAX_STEPS=${MAX_STEPS:-30000} EVAL_EVERY=${EVAL_EVERY:-2500} SAVE_EVERY=${SAVE_EVERY:-5000} MAX_GAUSSIANS=${MAX_GAUSSIANS:-2000000} EXTRA=${EXTRA:-}"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    for f in images sparse/0/cameras.bin sparse/0/images.bin sparse/0/points3D.bin sparse/0/test.txt; do
        [ -e "$DS/$f" ] || { echo "ERROR: missing $DS/$f"; exit 3; }
    done
    [ -d "$DS/masks" ] || echo "note: no masks folder in $DS, training without masks"
    python -u $M/train_gut3d.py "$DS" "$OUT" ${EXTRA:-}
    echo "== trainer exit code $? at $(date -Is)"
} 2>&1 | tee "$OUT/train.log"
if [ -s "$OUT/export/model.ply" ]; then
    echo "== OK: $OUT/export/model.ply ($(du -h "$OUT/export/model.ply" | cut -f1))" | tee -a "$OUT/train.log"
    exit 0
fi
echo "== FAILED: $OUT/export/model.ply was not written" | tee -a "$OUT/train.log"
exit 1
