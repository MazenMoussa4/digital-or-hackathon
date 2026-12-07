#!/bin/bash
# gsplat v1.5.3 + MCMC densification (examples/simple_trainer.py mcmc with local_changes.diff applied): full training.
#
#     bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>
#
# Requirements: the Python environment of INSTALL.md is active (python on PATH), one NVIDIA GPU, and REPO_DIR points to
# the patched gsplat checkout (default: ./gsplat relative to the current directory).
# <DS>  : images/<group>/<name>.png (undistorted, PINHOLE), sparse/0/{cameras,images,points3D}.bin, sparse/0/test.txt
#         (validation names incl. group folder), optional masks/<group>/<name>.png (255 = use, 0 = ignored in the loss).
#         The dataset is only read.
# <OUT> : export/model.ply   best-validation-PSNR model, Inria 3DGS property layout, dataset coordinates
#         export/native/     ckpt_best_rank0.pt (gsplat checkpoint: step + splats state dict), cfg.yml, export_info.json
#         train_metrics.json, train.log, run/ (ckpts/, stats/, tb/)
# Environment overrides: MAX_STEPS (30000), EVAL_EVERY (2500), SAVE_EVERY (5000), MAX_GAUSSIANS (2000000), EARLY_STOP (1),
#   EARLY_STOP_MIN_DELTA (0.05 dB), EARLY_STOP_AFTER (default = MCMC refine stop = MAX_STEPS*25000/30000),
#   EXTRA (additional simple_trainer.py arguments, normally empty).
# Exit code 0 only if <OUT>/export/model.ply exists. The viewer is disabled (no port is opened).
set -u
if [ $# -lt 2 ]; then echo "usage: bash train.sh <DS> <OUT>" >&2; exit 2; fi
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(readlink -f "${REPO_DIR:-./gsplat}")
[ -f "$REPO_DIR/examples/simple_trainer.py" ] || { echo "ERROR: REPO_DIR=$REPO_DIR is not a gsplat checkout" >&2; exit 2; }
DS=$(readlink -f "$1"); OUT=$2
mkdir -p "$OUT" || exit 2
OUT=$(readlink -f "$OUT")
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
MAX_STEPS=${MAX_STEPS:-30000}; EVAL_EVERY=${EVAL_EVERY:-2500}; SAVE_EVERY=${SAVE_EVERY:-5000}
REFINE_STOP=$((MAX_STEPS * 25000 / 30000))             # 25000 of 30000 = gsplat MCMC default
EVAL=$(seq -s' ' $EVAL_EVERY $EVAL_EVERY $MAX_STEPS); SAVE=$(seq -s' ' $SAVE_EVERY $SAVE_EVERY $MAX_STEPS)
ES_ARGS=""
[ "${EARLY_STOP:-1}" = 1 ] && ES_ARGS="--early-stop-min-delta ${EARLY_STOP_MIN_DELTA:-0.05} --early-stop-after ${EARLY_STOP_AFTER:-$REFINE_STOP}"
RUN=$OUT/run; EXP=$OUT/export; NAT=$EXP/native
rm -rf "$EXP" "$RUN/ckpts/ckpt_best_rank0.pt" "$RUN/train_metrics.json" "$OUT/train_metrics.json"
mkdir -p "$RUN"
cd "$REPO_DIR/examples" || exit 2
{
    echo "== gsplat_mcmc train.sh $(date -Is) host $(hostname) DS=$DS OUT=$OUT"
    echo "== MAX_STEPS=$MAX_STEPS EVAL_EVERY=$EVAL_EVERY SAVE_EVERY=$SAVE_EVERY cap=${MAX_GAUSSIANS:-2000000} refine_stop=$REFINE_STOP early stop: ${ES_ARGS:-off} EXTRA=${EXTRA:-}"
    echo "== source commit $(git rev-parse HEAD 2>/dev/null) + local_changes.diff, python $(command -v python)"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    for f in images sparse/0/cameras.bin sparse/0/images.bin sparse/0/points3D.bin sparse/0/test.txt; do
        [ -e "$DS/$f" ] || { echo "ERROR: missing $DS/$f"; exit 3; }
    done
    # MCMC preset of gsplat (init_opa 0.5, init_scale 0.1, opacity_reg 0.01, scale_reg 0.01), SH degree 3, classic
    # rasterisation, full image resolution, world space NOT normalised, LPIPS = VGG as in the Inria code
    # progress lines are thinned (every 250th is kept) so that train.log stays small
    python -u simple_trainer.py mcmc --data-dir "$DS" --data-factor 1 --result-dir "$RUN" \
        --disable-viewer --disable-video --no-normalize-world-space --no-eval-save-images \
        --test-list "$DS/sparse/0/test.txt" --lpips-net vgg \
        --max-steps $MAX_STEPS --eval-steps $EVAL --save-steps $SAVE \
        --strategy.cap-max ${MAX_GAUSSIANS:-2000000} --strategy.refine-stop-iter $REFINE_STOP $ES_ARGS ${EXTRA:-} 2>&1 | stdbuf -oL tr '\r' '\n' | awk -v k=250 '/it\/s|s\/it/ { if (++n % k) next } { print; fflush() }'
    echo "== trainer exit code ${PIPESTATUS[0]} at $(date -Is)"
    [ -f "$RUN/train_metrics.json" ] && cp "$RUN/train_metrics.json" "$OUT/train_metrics.json"
    # export from the best validation checkpoint; fall back to the newest checkpoint if no evaluation finished
    CK=$RUN/ckpts/ckpt_best_rank0.pt
    if [ ! -s "$CK" ]; then
        CK=$(ls -t "$RUN"/ckpts/ckpt_*_rank0.pt 2>/dev/null | head -1)
        echo "WARNING: no best checkpoint, exporting the newest checkpoint: ${CK:-none}"
    fi
    if [ -n "$CK" ] && [ -s "$CK" ]; then
        mkdir -p "$NAT"
        cp "$CK" "$NAT/ckpt_best_rank0.pt"; cp "$RUN/cfg.yml" "$NAT/" 2>/dev/null
        python "$HERE/ckpt_to_ply.py" "$CK" "$EXP/model.ply.tmp" "$NAT/export_info.json" && mv "$EXP/model.ply.tmp" "$EXP/model.ply"
    fi
} 2>&1 | tee "$OUT/train.log"
if [ -s "$EXP/model.ply" ]; then
    echo "== OK: $EXP/model.ply ($(du -h "$EXP/model.ply" | cut -f1))" | tee -a "$OUT/train.log"
    exit 0
fi
echo "== FAILED: $EXP/model.ply was not written" | tee -a "$OUT/train.log"
exit 1
