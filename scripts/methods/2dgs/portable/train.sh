#!/bin/bash
# 2D Gaussian Splatting (hbb1/2d-gaussian-splatting with local_changes.diff applied): full training.
#
#     bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>
#
# Requirements: the Python environment of INSTALL.md is active (python on PATH), one NVIDIA GPU, and REPO_DIR points to
# the patched 2DGS checkout (default: ./2d-gaussian-splatting relative to the current directory).
# <DS>  : images/<group>/<name>.png (undistorted, PINHOLE, principal point at the image centre), sparse/0/{cameras,images,
#         points3D}.bin, sparse/0/test.txt (validation names incl. group folder), optional masks/<group>/<name>.png
#         (255 = use, 0 = ignored in all losses). The dataset is only read.
# <OUT> : export/model.ply   best-validation-PSNR model in the Inria 3DGS property layout (third scale = SURFEL_THICKNESS),
#                            dataset coordinates
#         export/native/     loadable 2DGS model dir (cfg_args, cameras.json, point_cloud/iteration_<best>/point_cloud.ply =
#                            native two-scale PLY), chkpnt_best.pth, mesh/mesh.ply + mesh_post.ply, export_info.json
#         train_metrics.json, train.log, run/ (all checkpoints, last PLY, eval_log.jsonl)
# Environment overrides: MAX_STEPS (30000), EVAL_EVERY (2500), SAVE_EVERY (5000), EARLY_STOP (1), EARLY_STOP_MIN_DELTA
#   (0.05 dB), EARLY_STOP_AFTER (default = densify_until_iter = MAX_STEPS/2), SKIP_MESH (0), MESH_VIEWS (300),
#   MESH_RES_DIV (2), MESH_VOXEL (0.02 scene units = m), MESH_DEPTH_TRUNC (8), MESH_TIMEOUT (900 s), SURFEL_THICKNESS
#   (1e-4), GS2D_LOAD_THREADS (8), EXTRA (additional train.py arguments, normally empty).
# RAM: all images are kept as float32 CPU tensors (12 bytes per pixel, about 25 MB per 2 MP image).
# Exit code 0 only if <OUT>/export/model.ply exists. The network viewer listens on any free port (--port 0), never a fixed one.
set -u
if [ $# -lt 2 ]; then echo "usage: bash train.sh <DS> <OUT>" >&2; exit 2; fi
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export REPO_DIR=$(readlink -f "${REPO_DIR:-./2d-gaussian-splatting}")
[ -f "$REPO_DIR/train.py" ] || { echo "ERROR: REPO_DIR=$REPO_DIR is not a 2DGS checkout" >&2; exit 2; }
DS=$(readlink -f "$1"); OUT=$2
mkdir -p "$OUT" || exit 2
OUT=$(readlink -f "$OUT")
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} GS2D_LOAD_THREADS=${GS2D_LOAD_THREADS:-8}
MAX_STEPS=${MAX_STEPS:-30000}; EVAL_EVERY=${EVAL_EVERY:-2500}; SAVE_EVERY=${SAVE_EVERY:-5000}
DENSIFY_UNTIL=$((MAX_STEPS / 2))                       # 15000 of 30000 = 2DGS default
EVAL=$(seq -s' ' $EVAL_EVERY $EVAL_EVERY $MAX_STEPS); SAVE=$(seq -s' ' $SAVE_EVERY $SAVE_EVERY $MAX_STEPS)
ES_ARGS=""
[ "${EARLY_STOP:-1}" = 1 ] && ES_ARGS="--early_stop_min_delta ${EARLY_STOP_MIN_DELTA:-0.05} --early_stop_after ${EARLY_STOP_AFTER:-$DENSIFY_UNTIL}"
RUN=$OUT/run; EXP=$OUT/export; NAT=$EXP/native
rm -rf "$EXP" "$RUN/best" "$RUN/train_metrics.json" "$OUT/train_metrics.json"
mkdir -p "$RUN"
cd "$REPO_DIR" || exit 2
{
    echo "== 2dgs train.sh $(date -Is) host $(hostname) DS=$DS OUT=$OUT"
    echo "== MAX_STEPS=$MAX_STEPS EVAL_EVERY=$EVAL_EVERY SAVE_EVERY=$SAVE_EVERY densify_until=$DENSIFY_UNTIL early stop: ${ES_ARGS:-off} EXTRA=${EXTRA:-}"
    echo "== source commit $(git rev-parse HEAD 2>/dev/null) + local_changes.diff, python $(command -v python)"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    for f in images sparse/0/cameras.bin sparse/0/images.bin sparse/0/points3D.bin sparse/0/test.txt; do
        [ -e "$DS/$f" ] || { echo "ERROR: missing $DS/$f"; exit 3; }
    done
    # recommended 2DGS settings for indoor / unbounded scenes = repository defaults (as in scripts/m360_eval.py):
    # lambda_normal 0.05, lambda_dist 0, depth_ratio 0 (mean depth), densification until half of the iterations
    # progress lines are thinned (every 25th is kept) so that train.log stays small
    python -u train.py -s "$DS" -m "$RUN" -i images -r 1 --eval --data_device cpu --port 0 \
        --iterations $MAX_STEPS --position_lr_max_steps $MAX_STEPS --densify_until_iter $DENSIFY_UNTIL \
        --test_iterations $EVAL --save_iterations $MAX_STEPS --checkpoint_iterations $SAVE $ES_ARGS ${EXTRA:-} 2>&1 | stdbuf -oL tr '\r' '\n' | awk -v k=25 '/^Reading camera [0-9]+\// { next } /it\/s|s\/it/ { if (++n % k) next } { print; fflush() }'
    echo "== trainer exit code ${PIPESTATUS[0]} at $(date -Is)"
    [ -f "$RUN/train_metrics.json" ] && cp "$RUN/train_metrics.json" "$OUT/train_metrics.json"
    # export from the best validation checkpoint; fall back to the last saved PLY if no evaluation finished
    BEST_PLY=$RUN/best/point_cloud.ply; BEST_IT=$(cat "$RUN/best/iteration.txt" 2>/dev/null)
    if [ ! -s "$BEST_PLY" ]; then
        BEST_PLY=$(ls -t "$RUN"/point_cloud/iteration_*/point_cloud.ply 2>/dev/null | head -1)
        BEST_IT=$(basename "$(dirname "${BEST_PLY:-x/iteration_0/x}")" | sed 's/iteration_//')
        echo "WARNING: no best checkpoint, exporting the last saved PLY: ${BEST_PLY:-none}"
    fi
    if [ -n "$BEST_PLY" ] && [ -s "$BEST_PLY" ]; then
        mkdir -p "$NAT/point_cloud/iteration_$BEST_IT"
        cp "$BEST_PLY" "$NAT/point_cloud/iteration_$BEST_IT/point_cloud.ply"
        cp "$RUN/cfg_args" "$RUN/cameras.json" "$NAT/" 2>/dev/null
        [ -f "$RUN/best/chkpnt.pth" ] && cp "$RUN/best/chkpnt.pth" "$NAT/chkpnt_best.pth"
        python "$HERE/ply_2dgs_to_3dgs.py" "$BEST_PLY" "$EXP/model.ply.tmp" ${SURFEL_THICKNESS:-1e-4} && mv "$EXP/model.ply.tmp" "$EXP/model.ply"
        printf '{"method": "2dgs", "source_commit": "%s", "best_iteration": %s, "coordinates": "dataset (no normalisation)", "model_ply": "Inria 3DGS layout, scale_2 = log(%s) appended to the 2DGS surfels", "native_ply": "native/point_cloud/iteration_%s/point_cloud.ply"}\n' \
            "$(git rev-parse HEAD 2>/dev/null)" "$BEST_IT" "${SURFEL_THICKNESS:-1e-4}" "$BEST_IT" > "$NAT/export_info.json"
        if [ "${SKIP_MESH:-0}" != 1 ]; then
            echo "== mesh (TSDF, subset of training views) $(date -Is)"
            timeout ${MESH_TIMEOUT:-900} python -u "$HERE/mesh_subset.py" "$DS" "$BEST_PLY" "$NAT/mesh" --views ${MESH_VIEWS:-300} \
                --res_div ${MESH_RES_DIV:-2} --voxel ${MESH_VOXEL:-0.02} --depth_trunc ${MESH_DEPTH_TRUNC:-8} 2>&1 | tr '\r' '\n' | grep -v "it/s\|s/it\|Reading camera"
            echo "== mesh exit code ${PIPESTATUS[0]} (a failed mesh does not fail the run) at $(date -Is)"
        fi
    fi
} 2>&1 | tee "$OUT/train.log"
if [ -s "$EXP/model.ply" ]; then
    echo "== OK: $EXP/model.ply ($(du -h "$EXP/model.ply" | cut -f1))" | tee -a "$OUT/train.log"
    exit 0
fi
echo "== FAILED: $EXP/model.ply was not written" | tee -a "$OUT/train.log"
exit 1
