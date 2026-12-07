#!/bin/bash
# PGSR (https://github.com/zju3dv/PGSR, commit de24f1a + local_changes.diff) end to end:  bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>
#
#   <DS>   undistorted COLMAP dataset, read-only: images/<group>/<name>.png, sparse/0/{cameras,images,points3D}.bin (PINHOLE),
#          sparse/0/test.txt (validation names incl. group folder), optional masks/<group>/<name>.png (255 = use, 0 = ignore)
#   <OUT>  everything is written here:
#          data/                 PGSR layout of <DS> (flat symlinks, renamed images.bin, split.json); nothing is written into <DS>
#          model/                PGSR model directory (point_cloud/, chkpnt*.pth, chkpnt_best.pth, train_metrics.json, mesh/, ...)
#          export/model.ply      Gaussian PLY, standard 3DGS (Inria) property layout, dataset coordinates, from the best validation PSNR
#          export/native/        chkpnt_best.pth (+ cfg_args, cameras.json, best_iteration.txt, name_map.tsv) and the TSDF mesh if built
#          train_metrics.json    [{"step","psnr","ssim","lpips","elapsed_s","num_gaussians"}, ...] one entry per evaluation
#          train.log
#
# The Python environment must already be active; REPO_DIR = patched PGSR checkout (default: PGSR/ next to this script).
# Env overrides: MAX_STEPS (30000), EVAL_EVERY (2500), SAVE_EVERY (5000), EARLY_STOP_DELTA (0.05 dB, 0 = off), DATA_DEVICE (cpu),
#                MESH (1), MESH_MAX_VIEWS (600), MESH_VOXEL (0.02 m), MESH_MAX_DEPTH (10 m), MESH_TIMEOUT (1800 s), LOAD_THREADS (8).
# With MAX_STEPS=30000 the schedule is PGSR's default (densification 500..15000, geometric losses from 7000); for any other
# MAX_STEPS these three milestones are scaled proportionally so that a short test still runs every stage.
# Exit code: 0 = export/model.ply written and training ended normally; 1 = no export/model.ply; 3 = export/model.ply written from
#            the best checkpoint so far, but training itself ended with an error (see train.log).
set -u -o pipefail
[ $# -eq 2 ] || { echo "usage: bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>"; exit 1; }
DS=$(readlink -f "$1"); mkdir -p "$2"; OUT=$(readlink -f "$2")
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$(readlink -f "${REPO_DIR:-$HERE/PGSR}")                                  # patched PGSR checkout, see INSTALL.md
[ -f "$SRC/train.py" ] || { echo "PGSR not found at $SRC: set REPO_DIR"; exit 1; }
python -c "import torch, diff_plane_rasterization, simple_knn, pytorch3d, open3d" || { echo "activate the PGSR environment first (INSTALL.md)"; exit 1; }
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg                                      # TORCH_HOME is left as it is (LPIPS weights, INSTALL.md)
export PGSR_LOAD_THREADS=${LOAD_THREADS:-8}
export PGSR_SRC=$SRC                                                          # read by scripts/mesh_export.py

MAX_STEPS=${MAX_STEPS:-30000}; EVAL_EVERY=${EVAL_EVERY:-2500}; SAVE_EVERY=${SAVE_EVERY:-5000}
EARLY_STOP_DELTA=${EARLY_STOP_DELTA:-0.05}
if [ "$MAX_STEPS" -eq 30000 ]; then DENS_FROM=500; DENS_UNTIL=15000; GEO_FROM=7000
else DENS_FROM=$((MAX_STEPS / 60)); DENS_UNTIL=$((MAX_STEPS / 2)); GEO_FROM=$((MAX_STEPS * 7 / 30)); fi
EVAL_ITERS=$(seq -s ' ' $EVAL_EVERY $EVAL_EVERY $MAX_STEPS); case " $EVAL_ITERS " in *" $MAX_STEPS "*) ;; *) EVAL_ITERS="$EVAL_ITERS $MAX_STEPS";; esac
CKPT_ITERS=$(seq -s ' ' $SAVE_EVERY $SAVE_EVERY $MAX_STEPS); case " $CKPT_ITERS " in *" $MAX_STEPS "*) ;; *) CKPT_ITERS="$CKPT_ITERS $MAX_STEPS";; esac

exec > >(tee -a "$OUT/train.log") 2>&1
T0=$(date +%s)
echo "=== PGSR train.sh  $(date)  host $(hostname)  DS=$DS  OUT=$OUT"
echo "=== MAX_STEPS=$MAX_STEPS EVAL_EVERY=$EVAL_EVERY SAVE_EVERY=$SAVE_EVERY densify $DENS_FROM..$DENS_UNTIL geometric losses from $GEO_FROM early-stop delta $EARLY_STOP_DELTA"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
(cd $SRC && echo "=== source $(git rev-parse HEAD) + $(git diff --stat | tail -1)")

# 1. dataset layout for PGSR (symlinks only)
python $HERE/scripts/prep_dataset.py --src "$DS" --out "$OUT/data" || { echo "=== dataset preparation failed"; exit 1; }

# 2. training: PGSR defaults + the README's recommendation for weakly textured scenes (--max_abs_split_points 0,
#    --opacity_cull_threshold 0.05); images on the CPU as uint8, -r 1 = the resolution of <DS>
cd $SRC
python train.py -s "$OUT/data" -m "$OUT/model" -r 1 --eval --data_device ${DATA_DEVICE:-cpu} \
    --iterations $MAX_STEPS --position_lr_max_steps $MAX_STEPS \
    --densify_from_iter $DENS_FROM --densify_until_iter $DENS_UNTIL \
    --single_view_weight_from_iter $GEO_FROM --multi_view_weight_from_iter $GEO_FROM \
    --max_abs_split_points 0 --opacity_cull_threshold 0.05 \
    --test_iterations $EVAL_ITERS --save_iterations $MAX_STEPS --checkpoint_iterations $CKPT_ITERS \
    --early_stop_delta $EARLY_STOP_DELTA
TRAIN_RC=$?
echo "=== training exit code $TRAIN_RC after $(( $(date +%s) - T0 )) s"

# 3. export from the best validation checkpoint (falls back to the newest saved PLY)
mkdir -p "$OUT/export/native"
BEST=$(cat "$OUT/model/best_iteration.txt" 2>/dev/null || true)
if [ -z "$BEST" ] || [ ! -s "$OUT/model/point_cloud/iteration_$BEST/point_cloud.ply" ]; then
    BEST=$(ls "$OUT/model/point_cloud" 2>/dev/null | sed -n 's/^iteration_//p' | sort -n | tail -1)
    echo "=== no best-checkpoint record, exporting the newest PLY (iteration ${BEST:-none})"
fi
if [ -n "$BEST" ] && [ -s "$OUT/model/point_cloud/iteration_$BEST/point_cloud.ply" ]; then
    cp -f "$OUT/model/point_cloud/iteration_$BEST/point_cloud.ply" "$OUT/export/model.ply.tmp" && mv -f "$OUT/export/model.ply.tmp" "$OUT/export/model.ply"
    echo "$BEST" > "$OUT/export/native/best_iteration.txt"
    for f in chkpnt_best.pth cfg_args cameras.json multi_view.json; do [ -e "$OUT/model/$f" ] && cp -f "$OUT/model/$f" "$OUT/export/native/"; done
    cp -f "$OUT/data/name_map.tsv" "$OUT/export/native/" 2>/dev/null
    echo "=== exported iteration $BEST -> $OUT/export/model.ply ($(du -h "$OUT/export/model.ply" | cut -f1))"
fi
[ -s "$OUT/model/train_metrics.json" ] && cp -f "$OUT/model/train_metrics.json" "$OUT/train_metrics.json"

# 4. mesh (TSDF fusion of rendered depth); optional, never changes the exit code
if [ "${MESH:-1}" = 1 ] && [ -s "$OUT/export/model.ply" ]; then
    T1=$(date +%s)
    timeout ${MESH_TIMEOUT:-1800} python $HERE/scripts/mesh_export.py -m "$OUT/model" --iteration $BEST \
        --max_views ${MESH_MAX_VIEWS:-600} --voxel_size ${MESH_VOXEL:-0.02} --max_depth ${MESH_MAX_DEPTH:-10.0} \
      && cp -f "$OUT/model/mesh/tsdf_fusion.ply" "$OUT/model/mesh/tsdf_fusion_post.ply" "$OUT/export/native/" \
      || echo "=== mesh export failed or timed out (the Gaussian export is not affected)"
    echo "=== mesh stage $(( $(date +%s) - T1 )) s"
fi

echo "=== done after $(( $(date +%s) - T0 )) s  $(date)"
[ -s "$OUT/export/model.ply" ] || { echo "=== FAILED: no export/model.ply"; exit 1; }
[ $TRAIN_RC -eq 0 ] || { echo "=== export/model.ply written, but training ended with exit code $TRAIN_RC"; exit 3; }
exit 0
