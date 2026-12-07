#!/bin/bash
# nerfstudio Splatfacto-big (nerfstudio 1.1.5, gsplat 1.4.0, env /scratch/htc/skhawari/envs/medtech/ns) end to end, with settings
# corrected for this operating-room scene (fog, oversized Gaussians, floaters of the earlier attempt):
#     bash run_full.sh <DS> <OUT>          (inside a SLURM GPU job)
#
#   <DS>   undistorted dataset, read-only: transforms.json (nerfstudio format, poses = sparse/0 frame), images/<group>/<name>.png,
#          masks/<group>/<name>.png (255 = use, 0 = ignore; only for some images), sparse/0/{images,points3D}.bin, sparse_points.ply
#   <OUT>  data/                  derived transforms.json (absolute paths, a mask for every frame, room-cropped seed points),
#                                 frame_check.json (transforms.json == COLMAP sparse/0, sparse_points.ply == points3D.bin)
#          preflight.log          GPU preflight (gsplat forward + backward, CUDA_LAUNCH_BLOCKING=1)
#          ns/                    nerfstudio run (config.yml, dataparser_transforms.json, checkpoints every 5k, tensorboard)
#          ply/model_<step>.ply   standard 3DGS PLYs at 5k, 10k, 15k, 20k, 30k (and at the early-stop step, if any)
#          export/model.ply       best validation PSNR model, standard 3DGS (Inria) layout, DATASET frame
#          export/native/         export_info.json, best_step.txt, config.yml, dataparser_transforms.json, frame checks
#          train_metrics.json     [{"step","psnr","ssim","lpips","elapsed_s","eval_s","num_gaussians"}, ...] every 2,500 steps
#          frame_check_train.json identity dataparser transform + training cameras == transforms.json (checked before step 0)
#          train.log
# Env overrides: MAX_STEPS (30000), EVAL_EVERY (2500), SAVE_EVERY (5000), ES_PATIENCE (2, 0 = off), ES_DELTA (0.05 dB),
#                ES_AFTER (15000 = end of densification), PAUSE_REFINE (1000), SKIP_PREFLIGHT (0).
# Exit code: 0 = export/model.ply written and training ended normally; 1 = preflight/data failure or no export/model.ply;
#            3 = export/model.ply written, but training ended with an error.
set -u -o pipefail
[ $# -eq 2 ] || { echo "usage: bash run_full.sh <DS> <OUT>"; exit 1; }
DS=$(readlink -f "$1"); mkdir -p "$2"; OUT=$(readlink -f "$2")
ENV=/scratch/htc/skhawari/envs/medtech/ns
HERE=/scratch/htc/skhawari/medtech_or/methods/splatfacto_big
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
say(){ echo "- $(date '+%F %T') [improved:splatfacto_big] $1" >> "$ST"; echo "=== $1"; }
export PATH=$ENV/bin:$PATH:/usr/sbin
export CUDA_HOME=$ENV
export TORCH_HOME=/scratch/htc/skhawari/envs/medtech/torch_home                   # AlexNet weights for LPIPS (no download)
export TORCH_EXTENSIONS_DIR=/scratch/htc/skhawari/envs/medtech/tmp_build/torch_ext_ns  # only used if gsplat had to JIT
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"
export MPLCONFIGDIR=/scratch/htc/skhawari/envs/medtech/tmp_build/mpl XDG_CACHE_HOME=/scratch/htc/skhawari/envs/medtech/xdg_cache
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
mkdir -p "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
unset SPLAT_FREESPACE SPLAT_BILAGRID_REF SPLAT_NEAR_PLANE                          # earlier-session patches of the ns env: off

MAX_STEPS=${MAX_STEPS:-30000}; EVAL_EVERY=${EVAL_EVERY:-2500}; SAVE_EVERY=${SAVE_EVERY:-5000}
exec > >(tee -a "$OUT/train.log") 2>&1
T0=$(date +%s)
echo "=== splatfacto_big run_full  $(date)  host $(hostname)  DS=$DS  OUT=$OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

# 1. derived data folder + frame check (CPU, ~15 s)
python $HERE/scripts/prep_data.py "$DS" "$OUT/data" --bounds "$DS/../meta/room_bounds.json" --margin 0.3 \
  || { say "data preparation / frame check FAILED, training not started (see $OUT/train.log)"; exit 1; }

# 2. GPU preflight: gsplat kernels forward + backward on this GPU before anything long runs
if [ "${SKIP_PREFLIGHT:-0}" != 1 ]; then
  CUDA_LAUNCH_BLOCKING=1 python $HERE/scripts/preflight.py > "$OUT/preflight.log" 2>&1; prc=$?
  cat "$OUT/preflight.log"
  if [ $prc -ne 0 ]; then
    say "GPU preflight FAILED on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ($(hostname -s)): $(grep -E 'FAILED|Error' "$OUT/preflight.log" | tail -1 | cut -c1-200); training NOT started"
    echo "=== FAILED: GPU preflight (gsplat CUDA kernels) did not pass, see $OUT/preflight.log"; exit 1
  fi
  say "GPU preflight passed on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ($(hostname -s)): $(grep -E 'PASS rasterization RGB ' "$OUT/preflight.log" | cut -c1-110)"
fi

# 3. training. Poses are metric (max |t| = E metres) and must stay unscaled, so the two nerfstudio settings that are given in
#    scene units of the auto-scaled [-1, 1] box are converted with the factor E auto-scaling would have used:
#    means lr 1.6e-4 -> 1.6e-4 * E, densify size threshold 0.01 -> 0.01 * E (m). cull_scale_thresh is set directly in metres.
E=$(python -c "import json,numpy as n; d=json.load(open('$OUT/data/transforms.json')); print(float(n.abs(n.array([f['transform_matrix'] for f in d['frames']])[:,:3,3]).max()))")
read LR LRF SIZE < <(python -c "e=$E; print('%.4g %.4g %.4g' % (1.6e-4*e, 1.6e-6*e, 0.01*e))")
echo "=== pose extent E=$E m -> means lr $LR..$LRF, densify size threshold $SIZE m"
export SF_OUT=$OUT SF_EVAL_EVERY=$EVAL_EVERY SF_ES_PATIENCE=${ES_PATIENCE:-2} SF_ES_DELTA=${ES_DELTA:-0.05} SF_ES_AFTER=${ES_AFTER:-15000}
export SF_PLY_STEPS=$(seq -s, $SAVE_EVERY $SAVE_EVERY $MAX_STEPS | sed 's/,25000//') SF_MEANS_LR=$LR SF_MEANS_LR_FINAL=$LRF
export SPLAT_PAUSE_REFINE=${PAUSE_REFINE:-1000}
say "training started on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ($(hostname -s), job ${SLURM_JOB_ID:-none}): max $MAX_STEPS steps, eval every $EVAL_EVERY on sparse/0/test.txt"
python $HERE/scripts/train_driver.py splatfacto-big \
    --output-dir "$OUT/ns" --experiment-name splatfacto_big --timestamp run \
    --max-num-iterations $((MAX_STEPS + 1)) --steps-per-save $SAVE_EVERY --save-only-latest-checkpoint False \
    --steps-per-eval-batch 0 --steps-per-eval-image 100000000 --steps-per-eval-all-images 100000000 \
    --vis tensorboard --logging.steps-per-log 100 --logging.local-writer.enable False --viewer.quit-on-train-completion True --machine.seed 42 \
    --pipeline.datamanager.cache-images cpu --pipeline.datamanager.cache-images-type uint8 \
    --pipeline.model.cull-alpha-thresh 0.05 \
    --pipeline.model.cull-scale-thresh 0.3 \
    --pipeline.model.densify-grad-thresh 0.0006 \
    --pipeline.model.densify-size-thresh $SIZE \
    --pipeline.model.reset-alpha-every 40 \
    --pipeline.model.num-downscales 0 \
    --pipeline.model.use-scale-regularization True --pipeline.model.max-gauss-ratio 10.0 \
    --pipeline.model.background-color random \
    --pipeline.model.rasterize-mode classic \
    --pipeline.model.sh-degree 3 \
    --pipeline.model.use-bilateral-grid False \
    --pipeline.model.camera-optimizer.mode off \
    nerfstudio-data --data "$OUT/data/transforms.json" --orientation-method none --center-method none \
    --auto-scale-poses False --scale-factor 1.0 --downscale-factor 1 --load-3D-points True
TRAIN_RC=$?
echo "=== training exit code $TRAIN_RC after $(( $(date +%s) - T0 )) s"

# 4. native files next to the export
R=$OUT/ns/splatfacto_big/splatfacto/run
mkdir -p "$OUT/export/native"
for f in "$R/config.yml" "$R/dataparser_transforms.json" "$OUT/data/frame_check.json" "$OUT/frame_check_train.json" \
         "$OUT/export/export_info.json" "$OUT/export/best_step.txt" "$OUT/train_summary.json"; do
  [ -e "$f" ] && cp -f "$f" "$OUT/export/native/"
done
echo "=== PLYs: $(ls "$OUT/ply" 2>/dev/null | tr '\n' ' ')"
echo "=== done after $(( $(date +%s) - T0 )) s  $(date)"
if [ ! -s "$OUT/export/model.ply" ]; then say "FAILED: no export/model.ply (training exit $TRAIN_RC)"; echo "=== FAILED: no export/model.ply"; exit 1; fi
say "training ended (exit $TRAIN_RC): best val PSNR step $(cat "$OUT/export/best_step.txt" 2>/dev/null) -> export/model.ply; $(python -c "import json; s=json.load(open('$OUT/train_summary.json')); print('best %.3f dB, last step %s, early stop %s, %.0f min' % (s['best_val_psnr'], s['last_step'], s['stopped_early_at'], s['train_seconds']/60))" 2>/dev/null)"
[ $TRAIN_RC -eq 0 ] || { echo "=== export/model.ply written, but training ended with exit code $TRAIN_RC"; exit 3; }
exit 0
