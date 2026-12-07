#!/bin/bash
# Original 3D Gaussian Splatting (graphdeco-inria, commit 54c035f + local_changes.diff) with depth regularisation from the
# trained 2DGS model, end to end:   bash run_full.sh <DS> <OUT>      (inside a SLURM GPU job, one GPU)
#
#   <DS>   undistorted COLMAP dataset, read-only: images/<group>/<name>.png, sparse/0/{cameras,images,points3D}.bin (PINHOLE),
#          sparse/0/test.txt (validation names incl. group folder), optional masks/<group>/<name>.png (255 = use)
#   <OUT>  everything is written here:
#          preflight.log          GPU preflight (diff-gaussian-rasterization, fused-ssim, simple-knn; forward + backward)
#          data/                  3DGS layout of <DS>: symlinks to images/, masks/, sparse/0/*.bin + test.txt, plus
#                                 depths/<group>/<name>.png (uint16 inverse depth), sparse/0/depth_params.json, depth_stats.json
#          model/                 3DGS model directory (point_cloud/iteration_*/, point_cloud/best/, exposure.json, cfg_args, ...)
#          ply/model_<step>.ply   PLYs at 5k, 10k, 15k, 20k, 30k (and at the early-stop iteration)
#          export/model.ply       standard 3DGS (Inria) PLY of the best held-out PSNR evaluation, dataset coordinates
#          export/native/         best_iteration.txt, exposure.json, cfg_args, cameras.json, depth_stats.json
#          train_metrics.json     [{"step","psnr","ssim","elapsed_s","num_gaussians"}, ...] every EVAL_EVERY iterations
#          train.log
# Env overrides: MAX_STEPS (30000), EVAL_EVERY (2500), SAVE_ITERS ("5000 10000 15000 20000 30000"), EARLY_STOP_DELTA (0.05 dB,
#   0 = off), EARLY_STOP_PATIENCE (2 evaluations), EARLY_STOP_AFTER (densify_until_iter), DATA_DEVICE (auto: cuda if the GPU has
#   >= 70 GB, else cpu), PRIOR_PLY (runs/2dgs/export/model_clean.ply), PRIOR_ALPHA (0.95), TRAIN_TEST_EXP (0), EXTRA (more train.py args)
# Exit code: 0 = export/model.ply written and training ended normally; 1 = no export/model.ply; 3 = export/model.ply written from
#            the best evaluation so far, but training ended with an error (see train.log).
set -u -o pipefail
[ $# -eq 2 ] || { echo "usage: bash run_full.sh <DS> <OUT>"; exit 1; }
DS=$(readlink -f "$1"); mkdir -p "$2"; OUT=$(readlink -f "$2")
HERE=/scratch/htc/skhawari/medtech_or/methods/gs3d_depth
ENV=/scratch/htc/skhawari/envs/medtech/gs3d
GENV=/scratch/htc/skhawari/envs/medtech/gsplat_mcmc
PRIOR_PLY=${PRIOR_PLY:-/scratch/htc/skhawari/medtech_or/runs/2dgs/export/model_clean.ply}
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export TORCH_HOME=/scratch/htc/skhawari/envs/medtech/torch_home MPLCONFIGDIR=/scratch/htc/skhawari/envs/medtech/tmp_build/mpl
export GS3D_LOAD_THREADS=${LOAD_THREADS:-12}
MAX_STEPS=${MAX_STEPS:-30000}; EVAL_EVERY=${EVAL_EVERY:-2500}; SAVE_ITERS=${SAVE_ITERS:-"5000 10000 15000 20000 30000"}
EARLY_STOP_DELTA=${EARLY_STOP_DELTA:-0.05}; EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-2}; EARLY_STOP_AFTER=${EARLY_STOP_AFTER:--1}
EVAL_ITERS=$(seq -s ' ' $EVAL_EVERY $EVAL_EVERY $MAX_STEPS); case " $EVAL_ITERS " in *" $MAX_STEPS "*) ;; *) EVAL_ITERS="$EVAL_ITERS $MAX_STEPS";; esac
JOB=${SLURM_JOB_ID:-nojob}
say(){ echo "- $(date '+%F %T') [improved:gs3d_depth] $1" >> "$ST"; echo "=== $1"; }

exec > >(tee -a "$OUT/train.log") 2>&1
T0=$(date +%s)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GMEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "=== 3DGS + 2DGS depth prior run_full  $(date)  host $(hostname)  job $JOB  GPU $GPU ($GMEM MiB)  DS=$DS  OUT=$OUT"
echo "=== MAX_STEPS=$MAX_STEPS EVAL_EVERY=$EVAL_EVERY SAVE_ITERS='$SAVE_ITERS' early stop delta $EARLY_STOP_DELTA patience $EARLY_STOP_PATIENCE"

# 0. GPU preflight (3DGS stack, then the gsplat stack used for the depth prior), with CUDA_LAUNCH_BLOCKING=1
CUDA_LAUNCH_BLOCKING=1 PATH=$ENV/bin:$PATH CUDA_HOME=$ENV $ENV/bin/python $HERE/preflight.py > "$OUT/preflight.log" 2>&1; rc=$?
cat "$OUT/preflight.log"
if [ $rc -ne 0 ]; then
    say "GPU preflight FAILED on $GPU ($(hostname -s), job $JOB): $(grep -E 'FAIL' "$OUT/preflight.log" | head -2 | tr '\n' ' ' | cut -c1-250); training NOT started"
    exit 1
fi
CUDA_LAUNCH_BLOCKING=1 PATH=$GENV/bin:$PATH CUDA_HOME=$GENV $GENV/bin/python /scratch/htc/skhawari/medtech_or/scripts/gpu_preflight_gsplat.py > "$OUT/preflight_gsplat.log" 2>&1; rc=$?
cat "$OUT/preflight_gsplat.log"
if [ $rc -ne 0 ]; then
    say "gsplat preflight (depth-prior renderer) FAILED on $GPU ($(hostname -s), job $JOB): $(grep -E 'FAIL' "$OUT/preflight_gsplat.log" | head -2 | tr '\n' ' ' | cut -c1-200)"
    exit 1
fi
say "GPU preflight passed on $GPU ($(hostname -s), job $JOB): $(grep -E '^diff-gaussian' "$OUT/preflight.log" | cut -c1-110)"

# 1. 3DGS dataset layout (symlinks; nothing is written into <DS>)
D=$OUT/data; mkdir -p "$D/sparse/0"
ln -sfn "$DS/images" "$D/images"
[ -d "$DS/masks" ] && ln -sfn "$DS/masks" "$D/masks"
for f in cameras.bin images.bin points3D.bin test.txt; do ln -sfn "$DS/sparse/0/$f" "$D/sparse/0/$f"; done
[ -s "$DS/sparse/0/test.txt" ] || { echo "=== FAILED: $DS/sparse/0/test.txt missing (validation split)"; exit 1; }

# 2. depth prior from the 2DGS model, rendered for every image on this GPU
if [ -s "$D/depth_stats.json" ] && [ -s "$D/sparse/0/depth_params.json" ]; then
    echo "=== depth prior already present ($D/depth_stats.json), reusing it"
else
    T1=$(date +%s)
    PATH=$GENV/bin:$PATH:/usr/sbin CUDA_HOME=$GENV $GENV/bin/python $HERE/render_depth_prior.py "$PRIOR_PLY" "$DS" "$D" \
        --alpha ${PRIOR_ALPHA:-0.95} || { say "depth prior rendering FAILED (job $JOB), see $OUT/train.log"; exit 1; }
    say "depth prior from 2DGS rendered in $(( $(date +%s) - T1 )) s: $($ENV/bin/python -c "import json,sys; s=json.load(open(sys.argv[1]))['summary']; print('%d images, coverage mean %.2f (p10 %.2f), %d disabled, SfM check median z_sfm/z_prior %.3f, within 5%%: %.2f' % (s['images'], s['coverage_mean'], s['coverage_p10'], s['disabled_images'], s['sfm_ratio_median_of_images'], s['sfm_within_5pct_mean']))" "$D/depth_stats.json" 2>/dev/null)"
fi

# 3. training: 3DGS defaults (densification 500..15000, depth L1 weight 1.0 -> 0.01) at full resolution (-r 1), depth
#    regularisation (-d depths), optional exposure compensation for the training views (TRAIN_TEST_EXP=1; held-out views stay
#    strictly held out either way, see local_changes.diff), no antialiasing (keeps the standard PLY semantics for Brush)
if [ -z "${DATA_DEVICE:-}" ]; then if [ "${GMEM:-0}" -ge 70000 ]; then DATA_DEVICE=cuda; else DATA_DEVICE=cpu; fi; fi
# Exposure compensation (--train_test_exp) is OFF by default: in a test run (job 6922944, 5k steps) the per-image affine exposures
# drifted as a whole (mean gain 1.05 + off-diagonal 0.05 + bias 0.06, Samsung groups +9 % gain +0.08..0.11 bias), so the base
# colours in the PLY came out ~20 % too dark and the held-out PSNR without exposure was 3-4 dB below the other methods.
# The dataset is already colour-harmonised (meta/colour_harmonisation.json). TRAIN_TEST_EXP=1 turns it back on.
TTE=""; [ "${TRAIN_TEST_EXP:-0}" = 1 ] && TTE="--train_test_exp"
echo "=== data_device $DATA_DEVICE, exposure compensation: ${TTE:-off}"
mkdir -p "$OUT/ply"
say "training started (max $MAX_STEPS, eval every $EVAL_EVERY on $(wc -l < "$DS/sparse/0/test.txt") held-out views) on $GPU, node $(hostname -s), job $JOB"
cd $HERE/src
PATH=$ENV/bin:$PATH CUDA_HOME=$ENV $ENV/bin/python train.py -s "$D" -m "$OUT/model" -d depths -r 1 --eval $TTE \
    --data_device $DATA_DEVICE --disable_viewer \
    --iterations $MAX_STEPS --test_iterations $EVAL_ITERS --save_iterations $SAVE_ITERS --ply_dir "$OUT/ply" \
    --early_stop_delta $EARLY_STOP_DELTA --early_stop_patience $EARLY_STOP_PATIENCE --early_stop_after $EARLY_STOP_AFTER ${EXTRA:-}
TRAIN_RC=$?
echo "=== training exit code $TRAIN_RC after $(( $(date +%s) - T0 )) s"
[ -s "$OUT/model/train_metrics.json" ] && cp -f "$OUT/model/train_metrics.json" "$OUT/train_metrics.json"

# 4. export the best held-out evaluation (falls back to the newest saved PLY)
mkdir -p "$OUT/export/native"
BEST=$(cat "$OUT/model/best_iteration.txt" 2>/dev/null || true)
SRC_PLY="$OUT/model/point_cloud/best/point_cloud.ply"
if [ -z "$BEST" ] || [ ! -s "$SRC_PLY" ]; then
    BEST=$(ls "$OUT/model/point_cloud" 2>/dev/null | sed -n 's/^iteration_//p' | sort -n | tail -1)
    SRC_PLY="$OUT/model/point_cloud/iteration_$BEST/point_cloud.ply"
    echo "=== no best-evaluation record, exporting the newest PLY (iteration ${BEST:-none})"
fi
if [ -n "$BEST" ] && [ -s "$SRC_PLY" ]; then
    cp -f "$SRC_PLY" "$OUT/export/model.ply"
    echo "$BEST" > "$OUT/export/native/best_iteration.txt"
    for f in exposure.json cfg_args cameras.json train_metrics.json early_stop.txt; do [ -e "$OUT/model/$f" ] && cp -f "$OUT/model/$f" "$OUT/export/native/"; done
    cp -f "$D/depth_stats.json" "$OUT/export/native/" 2>/dev/null
    echo "=== exported iteration $BEST -> $OUT/export/model.ply ($(du -h "$OUT/export/model.ply" | cut -f1)); header: $(head -c 2000 "$OUT/export/model.ply" | grep -a -c '^property') properties"
    PS=$($ENV/bin/python -c "import json; m=json.load(open('$OUT/train_metrics.json')); b=max(m, key=lambda r: r['psnr']); print('best held-out PSNR %.2f / SSIM %.3f at %d of %d evaluated steps, %d Gaussians' % (b['psnr'], b['ssim'], b['step'], m[-1]['step'], b['num_gaussians']))" 2>/dev/null)
    say "training ended (exit $TRAIN_RC) after $(( ($(date +%s) - T0) / 60 )) min; exported iteration $BEST to runs/gs3d_depth/export/model.ply; $PS"
fi

echo "=== done after $(( $(date +%s) - T0 )) s  $(date)"
[ -s "$OUT/export/model.ply" ] || { echo "=== FAILED: no export/model.ply"; exit 1; }
[ $TRAIN_RC -eq 0 ] || { echo "=== export/model.ply written, but training ended with exit code $TRAIN_RC"; exit 3; }
exit 0
