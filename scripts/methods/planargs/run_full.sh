#!/bin/bash
# PlanarGS (https://github.com/SJTU-ViSYS-team/PlanarGS, commit a68f220 + local_changes.diff) end to end:  bash run_full.sh <DS> <OUT>
#
#   <DS>   undistorted COLMAP dataset, read-only: images/<group>/<name>.png, sparse/0/{cameras,images,points3D}.bin (PINHOLE),
#          sparse/0/test.txt (validation names incl. group folder), optional masks/<group>/<name>.png (255 = use, 0 = ignore)
#   <OUT>  everything is written here (nothing is written into <DS>):
#          preflight.log         GPU preflight (CUDA_LAUNCH_BLOCKING=1): extensions, rasteriser+losses fwd/bwd, DUSt3R, GroundingDINO, SAM
#          data/                 PlanarGS layout of <DS> (flat symlinks) + geomprior/ (DUSt3R depth/normal/conf) + planarprior/ (LP3 plane masks)
#          model/                PlanarGS model directory (point_cloud/iteration_*/, train_metrics.json, eval_log.jsonl, best_iteration.txt)
#          ply/model_<step>.ply  Brush-compatible 3DGS PLYs at 5k, 10k, 15k, 20k, 30k (or the last iteration after an early stop)
#          export/model.ply      Brush-compatible 3DGS PLY (Inria layout, dataset frame) of the best validation PSNR
#          export/native/        raw PlanarGS PLY of that iteration, cfg_args, cameras.json, best_iteration.txt, name_map.tsv
#          train_metrics.json    [{"step","psnr","ssim","lpips","elapsed_s","num_gaussians"}, ...] one entry per evaluation
#          train.log             everything, incl. "[PROGRESS] iter N / 30000  x it/s" lines every 500 iterations
#
# Env overrides: MAX_STEPS (30000), EVAL_EVERY (2500), EARLY_STOP_DELTA (0.05 dB, 0 = off), DUST3R_NITER (100), GROUP (DUSt3R group size; 40 on
#                GPUs with >= 70 GB, else 25), DUST3R_BS (16), LP3_PROCS (3), LOAD_THREADS (8), SKIP_PREFLIGHT (0).
# Stages leave OUT/stages/<name>.done and are skipped when the script is started again (DUSt3R groups and LP3 images resume).
# Exit code: 0 = export/model.ply written and training ended normally; 1 = no export/model.ply (preflight or a stage failed);
#            3 = export/model.ply written from the best evaluation so far, but training ended with an error.
set -u -o pipefail
[ $# -eq 2 ] || { echo "usage: bash run_full.sh <DS> <OUT>"; exit 1; }
DS=$(readlink -f "$1"); mkdir -p "$2"; OUT=$(readlink -f "$2")
HERE=/scratch/htc/skhawari/medtech_or/methods/planargs
source $HERE/scripts/env.sh               # PGS_ENV, PGS_SRC, CKPT_MV/DET/SEG, offline HF/torch caches
export PYTHONUNBUFFERED=1 PGS_LOAD_THREADS=${LOAD_THREADS:-8} DUST3R_BS=${DUST3R_BS:-16}
MAX_STEPS=${MAX_STEPS:-30000}; EVAL_EVERY=${EVAL_EVERY:-2500}; EARLY_STOP_DELTA=${EARLY_STOP_DELTA:-0.05}
LP3_PROCS=${LP3_PROCS:-3}
PROMPT="wall. floor. door. screen. window. ceiling. table"
D=$OUT/data; M=$OUT/model; ST=$OUT/stages
mkdir -p $ST $OUT/ply $OUT/export/native
exec > >(tee -a "$OUT/train.log") 2>&1
T0=$(date +%s)
say() { echo "=== [$(date '+%F %T')] $*"; }
say "PlanarGS run_full  host $(hostname)  job ${SLURM_JOB_ID:-none}  DS=$DS  OUT=$OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
GPU_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
GROUP=${GROUP:-$([ "${GPU_MB:-0}" -ge 70000 ] && echo 40 || echo 25)}
say "MAX_STEPS=$MAX_STEPS EVAL_EVERY=$EVAL_EVERY EARLY_STOP_DELTA=$EARLY_STOP_DELTA GROUP=$GROUP DUST3R_BS=$DUST3R_BS LP3_PROCS=$LP3_PROCS"
(cd $PGS_SRC && echo "=== source $(git rev-parse HEAD) + $(git diff --stat -- . ':!submodules/*.so' | tail -1)")
cd $PGS_SRC                              # the PlanarGS scripts use paths relative to the checkout

stage() {  # stage <name> <command...>: skipped if done before
  local n=$1; shift
  if [ -e $ST/$n.done ]; then say "$n: already done, skipped"; return 0; fi
  say "$n: start"; local t=$(date +%s)
  "$@"; local rc=$?
  say "$n: exit $rc after $(( $(date +%s) - t )) s"
  [ $rc -eq 0 ] && touch $ST/$n.done
  return $rc
}

# 1. dataset layout (symlinks into DS, rescaled cameras, train_test_lists.json from sparse/0/test.txt, masks)
stage prep python $HERE/scripts/prep_dataset.py --src "$DS" --out "$D" || { say "FAILED: dataset preparation"; exit 1; }

# 2. GPU preflight, before any long stage
if [ "${SKIP_PREFLIGHT:-0}" != 1 ]; then
  say "GPU preflight (CUDA_LAUNCH_BLOCKING=1)"
  PREFLIGHT_TMP=$OUT CUDA_LAUNCH_BLOCKING=1 python $HERE/scripts/gpu_preflight.py "$D" > $OUT/preflight.log 2>&1; rc=$?
  grep -E "^\[preflight\]|PREFLIGHT OK" $OUT/preflight.log
  if [ $rc -ne 0 ]; then
    tail -25 $OUT/preflight.log
    say "FAILED: GPU preflight on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1): $(grep -m1 'FAIL' $OUT/preflight.log | cut -c1-250)"
    exit 1
  fi
fi

# 3. geometric priors: DUSt3R per image group (complete pair graph, shape-batched), then scale/shift alignment to the COLMAP points
stage dust3r python run_geomprior.py -s "$D" --group_size $GROUP --ckpt_mv $CKPT_MV --skip_align || { say "FAILED: DUSt3R"; exit 1; }
stage align  python run_geomprior.py -s "$D" --group_size $GROUP --ckpt_mv $CKPT_MV --skip_model || { say "FAILED: depth alignment"; exit 1; }

# 4. planar priors (LP3: GroundingDINO boxes -> SAM masks -> plane split), LP3_PROCS processes on the one GPU
lp3() {
  local pids=() rc=0
  for k in $(seq 0 $((LP3_PROCS - 1))); do
    LP3_PART=$k/$LP3_PROCS OMP_NUM_THREADS=4 python run_lp3.py -s "$D" -t "$PROMPT" --ckpt_det $CKPT_DET --ckpt_seg $CKPT_SEG \
        > $OUT/lp3_part$k.log 2>&1 &
    pids+=($!); sleep 20
  done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  grep -h "LP3 part\|no planar mask" $OUT/lp3_part*.log | sort | uniq -c | sort -rn | head -5
  local n=$(ls $D/planarprior/mask 2>/dev/null | wc -l) total=$(ls $D/images | wc -l)
  echo "LP3 masks: $n / $total"
  [ $rc -eq 0 ] && [ $n -eq $total ] || { tail -20 $OUT/lp3_part*.log; return 1; }
}
stage lp3 lp3 || { say "FAILED: LP3 planar priors"; exit 1; }

# 5. training (PlanarGS defaults: densification 500..15k, depth-normal + prior-depth losses from 7k, planar loss from 14k,
#    prior-normal loss from 20k), full resolution of DS, images and priors on the host, best checkpoint + early stopping
EVAL_ITERS=$(seq -s ' ' $EVAL_EVERY $EVAL_EVERY $MAX_STEPS); case " $EVAL_ITERS " in *" $MAX_STEPS "*) ;; *) EVAL_ITERS="$EVAL_ITERS $MAX_STEPS";; esac
SAVE_ITERS=""; for s in 5000 10000 15000 20000 30000; do [ $s -le $MAX_STEPS ] && SAVE_ITERS="$SAVE_ITERS $s"; done
case " $SAVE_ITERS " in *" $MAX_STEPS "*) ;; *) SAVE_ITERS="$SAVE_ITERS $MAX_STEPS";; esac
SCHED=""
if [ "$MAX_STEPS" -ne 30000 ]; then   # short test runs: scale every milestone so each stage still runs
  f() { echo $(( $1 * MAX_STEPS / 30000 )); }
  SCHED="--position_lr_max_steps $MAX_STEPS --densify_from_iter $(f 500) --densify_until_iter $(f 15000) --opacity_reset_interval $(f 3000)
         --dnloss_iteration $(f 7000) --priordepth_iteration $(f 7000) --planar_iteration $(f 14000) --priornormal_iteration $(f 20000)"
fi
say "train: start"
python train.py -s "$D" -m "$M" -r 1 --eval --data_device cpu --iterations $MAX_STEPS $SCHED \
    --test_iterations $EVAL_ITERS --save_iterations $SAVE_ITERS --checkpoint_iterations -1 \
    --early_stop_delta $EARLY_STOP_DELTA
TRAIN_RC=$?
say "training exit code $TRAIN_RC after $(( $(date +%s) - T0 )) s"

# 6. exports: per-step PLYs and the best validation iteration
LAST=$(cat $M/last_iteration.txt 2>/dev/null || echo $MAX_STEPS)
for s in 5000 10000 15000 20000 30000 $LAST; do
  [ -s $M/point_cloud/iteration_$s/point_cloud.ply ] && [ ! -s $OUT/ply/model_$s.ply ] && \
    python $HERE/scripts/export_ply.py $M/point_cloud/iteration_$s/point_cloud.ply $OUT/ply/model_$s.ply
done
BEST=$(cat $M/best_iteration.txt 2>/dev/null || true)
if [ -z "$BEST" ] || [ ! -s $M/point_cloud/iteration_$BEST/point_cloud.ply ]; then
  BEST=$(ls $M/point_cloud 2>/dev/null | sed -n 's/^iteration_//p' | sort -n | tail -1)
  say "no best-iteration record, exporting the newest PLY (iteration ${BEST:-none})"
fi
if [ -n "$BEST" ] && [ -s $M/point_cloud/iteration_$BEST/point_cloud.ply ]; then
  python $HERE/scripts/export_ply.py $M/point_cloud/iteration_$BEST/point_cloud.ply $OUT/export/model.ply
  echo $BEST > $OUT/export/native/best_iteration.txt
  cp -f $M/point_cloud/iteration_$BEST/point_cloud.ply $OUT/export/native/point_cloud_$BEST.ply
  for f in cfg_args cameras.json; do [ -e $M/$f ] && cp -f $M/$f $OUT/export/native/; done
  cp -f $D/name_map.tsv $OUT/export/native/ 2>/dev/null
  say "exported best iteration $BEST -> $OUT/export/model.ply ($(du -h $OUT/export/model.ply | cut -f1))"
fi
[ -s $M/train_metrics.json ] && cp -f $M/train_metrics.json $OUT/train_metrics.json
say "done after $(( $(date +%s) - T0 )) s"
[ -s $OUT/export/model.ply ] || { say "FAILED: no export/model.ply"; exit 1; }
[ $TRAIN_RC -eq 0 ] || { say "export/model.ply written, but training ended with exit code $TRAIN_RC"; exit 3; }
exit 0
