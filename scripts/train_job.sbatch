#!/bin/bash
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=160G
#SBATCH -t 05:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/train_%x_%j.log
# One method: train (max 30k, eval 2.5k, ckpt 5k, best checkpoint) -> export -> clean -> uniform evaluation. Releases the GPU at the end.
# usage: sbatch -J or_train_<method> train_job.sbatch <gsplat_mcmc|3dgut|2dgs|planar>
set -uo pipefail
M=$1
W=/scratch/htc/skhawari/medtech_or; DS=$W/or_dataset_v1; R=$W/runs/$M
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
say(){ echo "- $(date '+%F %T') [train $M, job $SLURM_JOB_ID] $1" >> "$ST"; echo "$1"; }
[ -f $DS/.validated ] || { say "dataset is not validated; training NOT started"; exit 1; }
MD=$M
if [ $M = planar ]; then
  if [ -f $W/methods/planargs/run_full.sh ]; then MD=planargs; elif [ -f $W/methods/pgsr/run_full.sh ]; then MD=pgsr; else say "no run_full.sh for PlanarGS or PGSR"; exit 1; fi
fi
[ -f $W/methods/$MD/run_full.sh ] || { say "missing $W/methods/$MD/run_full.sh"; exit 1; }
mkdir -p $R; echo $MD > $R/method.txt
nvidia-smi --query-gpu=timestamp,name,memory.used,utilization.gpu --format=csv,noheader -l 20 > $R/gpu_usage.csv & NV=$!
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [ $M = gsplat_mcmc ]; then
  E=/scratch/htc/skhawari/envs/medtech/gsplat_mcmc
  CUDA_LAUNCH_BLOCKING=1 PATH=$E/bin:$PATH CUDA_HOME=$E $E/bin/python $W/scripts/gpu_preflight_gsplat.py > $R/preflight.log 2>&1 \
    || { kill $NV; say "GPU preflight FAILED on $GPU: $(grep -E 'FAIL' $R/preflight.log | head -2 | tr '\n' ' ' | cut -c1-250)"; exit 1; }
  say "GPU preflight passed on $GPU: $(grep -E 'fused_ssim forward' $R/preflight.log | cut -c1-120)"
fi
say "training started ($MD) on $GPU, node $(hostname -s)"
t0=$(date +%s)
bash $W/methods/$MD/run_full.sh $DS/train_2mp $R > $R/run_full.out 2>&1; rc=$?
t1=$(date +%s)
echo "{\"method\": \"$MD\", \"gpu\": \"$GPU\", \"train_seconds\": $((t1 - t0)), \"exit_code\": $rc, \"job\": $SLURM_JOB_ID}" > $R/timing.json
if [ ! -f $R/export/model.ply ]; then
  kill $NV; say "FAILED after $(( (t1 - t0) / 60 )) min (exit $rc, no export/model.ply): $(tail -3 $R/run_full.out | tr '\n' ' ' | cut -c1-300)"; exit 1
fi
say "training finished in $(( (t1 - t0) / 60 )) min (exit $rc); cleaning and evaluating"
bash $W/scripts/post_model.sh $M $R > $R/post.out 2>&1; prc=$?
kill $NV
if [ $prc -eq 0 ]; then say "done: $(tail -1 $R/post.out | cut -c1-240)"; else say "post-processing FAILED (exit $prc): $(tail -2 $R/post.out | tr '\n' ' ' | cut -c1-300)"; fi
exit $prc
