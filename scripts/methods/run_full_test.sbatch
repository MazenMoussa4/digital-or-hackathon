#!/bin/bash
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 15
#SBATCH -J gs_fulltest
#SBATCH -o /scratch/htc/skhawari/medtech_or/methods/run_full_test_%j.log
# Short proof of both run_full.sh entry points (1000 steps each) + the early-stop branch (forced with a huge min delta).
M=/scratch/htc/skhawari/medtech_or/methods
DS=${DS:-/scratch/htc/skhawari/medtech_or/work/smoke_root2/train_2mp}
hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
run() {  # method, tag, timeout, env assignments...
  local m=$1 tag=$2 tmo=$3; shift 3
  local out=$M/$m/full_test/$tag; rm -rf $out; mkdir -p $out
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $out/gpumem.txt & local smi=$!
  local t0=$(date +%s)
  echo "######## $m $tag ($*) $(date +%T)"
  env "$@" timeout $tmo bash $M/$m/run_full.sh $DS $out > $out/stdout.log 2>&1
  echo "######## $m $tag exit=$? wall=$(( $(date +%s)-t0 ))s peak_gpu_mem_MiB=$(sort -n $out/gpumem.txt | tail -1)"
  kill $smi
  grep -E "^\[val\]|EARLY STOP|^== |Evaluating test|PSNR:|WARNING|Error|Traceback|mesh:|split:|Loading|it/s\]" $out/train.log | cut -c1-230 | tail -45
  ls -la $out $out/export $out/export/native 2>/dev/null | grep -v "^total\|^insgesamt"
  cat $out/train_metrics.json 2>/dev/null | tr -d '\n '; echo
}
A="MAX_STEPS=1000 EVAL_EVERY=500 SAVE_EVERY=500"
ES="MAX_STEPS=1000 EVAL_EVERY=250 SAVE_EVERY=500 EARLY_STOP_AFTER=250 EARLY_STOP_MIN_DELTA=99"
run gsplat_mcmc A 150 $A
run 2dgs A 480 $A MESH_TIMEOUT=240 GS2D_LOAD_THREADS=8
run 2dgs ES 200 $ES SKIP_MESH=1 GS2D_LOAD_THREADS=1
