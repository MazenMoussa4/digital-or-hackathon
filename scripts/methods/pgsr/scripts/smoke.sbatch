#!/bin/bash
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 15
#SBATCH -J pgsr_smoke
#SBATCH -o /scratch/htc/skhawari/medtech_or/methods/pgsr/logs/smoke_%j.log
# PGSR smoke test: GPU sanity, then the complete run_full path with 1000 iterations on the smoke set, then a short
# second run that forces the early-stop branch (only if enough of the 15 minutes is left).
HERE=/scratch/htc/skhawari/medtech_or/methods/pgsr
RF=${RF:-$HERE/run_full.sh.tmp}
DS=${DS:-/scratch/htc/skhawari/medtech_or/work/smoke_root2/train_2mp}
S=$HERE/smoke; mkdir -p $S
J0=$(date +%s)
echo "host $(hostname) job $SLURM_JOB_ID $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > $S/gpumem_$SLURM_JOB_ID.txt &
SMI=$!
peak() { echo "### peak GPU memory (nvidia-smi, MiB) during $1: $(sort -n $S/gpumem_$SLURM_JOB_ID.txt | tail -1)"; : > $S/gpumem_$SLURM_JOB_ID.txt; }

echo "### 1. sanity"
PATH=/scratch/htc/skhawari/envs/medtech/pgsr/bin:$PATH PYTHONNOUSERSITE=1 python $HERE/scripts/gpu_sanity.py || { echo "SANITY FAILED"; exit 1; }

echo "### 2. run_full, 1000 iterations"
rm -rf $S/run1
MAX_STEPS=1000 EVAL_EVERY=500 SAVE_EVERY=500 MESH_MAX_VIEWS=120 bash $RF $DS $S/run1; RC1=$?
echo "### run_full exit code $RC1, job time so far $(( $(date +%s) - J0 )) s"; peak "run1"
PATH=/scratch/htc/skhawari/envs/medtech/pgsr/bin:$PATH PYTHONNOUSERSITE=1 python $HERE/scripts/check_export.py $DS $S/run1

if [ -z "${SKIP3:-}" ] && [ $(( $(date +%s) - J0 )) -lt 540 ]; then
    echo "### 3. early-stop branch: 600 iterations, evaluation every 100, delta forced to 100 dB (must stop at step 400)"
    rm -rf $S/run2
    MAX_STEPS=600 EVAL_EVERY=100 SAVE_EVERY=300 EARLY_STOP_DELTA=100 MESH=0 bash $RF $DS $S/run2; RC2=$?
    echo "### run_full (early stop) exit code $RC2"; peak "run2"
    cat $S/run2/train_metrics.json | tr -d '\n '; echo; ls $S/run2/model | tr '\n' ' '; echo; cat $S/run2/export/native/best_iteration.txt
else
    echo "### 3. skipped"
fi
kill $SMI
echo "### SMOKE DONE $(date), total $(( $(date +%s) - J0 )) s"
