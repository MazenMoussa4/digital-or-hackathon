#!/bin/bash
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 15
#SBATCH -J gs_smoke
#SBATCH -o /scratch/htc/skhawari/medtech_or/methods/smoke_both_%j.log
# One GPU job for both smoke tests: gsplat MCMC, then 2DGS, then short gsplat option checks. WHAT="gsplat 2dgs gsplat_extras" selects.
M=/scratch/htc/skhawari/medtech_or/methods
hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
for w in ${WHAT:-gsplat 2dgs gsplat_extras}; do
  d=$M/$([ $w = 2dgs ] && echo 2dgs || echo gsplat_mcmc)
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $d/smoke_gpumem_${w}_$SLURM_JOB_ID.txt &
  smi=$!
  echo "######## $w  $(date +%T)"
  MODE=$([ $w = gsplat_extras ] && echo extras || echo main) TMO=$([ $w = gsplat_extras ] && echo 110 || echo 330) bash $d/smoke.sh 2>&1 | tee $d/smoke_${w}_$SLURM_JOB_ID.log
  kill $smi
  echo "######## $w peak GPU memory (nvidia-smi, MiB): $(sort -n $d/smoke_gpumem_${w}_$SLURM_JOB_ID.txt | tail -1)   $(date +%T)"
done
