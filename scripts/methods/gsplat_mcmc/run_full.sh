#!/bin/bash
# gsplat v1.5.3 + MCMC full training entry point on the ZIB HTC cluster. Call from inside a SLURM GPU job:
#     bash run_full.sh <DS> <OUT>
# Sets the environment, caches (all under /scratch) and the source location, then runs portable/train.sh, which holds
# all settings and documents inputs, outputs and the env overrides (MAX_STEPS, EVAL_EVERY, SAVE_EVERY, MAX_GAUSSIANS,
# EARLY_STOP, EARLY_STOP_MIN_DELTA, EARLY_STOP_AFTER, EXTRA). Exit code 0 only if <OUT>/export/model.ply exists.
M=/scratch/htc/skhawari/medtech_or/methods/gsplat_mcmc
ENV=/scratch/htc/skhawari/envs/medtech/gsplat_mcmc
CACHE=/scratch/htc/skhawari/envs/medtech
export PATH=$ENV/bin:$PATH:/usr/sbin CUDA_HOME=$ENV
export TORCH_HOME=$CACHE/torch_home MPLCONFIGDIR=$CACHE/tmp_build/mpl XDG_CACHE_HOME=$CACHE/xdg_cache
mkdir -p $MPLCONFIGDIR $XDG_CACHE_HOME
export REPO_DIR=/scratch/htc/skhawari/envs/medtech/src/gsplat
exec bash $M/portable/train.sh "$@"
