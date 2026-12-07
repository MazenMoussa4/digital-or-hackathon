#!/bin/bash
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -J pgs_priors
#SBATCH -o /scratch/htc/skhawari/medtech_or/methods/planargs/logs/priors_%j.log
# TEMPLATE (not run during setup). PlanarGS prior generation for a prepared dataset P (output of prep_dataset.py).
#   submit:  P=<prepared dir> /scratch/htc/skhawari/medtech_or/scripts/gpu_submit.sh -t <minutes> scripts/full_priors.sbatch
# Resumable: finished DUSt3R groups are skipped (local patch), so the job can be resubmitted after a time limit.
# The alignment and LP3 steps are not resumable per image; they restart from the first image.
source /scratch/htc/skhawari/medtech_or/methods/planargs/scripts/env.sh
: ${P:?set P to the prepared dataset directory}
cd $PGS_SRC
set -e
python run_geomprior.py -s $P --group_size ${GROUP:-40} --ckpt_mv $CKPT_MV --skip_align      # DUSt3R per group -> $P/geomprior/_group*/
python run_geomprior.py -s $P --group_size ${GROUP:-40} --ckpt_mv $CKPT_MV --skip_model      # scale/shift alignment to the COLMAP points -> aligned_depth, prior_normal, resized_confs
python run_lp3.py -s $P -t "${PROMPT:-wall. floor. door. screen. window. ceiling. table}" --ckpt_det $CKPT_DET --ckpt_seg $CKPT_SEG   # -> $P/planarprior/mask
