#!/bin/bash
#SBATCH -J or_evaltest
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:10:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/evaltest_%j.log
W=/scratch/htc/skhawari/medtech_or; R=$W/work/evaltest; D=$W/work/smoke_root2
PYT=/scratch/htc/skhawari/envs/medtech/tools/bin/python; ENV=/scratch/htc/skhawari/envs/medtech/gsplat_mcmc
export TORCH_HOME=/scratch/htc/skhawari/envs/medtech/torch_home MPLCONFIGDIR=/scratch/htc/skhawari/envs/medtech/tmp_build/mpl
cd $W/scripts
$PYT clean_ply.py $R/export/model.ply $D/aligned/room_bounds.json $R/export/model_clean.ply
PATH=$ENV/bin:$PATH:/usr/sbin CUDA_HOME=$ENV $ENV/bin/python render_eval.py $R/export/model.ply $D/train_2mp $R/eval/original "test original"
PATH=$ENV/bin:$PATH:/usr/sbin CUDA_HOME=$ENV $ENV/bin/python render_eval.py $R/export/model_clean.ply $D/train_2mp $R/eval/clean "test cleaned"
