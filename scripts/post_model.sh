#!/bin/bash
# Clean and evaluate one trained model with the shared tools. usage: post_model.sh <method> <run_dir>   (needs a GPU)
set -euo pipefail
M=$1; R=$2
W=/scratch/htc/skhawari/medtech_or; DS=$W/or_dataset_v1; S=$W/scripts
PYT=/scratch/htc/skhawari/envs/medtech/tools/bin/python; ENV=/scratch/htc/skhawari/envs/medtech/gsplat_mcmc
export TORCH_HOME=/scratch/htc/skhawari/envs/medtech/torch_home MPLCONFIGDIR=/scratch/htc/skhawari/envs/medtech/tmp_build/mpl
cd $S
$PYT clean_ply.py $R/export/model.ply $DS/meta/room_bounds.json $R/export/model_clean.ply
PATH=$ENV/bin:$PATH:/usr/sbin CUDA_HOME=$ENV $ENV/bin/python render_eval.py $R/export/model.ply $DS/train_2mp $R/eval/original "$M original"
PATH=$ENV/bin:$PATH:/usr/sbin CUDA_HOME=$ENV $ENV/bin/python render_eval.py $R/export/model_clean.ply $DS/train_2mp $R/eval/clean "$M cleaned"
# segmentation (floor, ceiling, walls, ceiling fixtures, object clusters) and measurements of the cleaned model; CPU only, never fatal
$PYT segment_measure.py $R/export/model_clean.ply $DS/meta/room_bounds.json $DS/aligned/openings.json $R/segmentation "$M cleaned" \
  > $R/segmentation.log 2>&1 && echo "segmentation: $(tail -1 $R/segmentation.log | cut -c1-200)" || echo "segmentation FAILED (see $R/segmentation.log)"
