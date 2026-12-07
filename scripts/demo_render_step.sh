#!/bin/bash
# [demo-geom] GPU step: render depth/colour for fusion. usage: demo_render_step.sh <ply> <out_dir> [every] [scale]
W=/scratch/htc/skhawari/medtech_or; ENV=/scratch/htc/skhawari/envs/medtech/gsplat_mcmc
export PATH=$ENV/bin:$PATH:/usr/sbin CUDA_HOME=$ENV TORCH_HOME=/scratch/htc/skhawari/envs/medtech/torch_home PYTHONUNBUFFERED=1
cd $W/scripts && $ENV/bin/python demo_render_depth.py "$1" $W/or_dataset_v1/train_2mp "$2" ${3:-5} ${4:-0.5}
