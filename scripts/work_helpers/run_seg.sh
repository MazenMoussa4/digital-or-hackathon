#!/bin/bash
# usage: run_seg.sh <cloud.ply> <out_dir> <label>   (runs inside the CPU allocation $CJOB, default 6915637)
cd /scratch/htc/skhawari/medtech_or
PYT=/scratch/htc/skhawari/envs/medtech/tools/bin/python
srun --jobid=${CJOB:-6915637} --overlap -n1 -c16 --mem=40G $PYT scripts/seg_open3d.py "$1" or_dataset_v1/meta/room_bounds.json "$2" "$3"
echo "EXIT $?"
