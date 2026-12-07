#!/bin/bash
# usage: run_measure.sh <seg_dir> <names.json> <out_dir>
cd /scratch/htc/skhawari/medtech_or
PYT=/scratch/htc/skhawari/envs/medtech/tools/bin/python
srun --jobid=6915637 --overlap -n1 -c8 --mem=24G $PYT scripts/measure_scene.py "$1" work/table_scale/metric_scale.json or_dataset_v1/meta/room_bounds.json "$2" "$3" \
  or_dataset_v1/aligned/sparse or_dataset_v1/images ip18_p_main/IMG_0353.png ip18_p_main/IMG_0367.png ip18_p_main/IMG_0346.png
echo "EXIT $?"
