#!/bin/bash
cd /scratch/htc/skhawari/medtech_or
PYT=/scratch/htc/skhawari/envs/medtech/tools/bin/python
srun --jobid=6915637 --overlap -n1 -c16 --mem=40G $PYT scripts/seg_open3d.py work/demo_geom/2dgs_7k5_out/room_pointcloud.ply or_dataset_v1/meta/room_bounds.json work/o3d_2dgs7k5 "2DGS 7.5k fused cloud"
echo "EXIT $?" 
