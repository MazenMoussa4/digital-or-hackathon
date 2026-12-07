#!/bin/bash
# [demo-geom] hybrid geometry for one improved model -> Exports/improved/<method>/geometry/ (never Exports/demo).
# usage: improved_geom.sh <method> <gaussian.ply> <running GPU jobid to render in (srun --overlap, no new GPU)>
# Output: room_pointcloud.ply, room_pointcloud_down.ply, room_mesh.glb/.ply, geometry_info.json, screenshots/, scene.blend (metric,
# scale from work/table_scale/metric_scale.json); unscaled cloud for segmentation: work/demo_geom/imp_<method>_out/dataset_frame/.
# If objects.json / distances.csv are placed in the geometry folder, rerun `demo_blend_step.sh <folder>` to add boxes and distance lines.
W=/scratch/htc/skhawari/medtech_or; M=$1; PLY=$2; G=$3
[ -n "$M" ] && [ -s "$PLY" ] && [ -n "$G" ] || { echo "usage: improved_geom.sh <method> <ply> <gpu jobid>"; exit 2; }
squeue -h -j $G -t R 2>/dev/null | grep -q . || { echo "job $G is not running"; exit 3; }
export EXP=$W/Exports/improved/$M/geometry
mkdir -p $EXP $W/work/demo_geom/src; cp "$PLY" $W/work/demo_geom/src/imp_$M.ply
cd $W && GJOB=$G PUBLISH=1 bash scripts/demo_geom_chain.sh imp_$M $W/work/demo_geom/src/imp_$M.ply || exit 1
[ -s $EXP/room_mesh.ply ] && bash scripts/demo_blend_step.sh $EXP
