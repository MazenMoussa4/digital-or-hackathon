#!/bin/bash
# usage: seg_measure_publish.sh <tag>   segments work/demo_geom/current/dataset_frame/room_pointcloud.ply (unscaled), measures, publishes to Exports/demo
set -e
cd /scratch/htc/skhawari/medtech_or; T=$1
SRC=$(readlink -f work/demo_geom/current); CL=$SRC/dataset_frame/room_pointcloud.ply
cp $SRC/geometry_info.json work/o3d_src_$T.json 2>/dev/null || true
bash work/run_seg.sh $CL work/o3d_$T "fused cloud $T ($(basename $SRC))" | tee work/o3d_$T.log
grep -q "EXIT 0" work/o3d_$T.log
bash work/run_measure.sh work/o3d_$T work/ident/names.json work/measure_$T | tee work/measure_$T.log
grep -q "EXIT 0" work/measure_$T.log
M=work/measure_$T
cp $M/room_segmented.ply $M/boxes_lineset.ply $M/objects.json $M/distances.csv Exports/demo/
cp $M/screenshots/* Exports/demo/screenshots/
echo "- $(date '+%F %T') [seg] republished room_segmented.ply/objects.json/distances.csv/screenshots from segmentation of $(basename $SRC) ($T): $(grep -m1 'robot            operating_table' $M/../measure_$T.log | sed 's/  */ /g')" >> "/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
echo PUBLISHED
