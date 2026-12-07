#!/bin/bash
# Hybrid pipeline for one improved model (never touches Exports/demo):
#   geometry (peer script improved_geom.sh: depth render with srun --overlap in a RUNNING GPU job, TSDF fusion, mesh, scene.blend)
#   -> Open3D segmentation (seg_open3d.py) -> robot/equipment localisation + distances (measure_scene.py, names by reference position)
#   -> objects.json, distances.csv, room_segmented.ply, boxes_lineset.ply, screenshots into Exports/improved/<method>/geometry/
#   -> boxes and distance lines added to that scene.blend (demo_blend_step.sh). Measurements stay PROVISIONAL.
# usage: improved_hybrid.sh <method> <gaussian.ply>   (picks a running GPU job of ours for the render step)
set -uo pipefail
M=$1; PLY=$2; W=/scratch/htc/skhawari/medtech_or; G=$W/Exports/improved/$M/geometry
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"; say(){ echo "- $(date '+%F %T') [improved:hybrid $M] $1" >> "$ST"; echo "$1"; }
cd $W
GJ=$(squeue -u $USER -h -t R -o "%i %b" | awk '$2 ~ /gpu/ {print $1}' | head -1)
[ -n "$GJ" ] || { say "no running GPU job to render in; hybrid step postponed"; exit 3; }
# CPU allocation for fusion/segmentation/measurement: the dedicated holder job (work/cpu_job_id), else the old mapper allocation
CJOB=""; for c in $(cat $W/work/cpu_job_id 2>/dev/null) 6915637; do squeue -h -j $c -t R 2>/dev/null | grep -q . && { CJOB=$c; break; }; done
[ -n "$CJOB" ] || { say "no running CPU allocation; hybrid step postponed"; exit 3; }
export CJOB
say "started (render inside GPU job $GJ, CPU steps in job $CJOB)"
bash scripts/improved_geom.sh $M "$PLY" $GJ > work/improved_geom_$M.log 2>&1 || { say "geometry FAILED: $(tail -2 work/improved_geom_$M.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
CL=$W/work/demo_geom/imp_${M}_out/dataset_frame/room_pointcloud.ply
[ -s $CL ] || { say "no fused cloud at $CL"; exit 1; }
bash work/run_seg.sh $CL work/o3d_imp_$M "improved $M fused cloud" > work/o3d_imp_$M.log 2>&1; grep -q "EXIT 0" work/o3d_imp_$M.log || { say "segmentation FAILED"; exit 1; }
PYT=/scratch/htc/skhawari/envs/medtech/tools/bin/python
srun --jobid=$CJOB --overlap -n1 -c8 --mem=24G $PYT scripts/measure_scene.py work/o3d_imp_$M work/table_scale/metric_scale.json or_dataset_v1/meta/room_bounds.json \
  work/ident/names.json work/measure_imp_$M or_dataset_v1/aligned/sparse or_dataset_v1/images ip18_p_main/IMG_0353.png ip18_p_main/IMG_0367.png ip18_p_main/IMG_0346.png \
  > work/measure_imp_$M.log 2>&1 || { say "measurement FAILED: $(tail -2 work/measure_imp_$M.log | tr '\n' ' ' | cut -c1-200)"; exit 1; }
mkdir -p $G/screenshots
cp work/measure_imp_$M/{room_segmented.ply,boxes_lineset.ply,objects.json,distances.csv} $G/ && cp work/measure_imp_$M/screenshots/* $G/screenshots/
bash scripts/demo_blend_step.sh $G > work/blend_imp_$M.log 2>&1 || say "blend step failed (see work/blend_imp_$M.log)"
say "done: $(grep -m1 'robot            operating_table' work/measure_imp_$M.log | sed 's/  */ /g') -> $G"
