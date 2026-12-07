#!/bin/bash
# [demo-geom] CPU step: TSDF fusion -> point cloud + mesh, then publish to Exports/demo. usage: demo_fuse_step.sh <tag> [voxel] [scale]
W=/scratch/htc/skhawari/medtech_or; PYT=/scratch/htc/skhawari/envs/medtech/tools/bin/python
TAG=$1; OUT=$W/work/demo_geom/${TAG}_out; EXP=${EXP:-$W/Exports/demo}; DEMO=$W/Exports/demo
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
SCALE=$($PYT -c "import json;print(json.load(open('$W/work/table_scale/metric_scale.json'))['scale_factor'])" 2>/dev/null || echo 1.0)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
cd $W/scripts && $PYT demo_fuse.py $W/work/demo_geom/$TAG $W/or_dataset_v1/meta/room_bounds.json $OUT ${2:-0.02} ${3:-$SCALE} $TAG || { echo "- $(date '+%F %T') [demo-geom] fusion FAILED for $TAG" >> "$ST"; exit 1; }
[ "${PUBLISH:-1}" = 1 ] || { echo "- $(date '+%F %T') [demo-geom] $TAG fused (not published): $(tail -1 $W/logs/demo_fuse_$TAG.log | cut -c1-200)" >> "$ST"; exit 0; }
[ "$EXP" = "$DEMO" ] && ln -sfn ${TAG}_out $W/work/demo_geom/current      # `current` follows the demo geometry only
mkdir -p $EXP && cp $OUT/room_pointcloud.ply $OUT/room_pointcloud_down.ply $OUT/room_mesh.glb $OUT/room_mesh.ply $OUT/geometry_info.json $EXP/
echo "- $(date '+%F %T') [demo-geom] $TAG: $(tail -1 $W/logs/demo_fuse_$TAG.log 2>/dev/null | cut -c1-200) -> ${EXP#$W/}/{room_pointcloud.ply, room_pointcloud_down.ply, room_mesh.glb}" >> "$ST"
$PYT $W/scripts/demo_screens.py $EXP/room_pointcloud.ply $EXP/screenshots "$TAG, fused cloud" && echo "- $(date '+%F %T') [demo-geom] geometry screenshots updated in ${EXP#$W/}/screenshots/ (geometry_top, geometry_oblique_a/b, geometry_section_x/y)" >> "$ST"
