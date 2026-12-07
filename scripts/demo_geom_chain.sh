#!/bin/bash
# [demo-geom] render (GPU, inside allocation $GJOB) then fuse (CPU, inside allocation $CJOB) for one checkpoint.
# usage: demo_geom_chain.sh <tag> <ply> [voxel] [scale]      env: GJOB (GPU allocation to render in), CJOB (CPU allocation; default = work/cpu_job_id), PUBLISH=1|0
W=/scratch/htc/skhawari/medtech_or; TAG=$1; PLY=$2
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
cd $W
CJOB=${CJOB:-$(cat $W/work/cpu_job_id 2>/dev/null)}        # CPU allocation for the fusion step (16 CPUs / 40 GB at most)
srun --jobid=${GJOB:-6915672} --overlap -n1 -c 4 --mem=16G bash scripts/demo_render_step.sh $PLY $W/work/demo_geom/$TAG > logs/demo_render_$TAG.log 2>&1 \
  || { echo "- $(date '+%F %T') [demo-geom] render FAILED for $TAG: $(tail -1 logs/demo_render_$TAG.log | cut -c1-200)" >> "$ST"; exit 1; }
PUBLISH=${PUBLISH:-1} srun --jobid=$CJOB --overlap -n1 -c 16 --mem=40G bash scripts/demo_fuse_step.sh $TAG ${3:-0.02} $4 > logs/demo_fuse_$TAG.log 2>&1
