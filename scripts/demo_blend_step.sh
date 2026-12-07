#!/bin/bash
# [demo-geom] build <dir>/scene.blend (CPU, runs where it is called). usage: demo_blend_step.sh [dir = Exports/demo]
W=/scratch/htc/skhawari/medtech_or; E=/scratch/htc/skhawari/envs/medtech
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
D=${1:-$W/Exports/demo}; TMP=$W/work/demo_geom/blend_$(echo "$D" | md5sum | cut -c1-8); mkdir -p $TMP $D/screenshots
cd $W/work/demo_geom && PYTHONPATH=$E/bpy36 $E/gsplat_mcmc/bin/python $W/scripts/demo_blend.py $D $TMP/scene.blend 2>&1 | grep -v "^$" | tail -12
[ -s $TMP/scene.blend ] && cp $TMP/scene.blend $D/scene.blend && echo "- $(date '+%F %T') [demo-geom] scene.blend written to ${D#$W/}/ ($(du -h $D/scene.blend | cut -f1))" >> "$ST"
# verification render of the saved file (Cycles, CPU, a few seconds) -> screenshots
(cd $W/work/demo_geom && THREADS=8 PYTHONPATH=$E/bpy36 $E/gsplat_mcmc/bin/python $W/scripts/demo_blend_render.py $D/scene.blend $D/screenshots 12 2>&1 | grep "^rendered")
