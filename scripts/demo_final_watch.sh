#!/bin/bash
# [demo-geom] detached watcher: (1) when the final 2DGS export exists, render+fuse+publish it and rebuild scene.blend;
# (2) afterwards rebuild scene.blend whenever objects.json / distances.csv in Exports/demo change (for 4 h).
W=/scratch/htc/skhawari/medtech_or; ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"; R=$W/runs/2dgs/export
cd $W
say(){ echo "- $(date '+%F %T') [demo-geom] $1" >> "$ST"; echo "$1"; }
running(){ squeue -h -j $1 -t R 2>/dev/null | grep -q .; }
n=0
while [ ! -s $R/model.ply ]; do
  sleep 10; n=$((n+1))
  if [ $n -gt 360 ]; then say "final 2DGS export did not appear within 60 min; keeping the 15k geometry"; break; fi
  if ! running 6915672 && [ ! -s $R/model.ply ]; then sleep 20; [ -s $R/model.ply ] || { say "2DGS job ended without export/model.ply; keeping the 15k geometry"; break; }; fi
done
if [ -s $R/model.ply ]; then
  for i in $(seq 1 24); do [ -s $R/model_clean.ply ] && break; sleep 10; done
  SRC=$R/model.ply; [ -s $R/model_clean.ply ] && SRC=$R/model_clean.ply
  sleep 5; mkdir -p work/demo_geom/src; cp $SRC work/demo_geom/src/2dgs_final.ply
  G=""; for j in 6915672 6915673 6922807; do running $j && { G=$j; break; }; done
  if [ -z "$G" ]; then say "no running GPU allocation to render the final 2DGS model in; keeping the 15k geometry"
  else
    say "final 2DGS model ($(basename $SRC)) found; rendering inside $G, then fusing"
    GJOB=$G PUBLISH=1 bash scripts/demo_geom_chain.sh 2dgs_final $W/work/demo_geom/src/2dgs_final.ply
    if [ ! -s work/demo_geom/2dgs_final_out/geometry_info.json ] && [ $G = 6915672 ]; then      # allocation may have ended mid-render: retry in another one
      for j in 6915673 6922807; do running $j && { GJOB=$j PUBLISH=1 bash scripts/demo_geom_chain.sh 2dgs_final $W/work/demo_geom/src/2dgs_final.ply; break; }; done
    fi
  fi
  bash scripts/demo_blend_step.sh
fi
E=$W/Exports/demo
for i in $(seq 1 960); do
  for f in objects.json distances.csv room_mesh.ply; do
    if [ -s $E/$f ] && [ $E/$f -nt $E/scene.blend ]; then sleep 5; bash scripts/demo_blend_step.sh; break; fi
  done
  sleep 15
done
