#!/bin/bash
# Detached: refresh Exports/improved/COMPARISON.md every 2 min; when a new method is evaluated and beats the baselines
# (PSNR > best baseline 21.64 dB, or PSNR >= 20.74 dB with depth agreement > 0.511), run improved_hybrid.sh on its better variant.
W=/scratch/htc/skhawari/medtech_or; PYT=/scratch/htc/skhawari/envs/medtech/tools/bin/python
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
declare -A RUN=([pgsr]=planar [planargs]=planargs [splatfacto_big]=splatfacto_big [gs3d_depth]=gs3d_depth)
T0=$(date +%s)
while [ $(( $(date +%s) - T0 )) -lt 39600 ]; do
  $PYT $W/scripts/make_comparison.py $W/Exports/improved > /dev/null 2>&1
  pending=0
  for m in pgsr planargs splatfacto_big gs3d_depth; do
    r=$W/runs/${RUN[$m]}; [ -f $W/work/hybrid_$m.done ] && continue
    if [ ! -f $r/eval/clean/metrics.json ]; then pending=1; continue; fi
    dec=$($PYT - <<PY
import json
o=json.load(open("$r/eval/original/metrics.json")); c=json.load(open("$r/eval/clean/metrics.json"))
v,b=("clean",c) if c["psnr"]>=o["psnr"]-0.1 else ("original",o)
better = b["psnr"] > 21.64 or (b["psnr"] >= 20.74 and b.get("depth_within_5pct",0) > 0.511)
print("%s %s %.2f %.3f" % ("yes" if better else "no", v, b["psnr"], b.get("depth_within_5pct",0)))
PY
)
    set -- $dec
    if [ "$1" = yes ]; then
      P=$r/export/model_clean.ply; [ "$2" = original ] && P=$r/export/model.ply
      echo "- $(date '+%F %T') [improved] $m beats the baselines (PSNR $3 dB, depth<=5% $4, variant $2): running the hybrid pipeline" >> "$ST"
      bash $W/scripts/improved_hybrid.sh $m $P > $W/work/hybrid_$m.log 2>&1; rc=$?
      if [ $rc -eq 3 ]; then pending=1; continue; fi
      touch $W/work/hybrid_$m.done
    else
      echo "- $(date '+%F %T') [improved] $m does not beat the baselines (PSNR $3 dB, depth<=5% $4); no hybrid run" >> "$ST"; touch $W/work/hybrid_$m.done
    fi
  done
  [ $pending = 0 ] && break
  sleep 120
done
$PYT $W/scripts/make_comparison.py $W/Exports/improved > /dev/null 2>&1; echo "hybrid watcher finished"
