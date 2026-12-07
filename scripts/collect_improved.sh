#!/bin/bash
# Collector for Exports/improved/: copies every finished checkpoint PLY (5k/10k/15k/20k/30k) and the best model of each new
# method as soon as it exists, writes a conservatively cleaned copy next to it (room-bound crop, invisible/oversized/needle/
# isolated Gaussians; scripts/clean_ply.py), copies evaluation results and keeps INDEX.md (files, sizes, SCP commands) current.
# Never touches runs/, the datasets or Exports/demo. Runs detached until every method has its best model or 11 h have passed.
W=/scratch/htc/skhawari/medtech_or; OUT=$W/Exports/improved; RB=$W/or_dataset_v1/meta/room_bounds.json
PYT=/scratch/htc/skhawari/envs/medtech/tools/bin/python
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
mkdir -p $OUT
declare -A RUN=([pgsr]=planar [planargs]=planargs [splatfacto_big]=splatfacto_big [gs3d_depth]=gs3d_depth)
src_for(){ # method step -> source path
  local m=$1 s=$2 r=$W/runs/${RUN[$1]}
  if [ $m = pgsr ]; then echo $r/model/point_cloud/iteration_$s/point_cloud.ply; else echo $r/ply/model_$s.ply; fi
}
stable(){ [ -s "$1" ] && [ $(( $(date +%s) - $(stat -c %Y "$1") )) -gt 90 ]; }
collect(){ # src dst_base
  local src=$1 dst=$2
  [ -s $dst.ply ] && [ -s ${dst}_clean.ply ] && [ -s ${dst}_clean_view.ply ] && return 0
  if [ ! -s $dst.ply ]; then stable "$src" || return 0; cp "$src" $dst.ply.tmp && mv $dst.ply.tmp $dst.ply; fi
  [ -s ${dst}_clean.ply ] || (cd $W/scripts && $PYT clean_ply.py $dst.ply $RB ${dst}_clean.ply > ${dst}_clean.log 2>&1) || echo "clean failed: $dst" >> $OUT/collector_errors.log
  [ -s ${dst}_clean_view.ply ] || (cd $W/scripts && CLEAN_KEEP_BELOW_FLOOR=1 $PYT clean_ply.py $dst.ply $RB ${dst}_clean_view.ply > ${dst}_clean_view.log 2>&1) || echo "clean_view failed: $dst" >> $OUT/collector_errors.log
  echo "- $(date '+%F %T') [improved] available: $(basename $dst).ply + _clean.ply + _clean_view.ply ($(du -h $dst.ply | cut -f1))" >> "$ST"
}
index(){
  { echo "# Exports/improved: new reconstruction methods (generated $(date '+%F %T'))"; echo
    echo "Gaussian PLYs (standard 3DGS layout, Brush-compatible; dataset frame: z up, floor z = 0, PROVISIONAL metres; x 0.9693 = table-length metric scale)."; echo
    echo "Per checkpoint: \`<m>_<k>.ply\` = original; \`_clean.ply\` = conservative cleaning incl. everything below the floor (geometry/measurement); \`_clean_view.ply\` = same but keeps the below-floor mirror Gaussians of the glossy-floor reflections (best for viewing in Brush). \`*_best*\` = checkpoint with the best validation PSNR, not necessarily the last. Comparison: COMPARISON.md, comparison_views.jpg."; echo
    echo "| File | Size |"; echo "|---|---|"
    (cd $OUT && find . -name "*.ply" -printf "%P %s\n" | sort | awk '{printf "| `%s` | %.0f MB |\n", $1, $2/1e6}')
    echo; echo '```bash'
    echo "# everything (resumable)"; echo "rsync -avP skhawari@htc-login03.zib.de:$OUT/ ./or_improved/"
    echo "# one method, e.g. pgsr"; echo "scp -r skhawari@htc-login03.zib.de:$OUT/pgsr ./"
    echo '```'; } > $OUT/INDEX.md.tmp && mv $OUT/INDEX.md.tmp $OUT/INDEX.md
}
T0=$(date +%s)
while [ $(( $(date +%s) - T0 )) -lt 39600 ]; do
  alldone=1
  for m in pgsr planargs splatfacto_big gs3d_depth; do
    r=$W/runs/${RUN[$m]}; mkdir -p $OUT/$m
    for s in 5000 10000 15000 20000 30000; do collect "$(src_for $m $s)" $OUT/$m/${m}_${s%000}k; done
    if [ -s $r/export/model.ply ] && [ -f $r/eval/clean/metrics.json -o -f $r/eval/clean/summary.json -o -d $r/eval/clean ]; then
      collect $r/export/model.ply $OUT/$m/${m}_best
      for f in $r/eval/original/*.json $r/eval/clean/*.json $r/timing.json; do [ -f "$f" ] && cp "$f" $OUT/$m/$(basename $(dirname $f))_$(basename $f) 2>/dev/null; done
      cp $r/model/best_iteration.txt $OUT/$m/best_iteration.txt 2>/dev/null
    else alldone=0; fi
    rmdir $OUT/$m 2>/dev/null
  done
  index
  [ $alldone = 1 ] && { echo "all methods collected"; break; }
  sleep 60
done
