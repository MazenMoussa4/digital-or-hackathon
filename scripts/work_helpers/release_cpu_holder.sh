#!/bin/bash
# Release or_cpu_hybrid as soon as the hybrid runs for gs3d_depth and planargs are done, or the hybrid watcher has exited.
W=/scratch/htc/skhawari/medtech_or
while true; do
  [ -f $W/work/hybrid_gs3d_depth.done ] && [ -f $W/work/hybrid_planargs.done ] && break
  kill -0 2145383 2>/dev/null || break
  sleep 60
done
sleep 30; touch $W/work/cpu_holder.release
echo "- $(date '+%F %T') [improved] all hybrid runs finished; CPU allocation $(cat $W/work/cpu_job_id) released" >> "/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
