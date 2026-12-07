#!/bin/bash
# Runs detached on the login node. When GLOMAP (6921184) has ended with a model: give the queued finalisation job 6921185
# 3 minutes to start; if it is still waiting for CPUs, run the same finalisation as a step inside the incremental mapper's
# allocation (job 6915637: 96 cores, about 20 in use) and, once the dataset is validated, release the training and package
# jobs from their dependency so they queue for GPUs immediately.
W=/scratch/htc/skhawari/medtech_or; CW=$W/or_dataset_v1/colmap; ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
say(){ echo "- $(date '+%F %H:%M') [fast-finalize watcher] $1" >> "$ST"; echo "$(date +%T) $1"; }
while [ -n "$(squeue -h -j 6921184 -o %i 2>/dev/null)" ]; do sleep 20; done
[ -f $CW/sparse_glomap/0/images.bin ] || { say "GLOMAP ended without a model; the normal fallback chain (incremental mapper) stays in place"; exit 0; }
say "GLOMAP model written; waiting up to 3 min for finalisation job 6921185 to get CPUs"
for i in $(seq 18); do st=$(squeue -h -j 6921185 -o %T 2>/dev/null); [ "$st" = RUNNING ] && { say "6921185 started normally"; exit 0; }; [ -z "$st" ] && exit 0; sleep 10; done
[ -n "$(squeue -h -j 6915637 -t R -o %i)" ] || { say "mapper allocation gone; leaving 6921185 queued"; exit 0; }
scontrol hold 6921185
say "6921185 still waiting for CPUs: running finalisation inside the mapper allocation 6915637 (32 cores, step --overlap)"
srun --jobid=6915637 --overlap -n1 -c 32 --mem=80G bash $W/scripts/finalize.sbatch glomap > $W/logs/finalize_overlap.log 2>&1; rc=$?
if [ $rc -eq 0 ] && [ -f $W/or_dataset_v1/.validated ]; then
  for j in 6915670 6915671 6915672 6915673 6921195; do scontrol update JobId=$j Dependency= ; done
  scancel 6921185
  say "dataset validated in the overlap step; training jobs 6915670-6915673 and package job 6921195 released (now waiting only for GPUs/CPUs)"
else
  scancel 6921185
  say "finalisation of the GLOMAP model FAILED in the overlap step (exit $rc, see logs/finalize_overlap.log); trainings now wait for the incremental mapper's finalisation 6915669"
fi
