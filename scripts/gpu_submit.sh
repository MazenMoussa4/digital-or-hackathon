#!/bin/bash
# Submit a GPU batch job only if the user's GPU jobs (running + pending, all sessions) stay within the cap.
# usage: gpu_submit.sh <sbatch arguments...>     prints the sbatch answer, or "BUSY n" (exit 3) when the cap is reached.
MAX=${GPU_CAP:-3}
exec 9>/scratch/htc/skhawari/medtech_or/logs/.gpu_submit.lock
flock 9
n=$(squeue -u $USER -h -t PD,R,CF -o "%b %r" | grep gpu | grep -vc Dependency)
if [ "$n" -ge "$MAX" ]; then echo "BUSY $n GPU jobs already queued or running (cap $MAX)"; exit 3; fi
sbatch "$@"
