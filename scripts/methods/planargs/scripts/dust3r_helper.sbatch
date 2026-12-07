#!/bin/bash
#SBATCH -p small
#SBATCH -J or_planargs_dust3r_helper
#SBATCH -o /scratch/htc/skhawari/medtech_or/methods/planargs/logs/dust3r_helper_%j.log
# Second-GPU helper for the PlanarGS DUSt3R prior stage of runs/planargs (main job: scripts/train_job.sbatch planargs).
# Works through the image groups from the LAST one backwards (DUST3R_ORDER=reverse) and stops at the first group folder the
# main (forward) process has already created; the main process skips every group whose outputs are complete. Same group
# size as the main job (GROUP, default 25), separate output folder per group, no shared state. Exits when done -> GPU released.
# submit: sbatch --dependency=afterany:<job> --gres=gpu:1 -c 16 --mem=46G -t 4:00:00 dust3r_helper.sbatch
source /scratch/htc/skhawari/medtech_or/methods/planargs/scripts/env.sh
export PYTHONUNBUFFERED=1 DUST3R_ORDER=reverse
R=/scratch/htc/skhawari/medtech_or/runs/planargs; D=$R/data
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
say() { echo "- $(date '+%F %T') [improved:planargs] dust3r helper job $SLURM_JOB_ID: $1" >> "$ST"; echo "$1"; }
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
if [ -e $R/stages/dust3r.done ] || [ ! -d $D/images ]; then say "nothing to do (DUSt3R stage already finished or no data), exiting"; exit 0; fi
say "started on $GPU, node $(hostname -s), group size ${GROUP:-25}, reverse order"
cd $PGS_SRC
t0=$(date +%s)
python run_geomprior.py -s $D --group_size ${GROUP:-25} --ckpt_mv $CKPT_MV --skip_align; rc=$?
n=$(grep -c "^group [0-9]*/[0-9]*: [0-9]* images" /scratch/htc/skhawari/medtech_or/methods/planargs/logs/dust3r_helper_$SLURM_JOB_ID.log)
say "finished (exit $rc) after $(( ($(date +%s) - t0) / 60 )) min; $n groups computed by the helper; GPU released"
exit $rc
