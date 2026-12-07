#!/bin/bash
#SBATCH -J or_cpu_hybrid
#SBATCH -p small
#SBATCH -c 16
#SBATCH --mem=46G
#SBATCH -t 05:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/cpu_hybrid_%j.log
# CPU allocation for the Open3D fusion / segmentation / measurement steps of the improved hybrid pipeline (srun --jobid=<this> --overlap).
# Replaces the old mapper allocation 6915637 (cancelled at the 10 h walltime cap). Ends when work/cpu_holder.release exists.
W=/scratch/htc/skhawari/medtech_or
echo $SLURM_JOB_ID > $W/work/cpu_job_id
while [ ! -f $W/work/cpu_holder.release ]; do sleep 30; done
rm -f $W/work/cpu_holder.release; echo "released $(date)"
