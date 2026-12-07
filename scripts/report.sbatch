#!/bin/bash
#SBATCH -J or_report
#SBATCH -p small
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/report_%j.log
# Collect everything under Exports/ and write REPORT.md. Runs after all four training jobs ended (successfully or not).
W=/scratch/htc/skhawari/medtech_or
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
cd $W/scripts && /scratch/htc/skhawari/envs/medtech/tools/bin/python make_report.py && echo "- $(date '+%F %T') [report] Exports/ and Exports/REPORT.md written" >> "$ST" || echo "- $(date '+%F %T') [report] FAILED, see logs/report_$SLURM_JOB_ID.log" >> "$ST"
