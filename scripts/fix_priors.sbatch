#!/bin/bash
#SBATCH -J or_priors
#SBATCH -p small
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:20:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/priors_%j.log
set -euo pipefail
CW=/scratch/htc/skhawari/medtech_or/or_dataset_v1/colmap
cp $CW/database.db $CW/backup/database_matched.db
/scratch/htc/skhawari/envs/medtech/tools/bin/python /scratch/htc/skhawari/medtech_or/scripts/fix_priors.py $CW/database.db
