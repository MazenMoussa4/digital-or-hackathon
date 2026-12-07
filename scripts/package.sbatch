#!/bin/bash
#SBATCH -J or_package
#SBATCH -p small
#SBATCH -c 32
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/package_%j.log
# Portable dataset package. Runs as soon as the dataset is validated; independent of training.
W=/scratch/htc/skhawari/medtech_or; DS=$W/or_dataset_v1
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"; EX="/scratch/htc/skhawari/Hackathon MedTech/Exports"
say(){ echo "- $(date '+%F %T') [package] $1" >> "$ST"; echo "$1"; }
[ -f $DS/.validated ] || { say "dataset not validated; nothing packaged"; exit 1; }
[ -f "$EX/dataset_package/or_dataset_v1_fullres.tar.gz" ] && [ -z "${FORCE:-}" ] && { say "package already exists"; exit 0; }
mkdir -p "$EX"; [ -L $W/Exports ] || ln -s "$EX" $W/Exports
cd $W/scripts && /scratch/htc/skhawari/envs/medtech/tools/bin/python package_dataset.py $DS $W/Exports/dataset_package ${1:-core,fullres,methods} \
  && say "portable package ready: $(cd $W/Exports/dataset_package && du -sh . | cut -f1) in Exports/dataset_package (see DOWNLOAD.md)" || { say "packaging FAILED, see logs/package_$SLURM_JOB_ID.log"; exit 1; }
