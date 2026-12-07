#!/bin/bash
#SBATCH -J or_finalize
#SBATCH -p small
#SBATCH -c 64
#SBATCH --mem=200G
#SBATCH -t 04:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/finalize_%j.log
# Finalize the shared dataset from one SfM candidate (argument: glomap | incremental). Does nothing if a dataset is already validated.
set -uo pipefail
W=/scratch/htc/skhawari/medtech_or; DS=$W/or_dataset_v1; CW=$DS/colmap; S=$W/scripts; PY=/scratch/htc/skhawari/envs/medtech/tools/bin/python
ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
say(){ echo "- $(date '+%F %T') [finalize $1] $2" >> "$ST"; echo "$2"; }
C=${1:-glomap}
if [ $C = glomap ]; then MODEL=$CW/sparse_glomap/0; else MODEL=$(ls -S $CW/sparse_raw/*/images.bin | head -1 | xargs dirname); fi
if [ -f $DS/.validated ]; then
  say $C "dataset already validated from '$(cat $DS/.validated)'; writing the comparison statistics of the $C model only"
  cd $S && $PY validate_sfm.py $MODEL $DS/meta/validation_$C > $DS/meta/validation_$C.txt 2>&1; exit 0
fi
[ -f $MODEL/images.bin ] || { say $C "no model at $MODEL"; exit 1; }
say $C "started with model $MODEL"
bash $S/finalize_dataset.sh $MODEL $DS || { say $C "FAILED in finalize_dataset.sh (see logs/finalize_$SLURM_JOB_ID.log)"; exit 1; }
if $PY $S/gate.py $DS $C | tee $DS/meta/gate.txt; then say $C "dataset VALIDATED: $(head -2 $DS/meta/validation.txt | tail -1)"; else say $C "gates FAILED: $(grep FAIL $DS/meta/gate.txt | tr '\n' ';')"; exit 1; fi
