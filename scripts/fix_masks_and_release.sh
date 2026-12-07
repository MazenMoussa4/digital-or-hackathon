#!/bin/bash
# Detached: regenerate masks in the mapper allocation, check them, then release the four training jobs and resubmit the package job.
W=/scratch/htc/skhawari/medtech_or; DS=$W/or_dataset_v1; ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
say(){ echo "- $(date '+%F %H:%M') [mask fix] $1" >> "$ST"; echo "$(date +%T) $1"; }
srun --jobid=6915637 --overlap -n1 -c 16 --mem=60G bash $W/scripts/fix_masks.sh > $W/logs/fix_masks.log 2>&1; rc=$?
n2=$(find $DS/train_2mp/masks -name "*.png" 2>/dev/null | wc -l)
if [ $rc -ne 0 ] || [ $n2 -lt 100 ] || ! grep -q "GATE PASSED" $W/logs/fix_masks.log; then
  say "FAILED (exit $rc, $n2 masks in train_2mp); training jobs stay on hold, see logs/fix_masks.log"; exit 1; fi
for j in 6915670 6915671 6915672 6915673; do scontrol release $j; done
say "masks regenerated (opening_2 = poster on a closed door removed; opening_1 = door open only in S5 restricted to S5): $(grep 'masks written' $W/logs/fix_masks.log | head -1); train_2mp masks: $n2. Training jobs 6915670-6915673 released."
jid=$(FORCE=1 sbatch --parsable $W/scripts/package.sbatch) && say "package job resubmitted as $jid"
