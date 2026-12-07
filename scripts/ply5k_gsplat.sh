#!/bin/bash
# Detached: as soon as gsplat-MCMC writes its 5k-iteration PLY, clean it and run segmentation + measurements (CPU, mapper allocation).
W=/scratch/htc/skhawari/medtech_or; DS=$W/or_dataset_v1; R=$W/runs/gsplat_mcmc; O=$R/ply5k; ST="/scratch/htc/skhawari/Hackathon MedTech/STATUS.md"
say(){ echo "- $(date '+%F %H:%M') [gsplat 5k PLY] $1" >> "$ST"; echo "$(date +%T) $1"; }
until [ -s $R/run/ply/point_cloud_4999.ply ]; do sleep 20; [ -z "$(squeue -h -j 6922807 -o %i)" ] && { say "training job ended before a 5k PLY appeared"; exit 1; }; done
sleep 20; mkdir -p $O; cp $R/run/ply/point_cloud_4999.ply $O/model_5k.ply
srun --jobid=6915637 --overlap -n1 -c 8 --mem=40G bash -c "cd $W/scripts; export MPLCONFIGDIR=/scratch/htc/skhawari/envs/medtech/tmp_build/mpl; P=/scratch/htc/skhawari/envs/medtech/tools/bin/python
  \$P clean_ply.py $O/model_5k.ply $DS/meta/room_bounds.json $O/model_5k_clean.ply && \
  \$P segment_measure.py $O/model_5k_clean.ply $DS/meta/room_bounds.json $DS/aligned/openings.json $O/segmentation 'gsplat-MCMC 5k cleaned'" > $O/process.log 2>&1 \
  && say "5k PLY exported, cleaned and segmented: $(tail -1 $O/process.log | cut -c1-220) (runs/gsplat_mcmc/ply5k/)" \
  || say "processing of the 5k PLY FAILED, see runs/gsplat_mcmc/ply5k/process.log"
