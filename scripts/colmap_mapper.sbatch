#!/bin/bash
#SBATCH -J or_mapper
#SBATCH -p small
#SBATCH -c 96
#SBATCH --mem=250G
#SBATCH -t 30:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/mapper_%j.log
# Incremental SfM (COLMAP 3.11.1) on the matched database: accuracy reference for the global mapper. CPU only.
set -euo pipefail
export PATH=/scratch/htc/skhawari/envs/medtech/colmap_gpu/bin:$PATH
DS=/scratch/htc/skhawari/medtech_or/or_dataset_v1; CW=$DS/colmap; T=${SLURM_CPUS_PER_TASK:-64}
stamp(){ echo "[$(date +%F\ %T)] $*"; }
rm -rf $CW/sparse_raw; mkdir -p $CW/sparse_raw
stamp "incremental mapping"
colmap mapper --database_path $CW/database.db --image_path $DS/images --output_path $CW/sparse_raw --Mapper.num_threads $T \
  --Mapper.ba_refine_principal_point 0 --Mapper.ba_global_images_ratio 1.2 --Mapper.ba_global_points_ratio 1.2 \
  --Mapper.ba_global_max_refinements 3 --Mapper.min_model_size 20 > $CW/log_mapper.txt 2>&1
touch $CW/.mapping_done
for m in $CW/sparse_raw/*/; do stamp "model $m"; colmap model_analyzer --path $m 2>&1 | grep -E "Cameras|Images|Registered|Points|Observations|Mean" || true; done
stamp done
