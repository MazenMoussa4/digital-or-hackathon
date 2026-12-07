#!/bin/bash
#SBATCH -J or_gpumatch2
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 24
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/gpumatch2_%j.log
# Loop closure on GPU: exhaustive matching inside a spread subset (all photos + every 3rd sharp keyframe + every 8th blurred one).
# Replaces the vocab-tree stage, whose CPU-side indexing took 1.4 s per image. Sequential matching is already complete.
set -euo pipefail
export PATH=/scratch/htc/skhawari/envs/medtech/colmap_gpu/bin:$PATH
DS=/scratch/htc/skhawari/medtech_or/or_dataset_v1; CW=$DS/colmap; DB=$CW/database.db; T=${SLURM_CPUS_PER_TASK:-24}
stamp(){ echo "[$(date +%F\ %T)] $*"; }
for j in $(squeue -u $USER -h -n or_gpumatch,or_colmap -o %i); do stamp "stopping job $j"; scancel $j; done
while [ -n "$(squeue -u $USER -h -n or_gpumatch,or_colmap -o %i)" ]; do sleep 3; done
/scratch/htc/skhawari/envs/medtech/tools/bin/python -c "
import sqlite3; c=sqlite3.connect('$DB'); c.execute('pragma wal_checkpoint(TRUNCATE)')
print('quick_check', c.execute('pragma quick_check').fetchone()[0], '| pairs', c.execute('select count(*) from matches').fetchone()[0], '| images with descriptors', c.execute('select count(*) from descriptors').fetchone()[0])"
stamp "subset exhaustive matching (GPU)"
colmap matches_importer --database_path $DB --match_list_path $CW/subset_pairs.txt --match_type pairs \
  --SiftMatching.use_gpu 1 --SiftMatching.num_threads $T --SiftMatching.guided_matching 1 > $CW/log_gpu_match_subset.txt 2>&1
/scratch/htc/skhawari/envs/medtech/tools/bin/python -c "
import sqlite3; c=sqlite3.connect('$DB'); c.execute('pragma wal_checkpoint(TRUNCATE)')
print('after matching: quick_check', c.execute('pragma quick_check').fetchone()[0], '| pairs', c.execute('select count(*) from matches').fetchone()[0], '| verified pairs', c.execute('select count(*) from two_view_geometries where rows>=15').fetchone()[0])"
touch $CW/.matching_done
stamp done
