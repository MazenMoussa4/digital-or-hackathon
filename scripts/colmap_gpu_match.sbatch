#!/bin/bash
#SBATCH -J or_gpumatch
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 24
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/gpumatch_%j.log
# GPU matching with COLMAP 3.11.1 (CUDA build, same version as the database). Resumes: pairs already matched on CPU are skipped.
set -euo pipefail
export PATH=/scratch/htc/skhawari/envs/medtech/colmap_gpu/bin:$PATH
DS=/scratch/htc/skhawari/medtech_or/or_dataset_v1
CW=$DS/colmap; DB=$CW/database.db; T=${SLURM_CPUS_PER_TASK:-32}
VT=/scratch/htc/skhawari/envs/medtech/data/vocab_tree_flickr100K_words256K.bin
stamp(){ echo "[$(date +%F\ %T)] $*"; }
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
colmap -h 2>&1 | sed -n 2p
if [ ! -f $CW/.matching_done ]; then
  # take over from the CPU fallback job (same database): stop it, wait until it is gone, verify the database
  touch $CW/.gpu_matching_active      # a CPU job that starts later sees this marker and exits
  for j in $(squeue -u $USER -h -n or_colmap -o %i); do stamp "stopping CPU job $j"; scancel $j; done
  while [ -n "$(squeue -u $USER -h -n or_colmap -o %i)" ]; do sleep 3; done
  [ -f $CW/.matching_done ] && { stamp "CPU job finished matching meanwhile"; exit 0; }
  /scratch/htc/skhawari/envs/medtech/tools/bin/python -c "
import sqlite3; c=sqlite3.connect('$DB'); c.execute('pragma wal_checkpoint(TRUNCATE)')
print('quick_check', c.execute('pragma quick_check').fetchone()[0], '| pairs', c.execute('select count(*) from matches').fetchone()[0], '| images with descriptors', c.execute('select count(*) from descriptors').fetchone()[0])"
  stamp "sequential matching (GPU, resume)"
  colmap sequential_matcher --database_path $DB --SiftMatching.use_gpu 1 --SiftMatching.num_threads $T --SiftMatching.guided_matching 1 \
    --SequentialMatching.overlap 15 --SequentialMatching.quadratic_overlap 1 > $CW/log_gpu_match_seq.txt 2>&1
  stamp "vocab-tree matching (GPU)"
  colmap vocab_tree_matcher --database_path $DB --SiftMatching.use_gpu 1 --SiftMatching.num_threads $T --SiftMatching.guided_matching 1 \
    --VocabTreeMatching.num_images 50 --VocabTreeMatching.vocab_tree_path $VT > $CW/log_gpu_match_vocab.txt 2>&1
  stamp "exhaustive photo-photo matching (GPU)"
  colmap matches_importer --database_path $DB --match_list_path $CW/photo_pairs.txt --match_type pairs \
    --SiftMatching.use_gpu 1 --SiftMatching.num_threads $T --SiftMatching.guided_matching 1 > $CW/log_gpu_match_photos.txt 2>&1
  touch $CW/.matching_done
fi
stamp done
