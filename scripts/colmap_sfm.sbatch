#!/bin/bash
#SBATCH -J or_colmap
#SBATCH -p small
#SBATCH -c 96
#SBATCH --mem=300G
#SBATCH -t 30:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/colmap_%j.log
# CPU-only COLMAP 3.11.1: features -> matching -> incremental mapping. No GPU is used.
set -euo pipefail
export PATH=/scratch/htc/skhawari/envs/medtech/tools/bin:$PATH
DS=/scratch/htc/skhawari/medtech_or/or_dataset_v1
CW=$DS/colmap; DB=$CW/database.db; IMG=$DS/images; T=${SLURM_CPUS_PER_TASK:-64}
VT=/scratch/htc/skhawari/envs/medtech/data/vocab_tree_flickr100K_words256K.bin
stamp(){ echo "[$(date +%F\ %T)] $*"; }
if [ ! -f $CW/.features_done ]; then
  rm -f $DB
  while IFS=$'\t' read -r g model params; do
    stamp "features $g ($model $params)"
    colmap feature_extractor --database_path $DB --image_path $IMG --image_list_path $CW/lists/$g.txt \
      --ImageReader.single_camera_per_folder 1 --ImageReader.camera_model $model --ImageReader.camera_params "$params" \
      --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads $T --SiftExtraction.max_image_size 3200 \
      --SiftExtraction.max_num_features 10000 --SiftExtraction.estimate_affine_shape 1 --SiftExtraction.domain_size_pooling 1 > $CW/log_features_$g.txt 2>&1
  done < $CW/groups.tsv
  touch $CW/.features_done
fi
if [ ! -f $CW/.matching_done ]; then
  [ -f $CW/.gpu_matching_active ] && { stamp "GPU matching job owns the database; exiting"; exit 0; }
  stamp "sequential matching"
  colmap sequential_matcher --database_path $DB --SiftMatching.use_gpu 0 --SiftMatching.num_threads $T --SiftMatching.guided_matching 1 \
    --SequentialMatching.overlap 15 --SequentialMatching.quadratic_overlap 1 > $CW/log_match_seq.txt 2>&1
  stamp "vocab-tree matching (loop closure across clips, sessions and photos)"
  colmap vocab_tree_matcher --database_path $DB --SiftMatching.use_gpu 0 --SiftMatching.num_threads $T --SiftMatching.guided_matching 1 \
    --VocabTreeMatching.num_images 50 --VocabTreeMatching.vocab_tree_path $VT > $CW/log_match_vocab.txt 2>&1
  stamp "exhaustive photo-photo matching"
  colmap matches_importer --database_path $DB --match_list_path $CW/photo_pairs.txt --match_type pairs \
    --SiftMatching.use_gpu 0 --SiftMatching.num_threads $T --SiftMatching.guided_matching 1 > $CW/log_match_photos.txt 2>&1
  touch $CW/.matching_done
fi
if [ ! -f $CW/.mapping_done ]; then
  stamp "incremental mapping"
  rm -rf $CW/sparse_raw; mkdir -p $CW/sparse_raw
  colmap mapper --database_path $DB --image_path $IMG --output_path $CW/sparse_raw --Mapper.num_threads $T \
    --Mapper.ba_refine_principal_point 0 --Mapper.ba_global_images_ratio 1.2 --Mapper.ba_global_points_ratio 1.2 \
    --Mapper.ba_global_max_refinements 3 --Mapper.min_model_size 20 > $CW/log_mapper.txt 2>&1
  touch $CW/.mapping_done
fi
for m in $CW/sparse_raw/*/; do stamp "model $m"; colmap model_analyzer --path $m 2>&1 | grep -E "Cameras|Images|Registered|Points|Observations|Mean" || true; done
stamp done
