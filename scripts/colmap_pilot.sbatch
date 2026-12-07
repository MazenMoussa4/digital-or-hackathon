#!/bin/bash
#SBATCH -J or_pilot
#SBATCH -p small
#SBATCH -c 64
#SBATCH --mem=100G
#SBATCH -t 06:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/pilot_%j.log
# Small CPU-only pilot model (perimeter clip sam_v_151559 + Samsung photos) used to develop the post-SfM scripts.
# It is NOT the dataset model; reduced feature settings for speed.
set -euo pipefail
export PATH=/scratch/htc/skhawari/envs/medtech/tools/bin:$PATH
DS=/scratch/htc/skhawari/medtech_or/or_dataset_v1
P=/scratch/htc/skhawari/medtech_or/work/pilot; DB=$P/database.db; IMG=$DS/images; T=${SLURM_CPUS_PER_TASK:-64}
VT=/scratch/htc/skhawari/envs/medtech/data/vocab_tree_flickr100K_words256K.bin
stamp(){ echo "[$(date +%F\ %T)] $*"; }
mkdir -p $P; rm -f $DB; rm -rf $P/sparse; mkdir -p $P/sparse
for g in sam_v_151559 sam_p; do
  line=$(grep -P "^$g\t" $DS/colmap/groups.tsv); model=$(echo "$line" | cut -f2); params=$(echo "$line" | cut -f3)
  stamp "features $g"
  colmap feature_extractor --database_path $DB --image_path $IMG --image_list_path $DS/colmap/lists/$g.txt \
    --ImageReader.single_camera_per_folder 1 --ImageReader.camera_model $model --ImageReader.camera_params "$params" \
    --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads $T --SiftExtraction.max_image_size 1600 --SiftExtraction.max_num_features 4000 > $P/log_features_$g.txt 2>&1
done
stamp "sequential matching"
colmap sequential_matcher --database_path $DB --SiftMatching.use_gpu 0 --SiftMatching.num_threads $T --SequentialMatching.overlap 10 > $P/log_match_seq.txt 2>&1
stamp "vocab-tree matching"
colmap vocab_tree_matcher --database_path $DB --SiftMatching.use_gpu 0 --SiftMatching.num_threads $T \
  --VocabTreeMatching.num_images 25 --VocabTreeMatching.vocab_tree_path $VT > $P/log_match_vocab.txt 2>&1
stamp "mapping"
colmap mapper --database_path $DB --image_path $IMG --output_path $P/sparse --Mapper.num_threads $T \
  --Mapper.ba_refine_principal_point 0 --Mapper.ba_global_images_ratio 1.3 --Mapper.ba_global_points_ratio 1.3 \
  --Mapper.ba_global_max_refinements 2 --Mapper.min_model_size 20 > $P/log_mapper.txt 2>&1
for m in $P/sparse/*/; do stamp "model $m"; colmap model_analyzer --path $m 2>&1 | grep -E "Cameras|Images|Registered|Points|Observations|Mean" || true; done
stamp done
