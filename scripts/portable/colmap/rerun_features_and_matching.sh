#!/bin/bash
# ONLY IF YOU WANT TO REBUILD THE DATABASE. The shipped colmap/database.db already holds all features and matches.
# usage: bash colmap/rerun_features_and_matching.sh <new_database.db>
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); DB=$1; CW=$R/colmap; T=${THREADS:-$(nproc)}
# 1. features: one camera per folder, initial intrinsics from groups.tsv. Affine shape + domain size pooling run on CPU only
#    (about 2 s per image on 32 cores). For GPU extraction drop both options and set --SiftExtraction.use_gpu 1 (other descriptors!).
while IFS=$'\t' read -r g model params; do
  colmap feature_extractor --database_path "$DB" --image_path "$R/images" --image_list_path "$CW/lists/$g.txt" \
    --ImageReader.single_camera_per_folder 1 --ImageReader.camera_model $model --ImageReader.camera_params "$params" \
    --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads $T --SiftExtraction.max_image_size 3200 \
    --SiftExtraction.max_num_features 10000 --SiftExtraction.estimate_affine_shape 1 --SiftExtraction.domain_size_pooling 1
done < "$CW/groups.tsv"
# 2. matching on GPU: neighbours in each video, then exhaustive inside a spread subset (all photos + every 3rd sharp keyframe)
colmap sequential_matcher --database_path "$DB" --SiftMatching.use_gpu 1 --SiftMatching.num_threads $T --SiftMatching.guided_matching 1 \
  --SequentialMatching.overlap 15 --SequentialMatching.quadratic_overlap 1
colmap matches_importer --database_path "$DB" --match_list_path "$CW/subset_pairs.txt" --match_type pairs \
  --SiftMatching.use_gpu 1 --SiftMatching.num_threads $T --SiftMatching.guided_matching 1
# 3. focal priors (see camera_priors.json)
python "$R/scripts/fix_priors.py" "$DB"
