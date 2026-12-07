#!/bin/bash
# Turn a raw SfM model into the validated shared dataset. CPU only.
# usage: finalize_dataset.sh <raw_model_dir> <out_root> [align options...]     (out_root = dataset root; the pilot uses its own root)
set -euo pipefail
MODEL=$1; OUT=$2; shift 2
S=/scratch/htc/skhawari/medtech_or/scripts; PY=/scratch/htc/skhawari/envs/medtech/tools/bin/python
DS=/scratch/htc/skhawari/medtech_or/or_dataset_v1; COLMAP=/scratch/htc/skhawari/envs/medtech/colmap_gpu/bin/colmap
export OR_OUT=$OUT; cd $S
stamp(){ echo "[$(date +%F\ %T)] $*"; }
mkdir -p $OUT/meta $OUT/splits $OUT/aligned
stamp "validation";      $PY validate_sfm.py $MODEL $OUT/meta/validation > $OUT/meta/validation.txt 2>&1; head -3 $OUT/meta/validation.txt
stamp "alignment";       $PY align_scene.py $MODEL $OUT/aligned "$@" | tee $OUT/meta/alignment.txt
stamp "openings";        $PY find_openings.py $OUT/aligned | tee $OUT/meta/openings.txt
stamp "splits";          $PY make_splits.py $OUT/aligned $OUT/splits $OUT/meta | tee $OUT/meta/splits.txt
stamp "masks";           rm -rf $OUT/masks; mkdir -p $OUT/masks; $PY make_masks.py $OUT/aligned $OUT/masks $DS/meta/manual_masks.json
stamp "export model";    $PY export_dataset.py $OUT/aligned model
stamp "undistortion";    rm -rf $OUT/undistorted
$COLMAP image_undistorter --image_path $DS/images --input_path $OUT/sparse_train/0 --output_path $OUT/undistorted --output_type COLMAP > $OUT/meta/log_undistort.txt 2>&1
rm -rf $OUT/undistorted/stereo $OUT/undistorted/run-colmap-*.sh
stamp "undistorted masks + model"; $PY export_dataset.py $OUT/aligned post
stamp "colour harmonisation"; rm -rf $OUT/colour
cut -f1 $DS/colmap/groups.tsv | xargs -P 19 -I{} $PY colour_stats.py $OUT/aligned/sparse sample {} $OUT/colour > $OUT/meta/log_colour_sample.txt 2>&1
$PY colour_stats.py $OUT/aligned/sparse solve $OUT/colour $OUT/meta ALL | tee $OUT/meta/colour.txt
stamp "2 MP training set"; rm -rf $OUT/train_2mp; $PY export_dataset.py $OUT/aligned fit model
ls $OUT/undistorted/images | xargs -P 19 -I{} $PY export_dataset.py $OUT/aligned fit images {}
stamp "evaluation pack"; $PY export_eval_pack.py $OUT
stamp "finalize done"
