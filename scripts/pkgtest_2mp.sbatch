#!/bin/bash
#SBATCH -J or_pkgtest
#SBATCH -p small
#SBATCH -c 24
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH --exclude=htc-cmp303
#SBATCH -o /scratch/htc/skhawari/medtech_or/work/pkg_test/test_2mp.log
# Test of the packaged scripts, 2 MP route, on the pilot model, from the unpacked test copy of the package.
set -euo pipefail
export PATH=/scratch/htc/skhawari/envs/medtech/tools/bin:$PATH MPLCONFIGDIR=/scratch/htc/skhawari/envs/medtech/tmp_build/mpl
cd /scratch/htc/skhawari/medtech_or/work/pkg_test/or_colmap; rm -rf colmap/sparse_2mp out_2mp
bash colmap/make_2mp_model.sh /scratch/htc/skhawari/medtech_or/work/pilot/sparse/0 $PWD/colmap/sparse_2mp
OR_IMAGES=$PWD/images_2mp MANUAL_MASKS=$PWD/meta/manual_masks_2mp.json JOBS=24 bash scripts/finalize_dataset.sh $PWD/colmap/sparse_2mp $PWD/out_2mp
echo "TEST_2MP_OK"
