#!/bin/bash
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -J pgs_train
#SBATCH -o /scratch/htc/skhawari/medtech_or/methods/planargs/logs/train_%j.log
# TEMPLATE (not run during setup). PlanarGS training, 30k iterations, validation list, masks, eval every 2.5k, checkpoints every 5k,
# followed by rendering + TSDF mesh and the final test metrics.
#   submit:  P=<prepared dir> OUT=<model dir> /scratch/htc/skhawari/medtech_or/scripts/gpu_submit.sh -t <minutes> scripts/full_train.sbatch
source /scratch/htc/skhawari/medtech_or/methods/planargs/scripts/env.sh
: ${P:?set P to the prepared dataset directory (with geomprior/ and planarprior/)} ${OUT:?set OUT to the model directory}
cd $PGS_SRC
set -e
IT25=$(seq -s ' ' 2500 2500 30000); IT50=$(seq -s ' ' 5000 5000 30000)
python train.py -s $P -m $OUT -r 1 --eval --data_device ${DATA_DEVICE:-cpu} --iterations 30000 \
       --test_iterations $IT25 --save_iterations $IT25 --checkpoint_iterations $IT50 ${RESUME:+--start_checkpoint $RESUME}
python render.py -m $OUT --iteration 30000 --voxel_size ${VOXEL:-0.02} --max_depth ${MAXDEPTH:-10.0}    # renders, depth, normals, mesh/tsdf_fusion{,_post}.ply
python metrics.py -m $OUT                                                                               # results.json (SSIM, PSNR, LPIPS on the validation views)
