#!/bin/bash
#SBATCH -J gut3d_smoke
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH -t 15
#SBATCH -o /scratch/htc/skhawari/medtech_or/methods/3dgut/logs/smoke_%j.log
# 3DGUT + MCMC smoke test: 800 it (masks, explicit val list, PLY export) + 100 it PPISP + 100 it distorted cameras = 1000 it.
M=/scratch/htc/skhawari/medtech_or/methods/3dgut
DS=/scratch/htc/skhawari/medtech_or/work/smoke_ds
OUT=$M/smoke/runs_$SLURM_JOB_ID
source $M/env.sh
cd $GUT3D_SRC
mkdir -p $OUT
T0=$SECONDS
hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > $OUT/gpumem.txt &
MON=$!
python - <<'PY'
import torch, ppisp
from fused_ssim import fused_ssim
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(), torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0))
x = torch.rand(1, 3, 64, 64, device="cuda"); print("fused_ssim", float(fused_ssim(x, x)), "ppisp", ppisp.__version__)
PY
COMMON="dataset.downsample_factor=4 dataset.val_list=$M/smoke/val_list.txt dataset.mask_dir=masks_4 num_workers=10 out_dir=$OUT"

echo "=== RUN 1: 3DGUT MCMC, 800 it, masks + val list + PLY export ($((SECONDS-T0)) s)"
timeout 400 python train.py --config-name apps/colmap_3dgut_mcmc.yaml path=$DS experiment_name=mcmc $COMMON \
    n_iterations=800 val_frequency=400 "checkpoint.iterations=[400,800]" strategy.add.max_n_gaussians=500000 export_ply.enabled=true
echo "RUN 1 exit $? ($((SECONDS-T0)) s) peak GPU MiB so far: $(sort -n $OUT/gpumem.txt | tail -1)"

R1=$(ls -d $OUT/mcmc/*/ | head -1)
echo "=== checkpoint -> PLY ($((SECONDS-T0)) s)"
timeout 120 python $M/ckpt_to_ply.py $R1/ours_400/ckpt_400.pt $R1/ckpt_400.ply
echo "ckpt_to_ply exit $?"

echo "=== RUN 2: + PPISP, 100 it ($((SECONDS-T0)) s)"
timeout 200 python train.py --config-name apps/colmap_3dgut_mcmc.yaml path=$DS experiment_name=ppisp $COMMON \
    n_iterations=100 val_frequency=999999 "checkpoint.iterations=[100]" post_processing.method=ppisp post_processing.n_distillation_steps=30 export_ply.enabled=true
echo "RUN 2 exit $? ($((SECONDS-T0)) s)"

echo "=== RUN 3: distorted cameras (OPENCV + SIMPLE_RADIAL), 100 it ($((SECONDS-T0)) s)"
timeout 200 python train.py --config-name apps/colmap_3dgut_mcmc.yaml path=$M/smoke/ds_distorted experiment_name=distorted $COMMON \
    n_iterations=100 val_frequency=999999 "checkpoint.iterations=[100]"
echo "RUN 3 exit $? ($((SECONDS-T0)) s)"

kill $MON
echo "peak GPU memory (MiB, nvidia-smi, whole job): $(sort -n $OUT/gpumem.txt | tail -1)"
find $OUT -maxdepth 4 -not -name "*.png" | sort | head -80
du -sh $OUT
echo "SMOKE DONE ($((SECONDS-T0)) s)"
