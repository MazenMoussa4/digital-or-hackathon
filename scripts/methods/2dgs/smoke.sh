#!/bin/bash
# 2DGS smoke test (run inside a GPU allocation). usage: smoke.sh [iterations]
ENV=/scratch/htc/skhawari/envs/medtech/gs2d
SRC=/scratch/htc/skhawari/envs/medtech/src/2dgs
DS=${DS:-/scratch/htc/skhawari/medtech_or/work/smoke_ds}
OUT=${OUT:-/scratch/htc/skhawari/medtech_or/methods/2dgs/smoke_out}
IT=${1:-1000}
export PATH=$ENV/bin:$PATH:/usr/sbin
export TORCH_HOME=/scratch/htc/skhawari/envs/medtech/torch_home MPLCONFIGDIR=/scratch/htc/skhawari/envs/medtech/tmp_build/mpl
PORT=$((20000 + ${SLURM_JOB_ID:-1} % 20000))
mkdir -p $OUT; cd $SRC
echo "== imports"; python - <<'PY'
import torch, torchvision, open3d, numpy
import diff_surfel_rasterization, simple_knn._C
print("python ok | torch", torch.__version__, "cuda", torch.version.cuda, "| open3d", open3d.__version__, "| numpy", numpy.__version__)
print("gpu:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
PY
t0=$(date +%s)
echo "== train ($IT iterations)"
timeout 400 python train.py -s $DS -i $([ ${FACTOR:-4} = 1 ] && echo images || echo images_${FACTOR:-4}) -r 1 -m $OUT --eval --port $PORT --data_device cpu \
  --iterations $IT --test_iterations $((IT/2)) $IT --save_iterations $IT --checkpoint_iterations $IT 2>&1 \
  | tee $OUT/train_raw.log | tr '\r' '\n' | grep -v -E "^\s*$|Reading camera" | awk '/it\/s|s\/it/{l=$0; next} {if(l!=""){print l; l=""} print} END{if(l!="")print l}' | tail -40
echo "== train exit=${PIPESTATUS[0]} wall=$(( $(date +%s)-t0 ))s"; cat $OUT/eval_log.jsonl
t0=$(date +%s)
echo "== render test views + TSDF mesh"
timeout 240 python render.py -m $OUT -s $DS --skip_train ${MESH_ARGS:---voxel_size 0.04 --sdf_trunc 0.16 --depth_trunc 8} 2>&1 | tr '\r' '\n' | grep -v -E "^\s*$|Reading camera|it/s|s/it" | tail -25
echo "== render exit=${PIPESTATUS[0]} wall=$(( $(date +%s)-t0 ))s"
echo "== metrics.py (SSIM/PSNR/LPIPS on the rendered test views)"
timeout 120 python metrics.py -m $OUT 2>&1 | tr '\r' '\n' | grep -v -E "^\s*$|it/s|s/it" | tail -8
python /scratch/htc/skhawari/medtech_or/methods/2dgs/ply_2dgs_to_3dgs.py $OUT/point_cloud/iteration_$IT/point_cloud.ply $OUT/point_cloud/iteration_$IT/point_cloud_3dgs.ply
ls -la $OUT $OUT/point_cloud/iteration_$IT $OUT/train/ours_$IT 2>/dev/null
