#!/bin/bash
# gsplat MCMC smoke test (run inside a GPU allocation). usage: [MODE=main|extras] smoke.sh [steps]
ENV=/scratch/htc/skhawari/envs/medtech/gsplat_mcmc
SRC=/scratch/htc/skhawari/envs/medtech/src/gsplat
DS=${DS:-/scratch/htc/skhawari/medtech_or/work/smoke_ds}
OUT=${OUT:-/scratch/htc/skhawari/medtech_or/methods/gsplat_mcmc/smoke_out}
STEPS=${1:-1000}
export PATH=$ENV/bin:$PATH:/usr/sbin CUDA_HOME=$ENV
export TORCH_HOME=/scratch/htc/skhawari/envs/medtech/torch_home MPLCONFIGDIR=/scratch/htc/skhawari/envs/medtech/tmp_build/mpl
TESTLIST=$DS/sparse/0/test.txt
[ -f $TESTLIST ] || TESTLIST=/scratch/htc/skhawari/medtech_or/methods/smoke_test_list.txt
mkdir -p $OUT; cd $SRC/examples
[ "${MODE:-main}" = main ] && python - <<'PY'
import torch, gsplat, torchvision, numpy
from gsplat.cuda._backend import _C
print("python ok | torch", torch.__version__, "cuda", torch.version.cuda, "| gsplat", gsplat.__version__, "| numpy", numpy.__version__)
print("gpu:", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0), "| csrc backend:", _C is not None)
import fused_ssim, fused_bilagrid, pycolmap, nerfview, viser, torchmetrics
print("fused_ssim, fused_bilagrid, pycolmap, nerfview, viser, torchmetrics", torchmetrics.__version__, "ok")
PY
run() {  # name, steps, extra args
  local name=$1 steps=$2; shift 2
  echo "== $name ($steps steps): $*"
  local t0=$(date +%s)
  timeout ${TMO:-330} python simple_trainer.py mcmc --data-dir $DS --data-factor ${FACTOR:-4} --result-dir $OUT/$name \
    --disable-viewer --disable-video --no-normalize-world-space --test-list $TESTLIST \
    --max-steps $steps --eval-steps $((steps/2)) $steps --save-steps $steps --save-ply --ply-steps $steps \
    --strategy.cap-max 300000 --lpips-net vgg "$@" 2>&1 | tee $OUT/${name}_raw.log | tr '\r' '\n' | grep -v -E "^\s*$" | awk '/it\/s|s\/it/{l=$0; next} {if(l!=""){print l; l=""} print} END{if(l!="")print l}' | tail -40
  echo "== $name exit=${PIPESTATUS[0]} wall=$(( $(date +%s)-t0 ))s"
  cat $OUT/$name/stats/*.json 2>/dev/null; echo; ls -la $OUT/$name/ply $OUT/$name/ckpts 2>/dev/null
}
if [ "${MODE:-main}" = main ]; then
  run mcmc $STEPS
else  # short checks that the optional paths run in this build
  run mcmc_3dgut 300 --with-ut --with-eval3d
  run mcmc_bilagrid 300 --use-bilateral-grid
  run mcmc_appopt 300 --app-opt
fi
