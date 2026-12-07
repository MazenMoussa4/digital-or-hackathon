#!/bin/bash
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 15
#SBATCH -J pgs_smoke
#SBATCH -o /scratch/htc/skhawari/medtech_or/methods/planargs/logs/smoke_%j.log
# PlanarGS smoke test: GPU sanity -> DUSt3R geometric priors -> LP3 planar priors -> 1000-iteration training -> render/TSDF mesh -> metrics.
# Stages are resumable: a finished stage leaves <stage>.done in $RUN and is skipped when the job is submitted again.
source /scratch/htc/skhawari/medtech_or/methods/planargs/scripts/env.sh
DS=${DS:-$PGS_WORK/smoke/data}
RUN=${RUN:-$PGS_WORK/smoke/run}
OUT=$RUN/model
mkdir -p $RUN
cd $PGS_SRC
echo "host $(hostname)  job $SLURM_JOB_ID  $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > $RUN/gpumem_$SLURM_JOB_ID.txt &
SMI=$!
peak() { echo "peak GPU memory so far (nvidia-smi, MiB): $(sort -n $RUN/gpumem_$SLURM_JOB_ID.txt | tail -1)"; : > $RUN/gpumem_$SLURM_JOB_ID.txt; }
stage() {  # stage <name> <command...>
  local n=$1; shift
  if [ -e $RUN/$n.done ]; then echo "=== $n: already done, skipped"; return 0; fi
  echo "=== $n: $*"; local t0=$(date +%s)
  "$@"; local rc=$?
  echo "=== $n: exit $rc, $(( $(date +%s) - t0 )) s"; peak
  [ $rc -eq 0 ] && touch $RUN/$n.done
  return $rc
}

stage sanity python $PGS_WORK/scripts/gpu_sanity.py || exit 1
stage geomprior_model python run_geomprior.py -s $DS --group_size ${GROUP:-40} --ckpt_mv $CKPT_MV --skip_align || exit 1
stage geomprior_align python run_geomprior.py -s $DS --group_size ${GROUP:-40} --ckpt_mv $CKPT_MV --skip_model --vis || exit 1
stage lp3 python run_lp3.py -s $DS -t "wall. floor. door. screen. window. ceiling. table" --ckpt_det $CKPT_DET --ckpt_seg $CKPT_SEG --vis || exit 1
# compressed schedule so that every loss term (depth prior, planar, prior normal, normal consistency) runs within 1000 iterations
stage train python train.py -s $DS -m $OUT -r 1 --eval --iterations 1000 \
      --dnloss_iteration 300 --priordepth_iteration 300 --planar_iteration 500 --priornormal_iteration 700 \
      --test_iterations 500 1000 --save_iterations 1000 --checkpoint_iterations 1000 || exit 1
stage render python render.py -m $OUT --iteration 1000 --voxel_size 0.02 --max_depth 10.0 || exit 1
stage metrics python metrics.py -m $OUT || exit 1
kill $SMI
echo "ALL STAGES DONE $(date)"
