cd /scratch/htc/skhawari/medtech_or/scripts
ENV=/scratch/htc/skhawari/envs/medtech/gsplat_mcmc
for n in only_below_floor only_invisible only_outside no_below_floor_rule; do
  srun --jobid=6915673 --overlap -n1 -c4 --mem=24G bash -c "PATH=$ENV/bin:\$PATH:/usr/sbin CUDA_HOME=$ENV TORCH_HOME=/scratch/htc/skhawari/envs/medtech/torch_home $ENV/bin/python render_eval.py ../work/clean_ablation/$n.ply ../or_dataset_v1/train_2mp ../work/clean_ablation/eval_$n '2dgs $n'" > ../work/clean_ablation/eval_$n.log 2>&1
  echo "$n $(python3 -c "import json; d=json.load(open('../work/clean_ablation/eval_$n/metrics.json')); print(round(d['psnr'],3), round(d['ssim'],4), round(d['lpips'],4))" 2>&1 | tail -1)"
done
echo ABLATION_DONE
