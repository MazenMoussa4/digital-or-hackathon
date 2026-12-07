#!/bin/bash
#SBATCH -J gut3d_runfull_test
#SBATCH -p small
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 15
#SBATCH -o /scratch/htc/skhawari/medtech_or/methods/3dgut/logs/runfull_test_%j.log
# Test of run_full.sh on the small 2 MP set: A = the contract call (1000 steps), B = early stop + export from an older best checkpoint.
M=/scratch/htc/skhawari/medtech_or/methods/3dgut
DS=/scratch/htc/skhawari/medtech_or/work/smoke_root2/train_2mp
T=$M/smoke/runfull_$SLURM_JOB_ID
mkdir -p $T; T0=$SECONDS
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > $T/gpumem.txt &
MON=$!
echo "##### A: MAX_STEPS=1000 EVAL_EVERY=500 SAVE_EVERY=500"
MAX_STEPS=1000 EVAL_EVERY=500 SAVE_EVERY=500 timeout 480 bash $M/run_full.sh $DS $T/A > $T/A.out 2>&1; echo "A exit code $? ($((SECONDS-T0)) s), peak GPU MiB $(sort -n $T/gpumem.txt | tail -1)"
grep -a "\[eval\]\|\[export\]\|iteration_speed\|it/s  \|^==\|Error\|Traceback" $T/A.out | cut -c1-400
grep -a -A4 "Training Statistics" $T/A.out | tail -2
echo "##### B: early stop (EARLY_STOP_AFTER=300, MIN_DELTA=100 dB) and export of an older best (test hook)"
MAX_STEPS=1000 EVAL_EVERY=200 SAVE_EVERY=500 EARLY_STOP_AFTER=300 EARLY_STOP_MIN_DELTA=100 GUT3D_TEST_KEEP_FIRST_BEST=1 timeout 300 bash $M/run_full.sh $DS $T/B > $T/B.out 2>&1; echo "B exit code $? ($((SECONDS-T0)) s)"
grep -a "\[eval\]\|\[export\]\|^==\|Error\|Traceback" $T/B.out | cut -c1-400
kill $MON
source $M/env.sh; cd $GUT3D_SRC
echo "##### verify A"; python $M/verify_export.py $T/A $DS 2>&1 | grep -v Warn
echo "##### verify B"; GUT3D_TEST_KEEP_FIRST_BEST=1 python $M/verify_export.py $T/B $DS 2>&1 | grep -v Warn
find $T -maxdepth 5 -name "*.pt" -o -maxdepth 5 -name "*.ply" | sort; du -sh $T
echo "peak GPU memory (MiB): $(sort -n $T/gpumem.txt | tail -1); TEST DONE ($((SECONDS-T0)) s)"
