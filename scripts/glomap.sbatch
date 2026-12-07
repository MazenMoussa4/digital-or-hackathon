#!/bin/bash
#SBATCH -J or_glomap
#SBATCH -p small
#SBATCH -c 96
#SBATCH --mem=300G
#SBATCH -t 10:00:00
#SBATCH -o /scratch/htc/skhawari/medtech_or/logs/glomap_%j.log
# Global SfM (GLOMAP 1.1.0) on a PRIVATE in-memory copy of the matched database.
# (A first attempt on the shared file hung for 5 h on a file lock while the incremental mapper had it open.)
# CPU only: the packaged Ceres has no CUDA, so the GPU flags are off.
set -euo pipefail
export PATH=/scratch/htc/skhawari/envs/medtech/colmap_gpu/bin:$PATH
DS=/scratch/htc/skhawari/medtech_or/or_dataset_v1; CW=$DS/colmap
L=/dev/shm/or_glomap_$SLURM_JOB_ID; mkdir -p $L; trap "rm -rf $L" EXIT
stamp(){ echo "[$(date +%F\ %T)] $*"; }
stamp "copying database to $L"
cp $CW/backup/database_matched.db $L/database.db
/scratch/htc/skhawari/envs/medtech/tools/bin/python /scratch/htc/skhawari/medtech_or/scripts/fix_priors.py $L/database.db | tail -3
/scratch/htc/skhawari/envs/medtech/tools/bin/python -c "
import sqlite3; c=sqlite3.connect('$L/database.db'); c.execute('pragma journal_mode=DELETE')
print('pairs', c.execute('select count(*) from matches').fetchone()[0], '| verified', c.execute('select count(*) from two_view_geometries where rows>=15').fetchone()[0], '| images', c.execute('select count(*) from images').fetchone()[0])"
rm -rf $CW/sparse_glomap; mkdir -p $CW/sparse_glomap
stamp "glomap mapper"
glomap mapper --database_path $L/database.db --image_path $DS/images --output_path $CW/sparse_glomap --log_to_stderr 1 \
  --GlobalPositioning.use_gpu 0 --BundleAdjustment.use_gpu 0 2>&1 | grep -v "Loading Images" > $CW/log_glomap.txt
for m in $CW/sparse_glomap/*/; do stamp "model $m"; colmap model_analyzer --path $m 2>&1 | grep -E "Cameras|Images|Registered|Points|Observations|Mean" || true; done
touch $CW/.glomap_done
stamp done
