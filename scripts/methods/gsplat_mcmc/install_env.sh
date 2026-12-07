#!/bin/bash
# Creates the isolated gsplat (v1.5.3) + MCMC trainer environment. Run on the login node (needs internet).
set -ex
ENV=/scratch/htc/skhawari/envs/medtech/gsplat_mcmc
SRC=/scratch/htc/skhawari/envs/medtech/src/gsplat
export CONDA_PKGS_DIRS=/scratch/htc/skhawari/envs/medtech/conda_pkgs
export PIP_CACHE_DIR=/scratch/htc/skhawari/envs/medtech/pip_cache
export TMPDIR=/scratch/htc/skhawari/envs/medtech/tmp_build; mkdir -p $TMPDIR
MAMBA=/home/htc/skhawari/miniforge3/bin/mamba
if [ ! -x $ENV/bin/python ]; then
  $MAMBA create -y -p $ENV -c nvidia/label/cuda-11.8.0 -c conda-forge python=3.10 cuda-toolkit=11.8 gxx_linux-64=11 gcc_linux-64=11 ninja cmake git
fi
export PATH=$ENV/bin:$PATH
export CUDA_HOME=$ENV CC=$ENV/bin/x86_64-conda-linux-gnu-gcc CXX=$ENV/bin/x86_64-conda-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"
PIP="$ENV/bin/python -m pip"
$PIP install --upgrade pip wheel "setuptools==69.5.1"
$PIP install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
$PIP install "numpy<2.0.0"
# gsplat itself: build the CUDA extension at install time from the checked-out tag (editable -> examples and lib share one tree)
cd $SRC
MAX_JOBS=16 $PIP install -v --no-build-isolation -e . 2>&1 | tail -40
# example dependencies (requirements.txt of v1.5.3)
$PIP install --no-build-isolation -r examples/requirements.txt
# (plyfile is NOT installed here: plyfile>=1.1 pulls numpy 2, the examples need numpy<2)
$PIP list
