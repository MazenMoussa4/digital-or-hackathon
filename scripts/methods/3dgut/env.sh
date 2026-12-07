# Source this file to use the 3DGUT (3dgrut) environment; works on login and compute nodes (no conda activate needed).
export GUT3D_ENV=/scratch/htc/skhawari/envs/medtech/gut3d
export GUT3D_SRC=/scratch/htc/skhawari/envs/medtech/src/3dgrut
export GUT3D_CACHE=/scratch/htc/skhawari/envs/medtech/gut3d_cache
export PATH=$GUT3D_ENV/bin:$PATH:/usr/sbin
# build settings for the run-time JIT plugins (lib3dgut_cc, lib_mcmc_cc) and for pip builds of CUDA extensions
export CUDA_HOME=$GUT3D_ENV
export CC=$GUT3D_ENV/bin/x86_64-conda-linux-gnu-gcc
export CXX=$GUT3D_ENV/bin/x86_64-conda-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"          # A100, A40, H200
export TORCH_EXTENSIONS_DIR=$GUT3D_CACHE/torch_extensions   # JIT build cache (default would be ~/.cache)
export TORCH_HOME=$GUT3D_CACHE/torch_home                   # VGG16 weights for LPIPS
export MPLCONFIGDIR=$GUT3D_CACHE/mpl
export WANDB_MODE=disabled
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
