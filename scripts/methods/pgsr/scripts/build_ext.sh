#!/bin/bash
# Build the CUDA extensions of PGSR (CPU node: srun -p small -c 16 --mem=32G -t 60 bash build_ext.sh)
set -x
ENV=/scratch/htc/skhawari/envs/medtech/pgsr; SRC=/scratch/htc/skhawari/envs/medtech/src/pgsr
export PATH=$ENV/bin:$PATH CUDA_HOME=$ENV LD_LIBRARY_PATH=$ENV/lib PYTHONNOUSERSITE=1
export CC=$ENV/bin/x86_64-conda-linux-gnu-gcc CXX=$ENV/bin/x86_64-conda-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0" FORCE_CUDA=1 MAX_JOBS=16 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
cd $SRC
python -m pip install --no-deps --no-build-isolation submodules/diff-plane-rasterization 2>&1 | tail -4
python -m pip install --no-deps --no-build-isolation submodules/simple-knn 2>&1 | tail -4
# pytorch3d (only pytorch3d.transforms.quaternion_to_matrix is used): editable install of the source tree already compiled for the planargs env (same python/torch)
python -m pip install --no-deps --no-build-isolation -e /scratch/htc/skhawari/envs/medtech/src/planargs/submodules/pytorch3d 2>&1 | tail -4
python -c "
import importlib
for m in ['diff_plane_rasterization', 'simple_knn._C', 'pytorch3d.transforms', 'open3d', 'lpips']:
    try: importlib.import_module(m); print('OK  ', m)
    except Exception as e: print('FAIL', m, repr(e)[:300])
"
echo BUILD_DONE
