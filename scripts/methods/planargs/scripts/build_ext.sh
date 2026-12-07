#!/bin/bash
# Build the CUDA/C++ extensions of PlanarGS (run on a CPU node: srun -p small -c 16 --mem=32G -t 60 bash build_ext.sh)
set -x
source /scratch/htc/skhawari/medtech_or/methods/planargs/scripts/env.sh
export CC=$PGS_ENV/bin/x86_64-conda-linux-gnu-gcc CXX=$PGS_ENV/bin/x86_64-conda-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"
export FORCE_CUDA=1 AM_I_DOCKER=1 BUILD_WITH_CUDA=1 MAX_JOBS=16
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
cd $PGS_SRC
python -m pip install --no-deps --no-build-isolation submodules/diff-plane-rasterization 2>&1 | tail -5
python -m pip install --no-deps --no-build-isolation -e submodules/simple-knn 2>&1 | tail -5
python -m pip install --no-deps --no-build-isolation -e submodules/groundedsam/segment_anything 2>&1 | tail -3
python -m pip install --no-deps --no-build-isolation -e submodules/groundedsam/GroundingDINO 2>&1 | tail -5
python -m pip install --no-deps --no-build-isolation -e submodules/pytorch3d 2>&1 | tail -5
python - <<'PY'
import torch, importlib
for m in ["diff_plane_rasterization", "simple_knn._C", "segment_anything", "groundingdino", "groundingdino._C", "pytorch3d", "pytorch3d._C"]:
    try:
        importlib.import_module(m); print("OK  ", m)
    except Exception as e:
        print("FAIL", m, repr(e)[:300])
PY
echo BUILD_DONE
