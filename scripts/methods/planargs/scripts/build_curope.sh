#!/bin/bash
# Build DUSt3R/CroCo's optional RoPE CUDA kernel (curope) for sm_80/86/90; without it DUSt3R falls back to a slower PyTorch RoPE.
source /scratch/htc/skhawari/medtech_or/methods/planargs/scripts/env.sh
export CC=$PGS_ENV/bin/x86_64-conda-linux-gnu-gcc CXX=$PGS_ENV/bin/x86_64-conda-linux-gnu-g++
export NVCC_PREPEND_FLAGS="-ccbin $CXX" TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0" MAX_JOBS=8
cd $PGS_SRC/submodules/dust3r/croco/models/curope
python setup.py build_ext --inplace 2>&1 | tail -15
ls -la *.so && cuobjdump --list-elf *.so | grep -oE "sm_[0-9]+" | sort -u | tr '\n' ' '
echo; echo CUROPE_DONE
