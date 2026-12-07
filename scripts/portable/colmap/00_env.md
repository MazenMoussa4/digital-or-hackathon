# Environment for GPU-accelerated COLMAP and GLOMAP

The database was written by COLMAP 3.11.1. Use the same version (newer versions change the database schema and were not tested).

    # conda or mamba (miniforge), Linux x86-64, NVIDIA driver for CUDA 12
    mamba create -n colmap_gpu -c conda-forge "colmap=3.11.1=cuda*" "glomap=*=cuda*"
    mamba create -n or_tools  -c conda-forge python=3.11 "pycolmap=3.11.1" numpy scipy opencv matplotlib
    conda activate colmap_gpu
    colmap -h | head -3          # must print "COLMAP 3.11.1 ... with CUDA"

What the GPU is used for in these packages:

| Step | GPU in the conda-forge build | Note |
|---|---|---|
| SIFT matching | yes | about 30 times faster than CPU on this dataset; already complete in the database |
| SIFT extraction | yes, but not with affine shape + domain size pooling | the stored features use both, so they were extracted on CPU; already complete |
| Bundle adjustment (COLMAP `--Mapper.ba_use_gpu`, GLOMAP `--BundleAdjustment.use_gpu`, `--GlobalPositioning.use_gpu`) | no | needs Ceres Solver built with CUDA and cuDSS; the conda-forge Ceres is CPU only, the flags then fall back to CPU |

For GPU bundle adjustment build from source: Ceres Solver >= 2.2 with `-DUSE_CUDA=ON` and cuDSS installed, then COLMAP 3.11.1
and GLOMAP against that Ceres. Expect one to two hours of build work. Without it, mapping runs on CPU cores (use 32 or more).
