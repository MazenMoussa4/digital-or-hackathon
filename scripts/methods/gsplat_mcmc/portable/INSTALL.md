# gsplat + MCMC densification: portable training package

Code: https://github.com/nerfstudio-project/gsplat, release tag `v1.5.3` = commit
`937e29912570c372bed6747a5c9bf85fed877bae` (library and `examples/` from the same checkout), plus the small patch
`local_changes.diff` in this folder. Licence of gsplat: Apache-2.0. The trainer is `examples/simple_trainer.py mcmc`.

Versions used and tested: Python 3.10, torch 2.4.1+cu118, torchvision 0.19.1+cu118, CUDA toolkit 11.8 (nvcc 11.8.89)
with gcc/g++ 11.4 for building, numpy 1.26.4, torchmetrics 1.9.0, tyro 1.0.17, fused-ssim / fused-bilagrid / pycolmap
(rmbrualla) / nerfview at the commits pinned in `examples/requirements.txt` of v1.5.3. Tested GPUs: A100 (sm_80).
NVIDIA driver 525 or newer is enough for the cu118 wheels.

## Files here

- `train.sh`            full training, evaluation, best checkpoint, early stopping, export (see its header)
- `ckpt_to_ply.py`      gsplat checkpoint -> PLY in the exact Inria 3DGS property layout
- `local_changes.diff`  patch against the commit above (test list, per-image masks, best checkpoint, early stopping)
- `config.txt`          all hyper-parameters of the run, one per line

## Install (generic Linux + NVIDIA GPU, conda or mamba)

```bash
git clone --recursive https://github.com/nerfstudio-project/gsplat.git
cd gsplat
git checkout 937e29912570c372bed6747a5c9bf85fed877bae
git submodule update --init --recursive          # glm headers are needed for the CUDA build
git apply /path/to/portable/local_changes.diff   # touches only examples/simple_trainer.py and examples/datasets/colmap.py

conda create -y -n gsplat_mcmc -c nvidia/label/cuda-11.8.0 -c conda-forge \
      python=3.10 cuda-toolkit=11.8 gxx_linux-64=11 gcc_linux-64=11 ninja cmake git
conda activate gsplat_mcmc
export CUDA_HOME=$CONDA_PREFIX
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"         # compute capabilities of the GPUs you will run on (A100; A40/RTX30; H100/H200)

python -m pip install --upgrade pip wheel "setuptools==69.5.1"
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install "numpy<2.0.0"
MAX_JOBS=16 python -m pip install -v --no-build-isolation -e .        # builds gsplat/csrc.so, about 5 to 10 minutes
python -m pip install --no-build-isolation -r examples/requirements.txt
python -m pip install "numpy==1.26.4"                                  # make sure nothing pulled numpy 2
python -m pip check
```

Check on the GPU machine:

```bash
python -c "import torch, gsplat; from gsplat.cuda._backend import _C; import fused_ssim; \
print(torch.__version__, torch.cuda.get_device_name(0), gsplat.__version__, _C is not None)"
```

## Train

```bash
conda activate gsplat_mcmc
REPO_DIR=/path/to/gsplat bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>
# short functional test (about 2 minutes):
MAX_STEPS=1000 EVAL_EVERY=500 SAVE_EVERY=500 REPO_DIR=/path/to/gsplat bash train.sh <DATASET_DIR>/train_2mp /tmp/gsplat_test
```

Result: `<OUT_DIR>/export/model.ply` (standard 3DGS PLY, dataset coordinates), `train_metrics.json`, `train.log`.

## Pitfalls met during the original installation

- `pip install gsplat` from PyPI compiles its CUDA code at first import and then needs nvcc at run time. Building from
  the checkout at install time (the `-e .` line above) avoids that; it needs nvcc, a C++17 compiler and `CUDA_HOME`.
- `fused-ssim` and `fused-bilagrid` (in `examples/requirements.txt`) are CUDA extensions built by pip: they need nvcc
  and `--no-build-isolation` so that the build sees the installed torch.
- Keep numpy below 2: the pure-Python pycolmap fork used by the examples needs it. Other packages can pull numpy 2
  silently (`plyfile>=1.1` did); re-pin with the last pip line. `ckpt_to_ply.py` needs only numpy and torch.
- `setuptools==69.5.1`: newer versions dropped `pkg_resources`, which older `setup.py` builds import.
- If the machine has its own CUDA toolkit (11.8 or 12.x with nvcc), the conda `cuda-toolkit` and compiler packages can
  be left out and a matching torch wheel (cu121/cu124) used instead; that variant was not tested here.
- The first evaluation downloads VGG16 weights for LPIPS through torchvision (about 530 MB, into `$TORCH_HOME` or
  `~/.cache/torch`). Without internet, copy `hub/checkpoints/vgg16-397923af.pth` there beforehand.
- Mixed image sizes work only with batch size 1 (the default). Images must be PNG files in `images/`; with
  `--data-factor` above 1 and JPG input the loader writes a resized copy next to the dataset (not used by `train.sh`).
- `simple_trainer.py` cannot resume a training from a checkpoint (`--ckpt` only evaluates).

## What the patch adds

`--test-list FILE` (explicit validation list instead of every 8th image), per-image masks from `masks/` (masked pixels
are zeroed in render and target, so they give no loss), `--no-eval-save-images`, a validation history
(`train_metrics.json`), `ckpts/ckpt_best_rank0.pt` at the best validation PSNR, and `--early-stop-min-delta` /
`--early-stop-after`.
