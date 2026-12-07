# PGSR for the operating-room dataset: installation on a generic Linux + NVIDIA machine

Method: PGSR, "Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction" (Chen et al., TVCG 2024).

- Repository: https://github.com/zju3dv/PGSR
- Commit used: `de24f1a38b350387e8d8fe381b2cd70c1ae946e7` (2024-12-25, branch `main`)
- Local patch: `local_changes.diff` in this folder (against that commit)

## Versions used

| component | version |
|---|---|
| Python | 3.10.22 |
| PyTorch / torchvision | 2.4.1+cu118 / 0.19.1+cu118 |
| CUDA toolkit for building | 11.8 (nvcc 11.8.89), gcc/g++ 11.4 |
| numpy | 1.26.4 (must stay below 2) |
| open3d | 0.20.0 |
| opencv-python | 4.11.0.86 |
| plyfile / lpips / trimesh / tensorboard | 1.1.3 / 0.1.4 / 5.2.2 / 2.22.0 |
| pytorch3d | 0.7.9 (only `pytorch3d.transforms.quaternion_to_matrix` is used) |
| setuptools | 69.5.1 |

The NVIDIA driver only has to be new enough for the CUDA 11.8 runtime that the PyTorch wheels bring along (any driver from
2023 on; tested with 580.x). torch 2.4.1+cu118 runs on Ampere (A40, A100, RTX 30xx), Ada (RTX 40xx, L40) and Hopper (H100, H200).
The upstream README asks for Python 3.8; 3.10 with torch 2.4.1 works and is what was tested.

## Steps

```bash
# 1. environment with a CUDA 11.8 compiler (the nvidia channel must come BEFORE conda-forge, see pitfalls)
conda create -y -n pgsr -c nvidia/label/cuda-11.8.0 -c conda-forge \
      python=3.10 cuda-toolkit=11.8 gxx_linux-64=11 gcc_linux-64=11 ninja cmake
conda activate pgsr

# 2. Python packages
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install "setuptools==69.5.1" "numpy<2" wheel open3d plyfile opencv-python lpips trimesh tensorboard tqdm iopath fvcore

# 3. PGSR at the tested commit, next to train.sh (or anywhere, then export REPO_DIR=<path>)
cd <this folder>
git clone https://github.com/zju3dv/PGSR.git PGSR
cd PGSR
git checkout de24f1a38b350387e8d8fe381b2cd70c1ae946e7
git apply ../local_changes.diff          # the patch; `git apply --check ../local_changes.diff` tests it first

# 4. CUDA extensions (need the conda compiler and toolkit of step 1)
export CUDA_HOME=$CONDA_PREFIX
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"      # Ampere, Ada/RTX30, Hopper; needed when building on a machine without a GPU
pip install --no-build-isolation submodules/diff-plane-rasterization
pip install --no-build-isolation submodules/simple-knn
FORCE_CUDA=1 pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable"
cd ..

# 5. weights for the LPIPS metric (the only pretrained weights PGSR uses; they are fetched automatically on first use
#    if the machine is online, otherwise copy these two files into $TORCH_HOME/hub/checkpoints/, default ~/.cache/torch)
#    https://download.pytorch.org/models/vgg16-397923af.pth                                            (528 MB)
#    https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth  (7 kB)

# 6. check
python -c "import torch, diff_plane_rasterization, simple_knn._C, pytorch3d.transforms, open3d; print(torch.__version__, torch.cuda.get_device_name(0))"
```

## Running

```bash
conda activate pgsr
bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>                                  # full run, 30,000 iterations at most
MAX_STEPS=1000 EVAL_EVERY=500 SAVE_EVERY=500 bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>   # short test of the whole path
python scripts/check_export.py <DATASET_DIR>/train_2mp <OUT_DIR>                 # PLY layout, coordinates, metrics
```

`train.sh` writes only below `<OUT_DIR>`; the dataset is linked, never modified. Outputs: `export/model.ply` (standard 3DGS
PLY, dataset coordinates, best validation PSNR), `export/native/` (checkpoint of the best step, TSDF mesh), `train_metrics.json`,
`train.log`. All hyper-parameters are listed in `config.txt`; the environment overrides are documented at the top of `train.sh`.

Resources: the images are held on the CPU as uint8 (about 6 MB per 2 MP image, 15 GB for 2,400 images); a GPU with 24 GB
should be enough for 2 MP images, 48 GB is safe (the Gaussian count is capped at 6 million by PGSR's `max_all_points`).

## Pitfalls met during the installation

- Channel order: with `-c conda-forge -c nvidia/label/cuda-11.8.0` conda silently installs a CUDA 13 compiler from conda-forge
  next to the 11.8 meta package (`nvcc --version` then reports 13.x and the headers are missing from `$CONDA_PREFIX/include`).
  The nvidia label has to be the first channel. Check with `nvcc --version` (must print 11.8).
- `setuptools` newer than 69.5.1 breaks the old `setup.py` builds of the rasteriser and simple-knn (`pkg_resources`).
- `numpy` 2 breaks open3d 0.20 / the compiled extensions: keep `numpy<2`.
- Building on a node without GPU: `CUDA_HOME`, `CC`/`CXX` and `TORCH_CUDA_ARCH_LIST` as above are required; without the arch
  list torch asks the (absent) GPU for its architecture. Compiling the rasteriser for three architectures takes about 5 minutes.
- `pip install pytorch3d` from PyPI does not give a usable build; install from source as above (about 5 to 10 minutes) or use
  a prebuilt wheel that matches python 3.10 / torch 2.4.1 / cu118.
- PGSR's loader expects `sparse/` (not `sparse/0/`), a flat image folder and a `split.json`; `scripts/prep_dataset.py` builds
  that layout from the dataset with symlinks, `train.sh` calls it.

## What the patch changes (all marked `[local patch]` in the source)

1. `scene/cameras.py`, `utils/camera_utils.py`: images are stored as uint8 (3 instead of 16 bytes per pixel) and decoded in
   threads; optional per-image loss masks `masks/<name>.png` (255 = use) are loaded.
2. `train.py`: masked pixels are excluded from the photometric, normal and multi-view losses; the NCC patch grid is normalised
   with the size of the neighbouring image (upstream uses the reference image's size, which is wrong for camera pairs of
   different resolution); validation PSNR/SSIM/LPIPS at every evaluation step written to `train_metrics.json`; checkpoint and
   PLY of the best validation PSNR; early stopping (`--early_stop_delta`).
3. `scene/gaussian_model.py`: the PLY is written without the per-point Python loop (identical file content).

## Licences

| item | licence | note |
|---|---|---|
| PGSR code (zju3dv/PGSR) | ZJU 3D Vision Group licence in `LICENSE.md`: educational, research and non-profit use only; modifications must be open-source and may not be used commercially; commercial use needs permission from the authors | applies to the patched code as well |
| `submodules/diff-plane-rasterization`, `submodules/simple-knn`, files with an Inria header | Gaussian-Splatting licence (Inria / MPII): non-commercial research and evaluation only | |
| PyTorch3D | BSD 3-Clause | |
| PyTorch, torchvision | BSD 3-Clause | |
| Open3D | MIT | |
| LPIPS weights `vgg.pth` (richzhang/PerceptualSimilarity) | BSD 2-Clause | evaluation metric only |
| torchvision VGG16 weights | torchvision is BSD 3-Clause; the weights were trained on ImageNet, whose terms restrict the data to non-commercial research | evaluation metric only |

PGSR needs no pretrained foundation model for training. The whole stack is restricted to non-commercial research use by the
PGSR and Inria licences; cite the PGSR and 3D Gaussian Splatting papers when publishing results.
