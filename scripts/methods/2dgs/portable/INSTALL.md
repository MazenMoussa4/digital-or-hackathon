# 2D Gaussian Splatting: portable training package

Code: https://github.com/hbb1/2d-gaussian-splatting at commit `f3e3b9fa67bbd1c75e05167ff37391d8dab2a678`, with the
submodules `submodules/diff-surfel-rasterization` (https://github.com/hbb1/diff-surfel-rasterization, commit
`e0ed0207b3e0669960cfad70852200a4a5847f61`) and `submodules/simple-knn` (https://gitlab.inria.fr/bkerbl/simple-knn,
commit `f155ec04131cb579f53443a06879d37115f4612f`), plus the patch `local_changes.diff` in this folder.

Licence: the "Gaussian-Splatting License" of Inria and MPII (`LICENSE.md` in the repository and in both submodules):
free for non-commercial research and evaluation only; commercial use needs a separate agreement with the licensors.

Versions used and tested: Python 3.10, torch 2.1.2+cu118, torchvision 0.16.2+cu118, CUDA toolkit 11.8 with gcc/g++ 11
for building the two CUDA extensions, numpy 1.26.4, open3d 0.18.0, plyfile 1.1.3, lpips 0.1.4, opencv-python-headless
4.11, scikit-image 0.25.2, trimesh 4.3.2, mediapy 1.1.2, setuptools 69.5.1. Tested GPU: A100 (sm_80).
(The environment on the original cluster was built in an earlier session; the commands below are reconstructed from its
install logs and package list and were not re-run as a whole.)

## Files here

- `train.sh`             full training, evaluation, best checkpoint, early stopping, export, mesh (see its header)
- `ply_2dgs_to_3dgs.py`  native 2DGS PLY (two scales) -> PLY in the Inria 3DGS layout (third, very small scale)
- `mesh_subset.py`       TSDF mesh from a subset of the training views (render.py of the repository fuses all views)
- `local_changes.diff`   patch against the commit above
- `config.txt`           all hyper-parameters of the run, one per line

## Install (generic Linux + NVIDIA GPU, conda or mamba)

```bash
git clone --recursive https://github.com/hbb1/2d-gaussian-splatting.git
cd 2d-gaussian-splatting
git checkout f3e3b9fa67bbd1c75e05167ff37391d8dab2a678
git submodule update --init --recursive
git apply /path/to/portable/local_changes.diff   # touches train.py, scene/, utils/camera_utils.py, utils/mesh_utils.py

conda create -y -n gs2d -c nvidia/label/cuda-11.8.0 -c conda-forge \
      python=3.10 cuda-toolkit=11.8 gxx_linux-64=11 gcc_linux-64=11 ninja cmake git
conda activate gs2d
export CUDA_HOME=$CONDA_PREFIX
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"         # compute capabilities of the GPUs you will run on

python -m pip install --upgrade pip wheel "setuptools==69.5.1"
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install "numpy==1.26.4" open3d==0.18.0 mediapy==1.1.2 lpips==0.1.4 scikit-image trimesh==4.3.2 \
      "plyfile==1.1.3" opencv-python-headless tqdm
python -m pip install --no-build-isolation submodules/diff-surfel-rasterization submodules/simple-knn
python -m pip install "numpy==1.26.4" && python -m pip check
```

Do not use the repository's `environment.yml` unchanged: it pins Python 3.8 / torch 2.0.0 with an unspecified CUDA and
ffmpeg from the defaults channel.

Check on the GPU machine:

```bash
python -c "import torch, diff_surfel_rasterization, simple_knn._C, open3d; print(torch.__version__, torch.cuda.get_device_name(0))"
```

## Train

```bash
conda activate gs2d
REPO_DIR=/path/to/2d-gaussian-splatting bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>
# short functional test (a few minutes):
MAX_STEPS=1000 EVAL_EVERY=500 SAVE_EVERY=500 REPO_DIR=/path/to/2d-gaussian-splatting bash train.sh <DATASET_DIR>/train_2mp /tmp/2dgs_test
```

Result: `<OUT_DIR>/export/model.ply` (3DGS-layout PLY, dataset coordinates), `export/native/` (native 2DGS model
directory, checkpoint, mesh), `train_metrics.json`, `train.log`.

## Pitfalls

- The two submodules are old `setup.py` CUDA extensions: they need nvcc, gcc 11 (not newer than the CUDA toolkit
  supports), `CUDA_HOME`, `setuptools==69.5.1` (newer releases lack `pkg_resources`) and `TORCH_CUDA_ARCH_LIST`
  covering the target GPU; a build made without the right architecture fails at run time with "no kernel image".
- RAM: every image is held as a float32 CPU tensor (12 bytes per pixel, about 25 MB per 2 MP image): about 60 GB for
  2,400 images. `--data_device cpu` (used by `train.sh`) keeps them off the GPU.
- The number of surfels has no cap; it is set by the densification (until half of the iterations).
- Cameras must be PINHOLE or SIMPLE_PINHOLE with the principal point at the image centre: the loader uses the field of
  view only and ignores cx, cy.
- The first evaluation downloads VGG16 weights (torchvision, about 530 MB) and the small LPIPS linear weights
  (`vgg.pth` from the PerceptualSimilarity repository on GitHub) into `$TORCH_HOME` or `~/.cache/torch`. Without
  internet, copy `hub/checkpoints/vgg16-397923af.pth` and `hub/checkpoints/vgg.pth` there beforehand.
- The unpatched loader drops sub-folders of image names, writes `sparse/0/points3D.ply` into the dataset and uses every
  8th image for testing; the patch fixes all three.
- The native PLY has two scales per surfel and is not read by standard 3DGS viewers; use `export/model.ply`.
  3DGS viewers show 2DGS surfels with small differences (different projection of flat primitives).

## What the patch adds

Image names with sub-folders, `sparse/0/test.txt` as validation list, per-image masks from `masks/` (excluded from
colour, normal and distortion losses and from TSDF fusion), initial point cloud written to the model directory instead
of the dataset, SSIM and LPIPS(VGG) at every evaluation, `train_metrics.json`, best checkpoint in `best/`,
`--early_stop_min_delta` / `--early_stop_after`, parallel image loading (`GS2D_LOAD_THREADS`).
