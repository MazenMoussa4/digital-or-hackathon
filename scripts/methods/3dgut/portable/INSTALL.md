# 3DGUT + MCMC (nv-tlabs/3dgrut): portable training package

This folder trains **3DGUT with MCMC densification** on the operating-room dataset and writes a standard 3DGS PLY.

| file | purpose |
| --- | --- |
| `INSTALL.md` | this file |
| `train.sh` | entry point: `bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>` |
| `train_gut3d.py` | driver used by `train.sh` (validation log, best checkpoint, early stopping, PLY export) |
| `local_changes.diff` | patch against the 3dgrut commit below (validation list, mask folder) |
| `config.txt`, `config_resolved.yaml` | the exact hyper-parameters |
| `ckpt_to_ply.py` | convert any native checkpoint to a PLY |
| `verify_export.py` | check the outputs of a run (PLY layout, coordinates, metrics file) |
| `prebuild_jit.py` | optional: compile the run-time plugins ahead of the first training |
| `requirements_frozen.txt` | package versions of the tested environment (reference) |

## 1. Versions that were tested

- Code: `https://github.com/nv-tlabs/3dgrut`, commit `dfd3d54c8c612003fb7948443edf7778f2bcd5ec` (6 Nov 2026, package version 2.0.0),
  submodules `thirdparty/tiny-cuda-nn` v2.0 (`3c7931c`) and `threedgrt_tracer/dependencies/optix-dev` v7.5.0 (`4bcbb37`).
- Python 3.11.18, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, CUDA toolkit 12.8 (nvcc 12.8.93) from conda,
  gcc/g++ 13.4 from conda-forge, slangc 2026.5.2, nvidia-ncore 19.9.3, ppisp 1.2.1, fused-ssim (commit `1272e21`),
  torchmetrics 1.8.2, numpy 2.4.6.
- Linux x86_64 (Debian 13), NVIDIA driver 580. Run on A100 80 GB and A40 48 GB. Code for sm_80/sm_86/sm_90 was built;
  an H200 (sm_90) was not run.
- CUDA 12.8 needs driver 570 or newer. For older drivers the repo also supports CUDA 12.4 (torch 2.6.0) and
  11.8 (torch 2.4.0), see `scripts/cuda_helper.sh` in the repo; those combinations were not tested here.

## 2. Installation

Needs internet, about 14 GB of disk for the environment, and conda/mamba plus `uv` (`pip install uv`). The repo's own
`install_env_uv.sh` was used as a guide but not run as is (it expects a named, activated conda env created by
`scripts/create_conda.sh`, calls `sudo apt-get` when the system gcc is too new, and installs GUI/playground extras).
These are the commands that were actually used, with site paths replaced by variables:

```bash
# 2.1 source at the tested commit, with submodules, plus the patch
git clone --recursive https://github.com/nv-tlabs/3dgrut.git
cd 3dgrut
git checkout dfd3d54c8c612003fb7948443edf7778f2bcd5ec
git submodule update --init --recursive
git apply /path/to/portable/local_changes.diff        # must apply without messages
cd ..

# 2.2 environment: python, CUDA toolkit (nvcc + headers), compilers
mamba create -y -n gut3d -c nvidia/label/cuda-12.8.1 -c conda-forge \
    python=3.11 cuda-toolkit cmake ninja gcc_linux-64=13 gxx_linux-64=13
conda activate gut3d

# 2.3 build settings (needed now for pip builds AND later at every training start, see 3.)
export CUDA_HOME=$CONDA_PREFIX
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
# only if you install on a machine without the GPU you will train on (e.g. a login node): list the target
# architectures, e.g. A100 = 8.0, A40/RTX 30xx = 8.6, RTX 40xx = 8.9, H100/H200 = 9.0
# export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"

# 2.4 python packages (torch from the cu128 index; nvidia-ncore must stay below 20, see pitfalls)
cd 3dgrut
printf "torch==2.8.0\nnvidia-ncore<20\n" > constraints.txt
export UV_CONSTRAINT=$PWD/constraints.txt
export UV_INDEX="pytorch=https://download.pytorch.org/whl/cu128"
uv pip install -e .
uv pip install --no-cache --no-build-isolation \
    "ppisp @ git+https://github.com/nv-tlabs/ppisp@v1.2.1" \
    "fused-ssim @ git+https://github.com/rahul-goel/fused-ssim@1272e21a282342e89537159e4bad508b19b34157"
cd ..

# 2.5 slang compiler (3dgrut calls `slangc` at every start)
wget https://github.com/shader-slang/slang/releases/download/v2026.5.2/slang-2026.5.2-linux-x86_64.tar.gz
mkdir -p $CONDA_PREFIX/opt/slang-2026.5.2
tar -xzf slang-2026.5.2-linux-x86_64.tar.gz -C $CONDA_PREFIX/opt/slang-2026.5.2
ln -sf ../opt/slang-2026.5.2/bin/slangc $CONDA_PREFIX/bin/slangc
slangc -version                                        # 2026.5.2

# 2.6 LPIPS weights (VGG16, 528 MB) are downloaded by torchvision at the first evaluation. For a machine that is
#     offline during training, fetch them once now (they go to $TORCH_HOME, default ~/.cache/torch):
python -c "from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as L; L(net_type='vgg', normalize=True)"

# 2.7 check
python -c "import torch, ppisp, ncore, threedgrut; from fused_ssim import fused_ssim; \
print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), ppisp.__version__, threedgrut.__version__)"
```

`fused-ssim` is required (the loss imports it). `ppisp` is only needed for `post_processing.method=ppisp` (off in
`train.sh`). Not installed and not needed for this training: the tiny-cuda-nn Python bindings (only for the repo's
NHT variant; the tiny-cuda-nn *headers* of the submodule are needed for the build), kaolin, polyscope, viser
(GUI / playground).

If you prefer plain pip, the equivalent is `pip install torch==2.8.0 torchvision==0.23.0 --index-url
https://download.pytorch.org/whl/cu128`, then `pip install -e . "nvidia-ncore<20"`, then the two git packages with
`--no-build-isolation`. This variant was not run here.

## 3. Run-time compilation (the main pitfall)

3dgrut compiles two CUDA plugins when a training starts for the first time (`lib3dgut_cc` for the renderer,
`lib_mcmc_cc` for the strategy; about 3 minutes on 16 cores) and caches them in `$TORCH_EXTENSIONS_DIR`
(default `~/.cache/torch_extensions`). So every shell that trains needs:

- `nvcc` and `slangc` on `PATH` (the activated env) and `CUDA_HOME` pointing at the toolkit. `train.sh` sets
  `CUDA_HOME` from the location of `nvcc`, and `CC`/`CXX` to the conda compilers, if they are not set.
- a host compiler that nvcc 12.8 accepts (gcc 14 or older; gcc 13 from conda was used). torch passes `$CC` to nvcc
  as `-ccbin`, so set `CC`/`CXX` whenever the system gcc is newer.
- no internet. Optional pre-build without waiting for the first training (also works without a GPU if
  `TORCH_CUDA_ARCH_LIST` is set; the final import then fails with `libcuda.so.1` missing, which is harmless):
  `cd 3dgrut && python /path/to/portable/prebuild_jit.py`

Details worth knowing:
- At every start `slangc` rewrites `threedgut_tracer/include/threedgutSlang.cuh` inside the checkout. Two trainings
  with *different* `render.*` settings must not start at the same moment from the same checkout.
- The cache key contains the compile flags, which contain render settings. Changing e.g. `render.splat.*` or the SH
  degree triggers a new 3-minute build; the settings of `train.sh` always give the same build.
- If `TORCH_CUDA_ARCH_LIST` is not set, the build targets the GPU that is visible at that moment. A cache built on
  one GPU type does not run on an older type; set the variable (or use a separate `TORCH_EXTENSIONS_DIR`) on mixed
  clusters.
- The first start on a node with a cold network file system cache took about 90 s before the first log line of the
  dataset loader; this is not a hang.

## 4. Other pitfalls that were hit

1. **nvidia-ncore 20 breaks the distorted-camera loader.** `pyproject.toml` asks for `nvidia-ncore>=19.0.0`; version
   20.0.0 (26 Nov 2026, after the tested commit) removed `ncore.sensors.CameraModel.from_parameters`, which the COLMAP
   loader calls for SIMPLE_RADIAL / RADIAL / OPENCV / FULL_OPENCV / OPENCV_FISHEYE cameras (PINHOLE is not affected).
   Symptom: `AttributeError: type object 'CameraModel' has no attribute 'from_parameters'`. Fix: `nvidia-ncore<20`.
2. **Validation crashes for mixed image sizes.** The trainer stacks a few validation images for tensorboard
   (`writer.log_image_views`), which raises `RuntimeError: stack expects each tensor to be equal size` when the
   cameras have different resolutions. Fix: override `writer.log_image_views=[]` (done by `train_gut3d.py`).
3. **Image names containing the image folder name.** If the COLMAP name of the image the loader inspects for a camera
   contains the string `images` (or `images_<N>` with `dataset.downsample_factor=N`), the loader reduces it to its
   basename and does not find the file. `train_gut3d.py` stops with a clear message in that case; rename the folder.
4. **Compute nodes without internet / with another home directory:** put `TORCH_EXTENSIONS_DIR` and `TORCH_HOME` on a
   file system the training node sees, and pre-download the LPIPS weights (2.6).
5. All images of one COLMAP camera must have the same resolution (ray tables are cached per camera, on the GPU:
   32 bytes per pixel and camera). A model with one camera per image at full resolution would need a lot of GPU memory.
6. The repo reads the model only from `<dataset>/sparse/0` and uses **every** image in it: train = all images not in
   the validation list. Images that must not be trained on have to be absent from that model.
7. Slow start is normal for the MCMC config: Gaussians start tiny (0.1 x neighbour distance); validation PSNR was
   8.1 dB at step 500 and 13.8 dB at step 1000 in the 2 MP test. Do not judge a run by its first 1000 steps.

## 5. The patch (`local_changes.diff`)

Three files, 47 added lines, default behaviour unchanged:
- `dataset.val_list=<file>`: text file with the validation image names (one per line, as in COLMAP, relative paths
  are relative to the dataset; extension ignored). Replaces "every 8th image" (`dataset.test_split_interval`).
- `dataset.mask_dir=<folder>`: masks at `<mask_dir>/<image name>.png` (255 = use, 0 = excluded from the loss) instead
  of the repo's `<image>_mask.png` next to each image. Images without a mask file are used completely. A mask whose
  resolution differs from the image is resized (nearest neighbour).
Apply with `git apply local_changes.diff` in the checkout of the commit above (checked: applies cleanly).

## 6. Training

```bash
conda activate gut3d
export REPO_DIR=/path/to/3dgrut            # default: ./3dgrut, then <this folder>/3dgrut
bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>
```

Settings: see `config.txt`. Environment overrides: `MAX_STEPS` (30000), `EVAL_EVERY` (2500), `SAVE_EVERY` (5000),
`MAX_GAUSSIANS` (2000000), `NUM_WORKERS` (10), `EARLY_STOP` (1), `EARLY_STOP_MIN_DELTA` (0.05), `EARLY_STOP_AFTER`
(25000), `EXTRA` (more hydra overrides). Short functional test (about 1 minute after the plugins are built):
`MAX_STEPS=1000 EVAL_EVERY=500 SAVE_EVERY=500 bash train.sh <DATASET_DIR>/train_2mp /tmp/gut3d_test`, then
`cd $REPO_DIR && python /path/to/portable/verify_export.py /tmp/gut3d_test <DATASET_DIR>/train_2mp`.

Outputs in `<OUT_DIR>`:
- `export/model.ply`: standard 3DGS (Inria) PLY from the checkpoint with the best validation PSNR; properties
  `x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity scale_0..2 rot_0..3`, float32, pre-activation (logit opacity, log
  scale, wxyz quaternion), SH degree 3, in the dataset coordinates (no normalisation, no re-orientation).
- `export/native/ckpt_best.pt` (native checkpoint incl. optimiser state and config), `config.yaml`, `export_info.json`.
- `train_metrics.json`: list of `{"step","psnr","ssim","lpips","elapsed_s","num_gaussians"}` per evaluation
  (metrics on the full validation images, masks are not applied to metrics).
- `train.log`, and `run/<name>-<time>/` with tensorboard events, `ckpt_last.pt` and `ours_<step>/ckpt_<step>.pt`.

Other uses of a checkpoint (run inside the checkout, GPU needed):
`python /path/to/portable/ckpt_to_ply.py <ckpt.pt> <out.ply>`, `python render.py --checkpoint <ckpt.pt> --out-dir <dir>`
(renders the validation images and writes `metrics.json`), resume with
`python train.py --config-name apps/colmap_3dgut_mcmc.yaml path=<dataset> resume=<ckpt.pt> ...`.

What was measured (small 2 MP set: 460 training + 26 validation images, two cameras 1914x1076 and 1946x1100, masks
for 50 images): 1000 steps at 35.6 it/s on an A40 with about 0.2 M Gaussians, peak GPU memory 6.8 GB, whole call
(start, 2 evaluations, export) 74 s. The speed with 2 M Gaussians and a full 30000-step run were **not** measured.

Notes on the PLY: 3DGUT projects Gaussians with the unscented transform and uses its own kernel cut-off, so a
standard 3DGS viewer can show the model slightly differently from 3DGUT's own renderer; the file itself is a regular
3DGS PLY (opened only with plyfile here, not yet in a viewer). With PPISP enabled the PLY would hold the colours *before* the per-camera
correction.

## 7. Training on the original distorted images instead

This is what 3DGUT is made for: it renders SIMPLE_RADIAL / RADIAL / OPENCV / FULL_OPENCV / OPENCV_FISHEYE cameras
directly (plus PINHOLE / SIMPLE_PINHOLE), so no undistortion and no cropping of wide-angle images is needed.
`train.sh` works unchanged on such a dataset as long as the folder has the layout it expects. Build a small "view"
folder next to the package (symlinks are fine):

```
<VIEW>/images            -> the full-resolution originals, with the same relative names as in the COLMAP model
<VIEW>/sparse/0/cameras.bin, images.bin, points3D.bin   -> the model from colmap_original/
<VIEW>/sparse/0/test.txt                                -> the validation names (same names as in train_2mp)
<VIEW>/masks             -> masks for the ORIGINAL (distorted) images, <group>/<name>.png, optional
```

then `bash train.sh <VIEW> <OUT_DIR>`. Check these points first:
- The model in `sparse/0` must contain only the images to train and validate on (pitfall 6). If `colmap_original/`
  also holds images that were only used for SfM, remove them from the model first (e.g. with pycolmap:
  `rec.deregister_image(id)` for those images, then `rec.write(...)`).
- Masks must match the distorted images. The masks in `train_2mp/masks` belong to the undistorted, rescaled images
  and must not be used here (the patch would resize them, but the geometry would be wrong).
- Coordinates: the PLY is in the coordinates of the model in `sparse/0`. If `colmap_original/` is in the same
  (metric, z-up) frame as `train_2mp`, the result is directly comparable.
- Full-resolution originals (12 to 24 MP photos, 4K video) need more memory and time per step, and probably more
  than 2 M Gaussians to profit (`MAX_GAUSSIANS`). To train at reduced size, provide `<VIEW>/images_2` (every image
  halved, same names) and add `EXTRA="dataset.downsample_factor=2"`; the loader rescales the intrinsics itself and
  resizes full-size masks, but `train_gut3d.py` sets `dataset.mask_dir=masks`, so the masks folder stays `masks`.
- Requires `nvidia-ncore<20` (pitfall 1).
- Status: the distorted code path was only exercised with a synthetic check (the pinhole test set re-declared as
  OPENCV and SIMPLE_RADIAL with k1 = 0.02, 100 steps at quarter resolution: loads, trains, evaluates). Training
  quality on real distorted images, in particular the ultra-wide ones, was not tested.
- Exposure differences between devices: the repo has PPISP (per-frame exposure and colour, per-camera vignetting and
  response curve): `EXTRA="post_processing.method=ppisp post_processing.use_controller=false"`. With the controller
  enabled (default `true`) the Gaussians are frozen for the last 5000 steps (`post_processing.n_distillation_steps`)
  to train a predictor for novel views, which a PLY export does not use. PPISP was only run for 100 steps here.

## 8. Licences

- 3dgrut: Apache-2.0 (`LICENSE`; third-party notices in `ATTRIBUTIONS.md`). Parts adapted inside the repo: MCMC
  strategy from gsplat (Apache-2.0) / 3dgs-mcmc, `datasets/colmap_gsplat.py` from nerfstudio/gsplat (Apache-2.0).
- Submodules in the checkout: tiny-cuda-nn (BSD-3-Clause, NVIDIA; its headers are used in the build, with bundled fmt
  (MIT), nlohmann json (MIT), pybind11_json (BSD-3-Clause)); optix-dev headers (NVIDIA "Software Developer Kits,
  Samples and Tools" licence, not open source; only used by the 3DGRT ray tracer, not by 3DGUT training).
- Python dependencies (installed, not bundled): PyTorch/torchvision BSD-3-Clause; ppisp Apache-2.0; fused-ssim MIT;
  nvidia-ncore Apache-2.0; torchmetrics Apache-2.0; hydra-core MIT; omegaconf BSD-3-Clause; kornia Apache-2.0;
  opencv-python Apache-2.0; usd-core TOST-1.0 (Pixar, modified Apache-2.0); **plyfile GPL-3.0-or-later** (used as a
  library for PLY reading and writing; relevant if the software itself is redistributed).
- Tools: slang compiler Apache-2.0 WITH LLVM-exception; CUDA toolkit under the NVIDIA CUDA EULA; conda gcc GPL-3.0
  with runtime library exception.
- LPIPS: VGG16 ImageNet weights from torchvision, LPIPS linear layers shipped in torchmetrics (BSD-2-Clause).
- The files of this folder (`train.sh`, `train_gut3d.py`, helpers) contain no third-party code; the patch modifies
  Apache-2.0 files of 3dgrut.
