# PlanarGS: how far it got and what blocked it

PlanarGS ("High-Fidelity Indoor 3D Gaussian Splatting Guided by Vision-Language Planar Priors", NeurIPS 2025) was the first
choice. It was installed completely but never run on a GPU; PGSR was taken instead because of the cost of the prior
generation (below). Files for continuing are in `planargs/`.

- Repository (official, linked from https://planargs.github.io): https://github.com/SJTU-ViSYS-team/PlanarGS
- Commit: `a68f22043e95146c4f1c52cc0e471a6a90e86f73` (2026-04-25); patch: `planargs/planargs_local_changes.diff`
- GroundedSAM: https://github.com/IDEA-Research/Grounded-Segment-Anything at `126abe633ffe333e16e4a0a4e946bc1003caf757`,
  cloned to `submodules/groundedsam` as the README says

## State

Done and checked on a CPU node (no GPU was used):

- Environment: python 3.10, torch 2.4.1+cu118, CUDA 11.8 toolkit + gcc 11 (same recipe as for PGSR in `INSTALL.md`),
  `pip install -r requirements.txt "numpy<2" "transformers==4.44.2" addict supervision iopath fvcore "setuptools==69.5.1"`.
  `transformers` must be pinned: `requirements.txt` pulls 5.x, which does not fit torch 2.4 / GroundingDINO.
- Extensions built: `submodules/diff-plane-rasterization`, `submodules/simple-knn`, `submodules/pytorch3d`,
  `submodules/groundedsam/segment_anything`, `submodules/groundedsam/GroundingDINO`. GroundingDINO only compiles its CUDA
  operator on a machine without GPU when `AM_I_DOCKER=1 BUILD_WITH_CUDA=1 CUDA_HOME=<toolkit>` are set.
- Weights downloaded and loadable: DUSt3R, GroundingDINO, SAM ViT-H, BERT (table below). GroundingDINO was run on one image
  on the CPU (14 boxes for the default prompt); the DUSt3R checkpoint loads; `train.py`, `render.py`, `run_lp3.py` import.
- Dataset loader with the validation list checked on a 40-image subset (38 train / 2 validation).

Not done: no GPU run at all. The DUSt3R prior generation, the LP3 planar masks, training, rendering and the mesh export are
untested, and so is every part of the patch that touches them.

## What blocked it

The prior generation does not fit a budget of 30 to 40 GPU-minutes for about 2,300 images. This is an estimate from the code,
not a measurement:

- `run_geomprior.py` puts the images into groups of 40 and runs DUSt3R on the complete pair graph of each group:
  40 x 39 = 1,560 network passes per group at 512 px, followed by a 300-iteration global alignment. 2,300 images are 58
  groups, about 90,000 passes. The README recommends `--group_size 25` for a 24 GB card, at some loss of accuracy.
- `run_lp3.py` then runs GroundingDINO and SAM ViT-H once per image, one image at a time.
- The upstream README quotes about one hour per scene on an RTX 3090; its scenes are far smaller (Replica: 100 views each).
- Only the DUSt3R groups are resumable (with the patch); alignment and LP3 restart from the first image.

Further points for a run on about 2,300 images of 2 MP:

- Priors are stored as float32 `.npy` per image at camera resolution: depth, normal (3 channels), confidence and plane mask,
  about 24 bytes per pixel, roughly 50 MB per 2 MP image, more than 100 GB in total.
- Training keeps every image with all its prior maps in memory: 48 bytes per pixel upstream, 17 with the patch, i.e. about
  35 MB per 2 MP image and about 80 GB for 2,300 images. This needs `--data_device cpu` and a node with enough RAM.
- Training cannot run without priors: `use_initdensify` is a `store_true` flag with default `True`, and the planar
  initialisation fails on cameras that have no plane mask.

## What the patch does (`planargs/planargs_local_changes.diff`, all marked `[local patch]`)

1. `scene/dataset_readers.py`: the split from `train_test_lists.json` works again (the image name became a `(stem, ext)`
   tuple upstream, so no name ever matched).
2. `scene/cameras.py`: per-image loss masks `masks/<stem>.png` (255 = use); compact storage of the per-camera maps.
3. `train.py`, `planar/training_report.py`: masked pixels excluded from the losses; SSIM and LPIPS on the validation views at
   every test iteration, written to `eval_log.jsonl`.
4. `run_geomprior.py`: natural sort of the file names (upstream fails on names without digits); finished DUSt3R groups are
   skipped when the script is started again.
5. `run_lp3.py`: an image without any usable plane detection gets an empty mask instead of stopping the run.

## How to continue

```bash
# dataset layout for PlanarGS (flat symlinks, sparse/ instead of sparse/0/, train_test_lists.json); --factor N uses images_N
python planargs/prep_dataset.py --src <DATASET_DIR>/train_2mp --out <P>
cd <PlanarGS checkout>                       # the scripts use paths relative to the checkout
python run_geomprior.py -s <P> --group_size 40 --ckpt_mv <ckpt>/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
python run_lp3.py -s <P> -t "wall. floor. door. screen. window. ceiling. table" \
       --ckpt_det <ckpt>/groundingdino_swint_ogc.pth --ckpt_seg <ckpt>/sam_vit_h_4b8939.pth
python train.py -s <P> -m <OUT> -r 1 --eval --data_device cpu --iterations 30000 \
       --test_iterations 2500 5000 7500 10000 12500 15000 17500 20000 22500 25000 27500 30000 \
       --save_iterations 2500 5000 7500 10000 12500 15000 17500 20000 22500 25000 27500 30000 \
       --checkpoint_iterations 5000 10000 15000 20000 25000 30000
python render.py -m <OUT> --iteration 30000 --voxel_size 0.02 --max_depth 10.0    # renders and mesh/tsdf_fusion_post.ply
python metrics.py -m <OUT>
```

First step on a GPU: `python planargs/gpu_sanity.py` from the checkout (with `CKPT_MV`, `CKPT_DET`, `CKPT_SEG` set to the
three checkpoint files; the script itself has not been run yet), then the prior generation on about 40 images to measure the time per group before committing to the
full set. Best-checkpoint selection and early stopping are not implemented for PlanarGS.

## Weights and licences

| item | file / source | size | licence |
|---|---|---|---|
| PlanarGS code | repository | | `LICENSE` is MIT, but most source files carry the Inria header and the rasteriser ships the Gaussian-Splatting licence (non-commercial research only); it is built on PGSR (research / non-profit only) |
| DUSt3R ViT-L 512 DPT | https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth | 2.29 GB | CC BY-NC-SA 4.0 (code and checkpoint, non-commercial; the checkpoint additionally inherits the terms of its training datasets) |
| GroundingDINO Swin-T OGC | https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth | 694 MB | Apache-2.0 |
| SAM ViT-H | https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth | 2.56 GB | Apache-2.0 |
| BERT base uncased (text encoder of GroundingDINO) | Hugging Face `bert-base-uncased` | 0.42 GB | Apache-2.0 |
| LPIPS VGG weights | as in `INSTALL.md` | 0.53 GB | BSD 2-Clause / torchvision (metric only) |
