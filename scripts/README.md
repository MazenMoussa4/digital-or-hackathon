# OR reconstruction pipeline scripts

The top-level reconstruction scripts and method wrappers produced the operating-room demo (camera registration, Gaussian splat training, surface geometry, segmentation, robot/table distances, metric scale, Blender scene). They are copied unchanged from the working directory on the ZIB HTC cluster, so they contain absolute paths under `/scratch/htc/skhawari/medtech_or` (workspace) and `/scratch/htc/skhawari/envs/medtech` (environments). Change those two prefixes, mainly in `common.py` and at the top of the shell/SLURM scripts, before running elsewhere.

No datasets, images, videos, model weights, PLY files or environments are in this folder.

## Layout

| Path | Content |
|---|---|
| `tools/` | Release generation, alignment, table refinement, map generation and checks |
| `ros/` | ROS nodes, launch file, Nav2 parameters and RViz configuration |
| `web/` | OR Twin Studio and the live robot viewer |
| `*.py`, `*.sh`, `*.sbatch` (this folder) | Shared pipeline: dataset build, SfM, validation, training launcher, cleaning, evaluation, geometry, segmentation, measurement, Blender, reports |
| `methods/<method>/` | Per-method wrappers (`run_full.sh`, export and preflight scripts), our patch `local_changes.diff`, and `portable/INSTALL.md` with the exact upstream commit and install steps |
| `portable/` | Cluster-independent versions of the dataset finalisation and COLMAP/GLOMAP commands |
| `configs/` | Resolved training configurations of the runs and the metric calibration (`metric_scale.json`, `table_scale.json`, `tab_len.json`) |
| `work_helpers/` | Small driver scripts used during the demo (segmentation/measurement runs, cleaning ablation, watchers) |

## Dependencies

- Linux, NVIDIA GPU with CUDA 12 (trained on H200/A40 nodes), SLURM for the `*.sbatch` files
- COLMAP with CUDA (3.x) and GLOMAP, ffmpeg
- Python 3.10 "tools" environment: numpy, scipy, opencv-python, pillow, open3d, trimesh, plyfile, matplotlib, pycolmap
- Blender 3.6 as a Python module (`bpy`) for `demo_blend*.py`
- One isolated environment per training method; see `methods/<method>/portable/INSTALL.md` and `methods/gsplat_mcmc/install_env.sh`

## Execution order

1. **Dataset preparation and frame extraction**: `run_extract.sh` (`extract_frames.py`), `convert_photos.py`, `score_frames.py` / `run_score.sh`, `flag_blur.py`, `select_keyframes.py`, `build_manifest.py`, `make_masks.py`
2. **COLMAP / GLOMAP reconstruction**: `colmap_sfm.sbatch`, `colmap_gpu_match.sbatch`, `colmap_gpu_match2.sbatch`, `colmap_mapper.sbatch`, `glomap.sbatch` (or `portable/colmap/*.sh`)
3. **Dataset finalisation and validation**: `finalize_dataset.sh` (`align_scene.py`, `validate_sfm.py`, `gate.py`, `find_openings.py`, `make_splits.py`, `export_dataset.py`, `fix_priors.py`), packaging with `package_dataset.py` / `package_colmap.py`
4. **Gaussian splatting training**: `gpu_submit.sh train_job.sbatch <method>` calls `methods/<method>/run_full.sh <dataset> <out>` for `3dgut`, `2dgs`, `pgsr`, `gsplat_mcmc`, `planargs`, `gs3d_depth`, `splatfacto_big` (30k iterations max, evaluation every 2,500, best checkpoint kept)
5. **Cleaning and evaluation**: `post_model.sh <method> <run_dir>` (`clean_ply.py`, `render_eval.py`, `export_eval_pack.py`), `make_comparison.py`, `make_report.py`
6. **Depth fusion, point cloud and mesh**: `demo_geom_chain.sh <tag> <ply>` runs `demo_render_depth.py` (GPU) then `demo_fuse.py` (Open3D TSDF, CPU); `improved_geom.sh` for later checkpoints
7. **Segmentation and noise removal**: `seg_open3d.py`, `segment_measure.py`
8. **Robot localisation and distances**: `measure_scene.py`, `project_boxes.py`
9. **Metric calibration**: `table_scale.py` (operating-table length 2.525 m gives the scale factor in `configs/metric_scale.json`), `scale_gaussians.py`
10. **Blender visualisation and export**: `demo_blend.py`, `demo_blend_render.py`, `demo_screens.py`, `demo_preview.py`, `make_demo_report.py`
11. **End to end for one model**: `improved_hybrid.sh` (geometry, segmentation, measurement, report), `collect_improved.sh`

Every script prints its usage in the header comment or docstring.

## Upstream repositories and licences

Upstream source code is not included. Clone each repository at the commit below and apply our patch with `git apply local_changes.diff`.

| Folder | Upstream | Commit | Licence |
|---|---|---|---|
| `methods/3dgut` | https://github.com/nv-tlabs/3dgrut | `dfd3d54c8c612003fb7948443edf7778f2bcd5ec` | Apache-2.0 |
| `methods/gsplat_mcmc`, `methods/splatfacto_big` | https://github.com/nerfstudio-project/gsplat | `937e29912570c372bed6747a5c9bf85fed877bae` | Apache-2.0 |
| `methods/2dgs` | https://github.com/hbb1/2d-gaussian-splatting | `f3e3b9fa67bbd1c75e05167ff37391d8dab2a678` | Gaussian-Splatting License (Inria/MPII, non-commercial research) |
| `methods/gs3d_depth` | https://github.com/graphdeco-inria/gaussian-splatting | `54c035f7834b564019656c3e3fcc3646292f727d` | Gaussian-Splatting License (Inria/MPII, non-commercial research) |
| `methods/pgsr` | https://github.com/zju3dv/PGSR | `de24f1a38b350387e8d8fe381b2cd70c1ae946e7` | PGSR licence (Zhejiang University, non-commercial research) |
| `methods/planargs` | https://github.com/SJTU-ViSYS-team/PlanarGS | `a68f22043e95146c4f1c52cc0e471a6a90e86f73` | MIT |
| SPZ export | https://github.com/nianticlabs/spz | `2cf0be04d86b5f9632d9073ccbbe3b1e6a609f31` | MIT |

The `local_changes.diff` files contain context lines from the upstream projects and remain under the respective upstream licence; the 2DGS, 3DGS and PGSR patches may therefore only be used for non-commercial research. Our own scripts in this folder call COLMAP (BSD-3-Clause), GLOMAP (BSD-3-Clause), Open3D (MIT) and Blender (GPL) as external tools.
