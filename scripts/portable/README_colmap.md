# Operating room dataset: COLMAP-ready package

Packaged {packaged}. Everything needed to run camera reconstruction (COLMAP or GLOMAP) and Gaussian Splatting on another
GPU server. Feature extraction and matching are already done and stored in the database; you can start directly with mapping.

**Status of the database:** no full reconstruction from it had finished when this package was built. A pilot on 658 images
registered 597 of them at 0.68 px mean reprojection error. Check the result of your run with `scripts/validate_sfm.py`.

## Contents

All archives unpack into one folder, `or_colmap/`. Unpack only the ones you need.

| Archive | Unpacks to | Content |
|---|---|---|
| `or_colmap_meta.tar.gz` | `README.md`, `manifest.csv`, `meta/`, `masks/`, `masks_2mp/`, `colmap/` (without database), `scripts/`, `methods/` | manifest, camera groups and intrinsics, masks, COLMAP and GLOMAP run scripts, processing scripts, training scripts for four Gaussian Splatting methods |
| `or_colmap_database.tar.gz` | `colmap/database.db` | COLMAP 3.11.1 database: {images} images, {cameras} cameras, {features} SIFT features, {matched_pairs} matched pairs, {verified_pairs} geometrically verified pairs |
| `or_images_full_photos.tar` | `images/<group>/` | all {photos} photographs at full resolution as PNG ({photos_from_heic} of them converted from HEIC) |
| `or_images_full_video.tar` | `images/<group>/` | all {video_keyframes} selected video keyframes at full resolution |
| `or_images_2mp.tar` | `images_2mp/<group>/` | all {images} images reduced to about 2 MP (long edge about 1920 px), same file names |

The images are upright sRGB PNGs (HDR video tone-mapped, Display P3 photos converted). File names are the image names in the
database (`<group>/<file>.png`). One group = one camera (one video clip, or all photos of one phone lens).

## Camera groups

Focal length: "prior" = trusted (EXIF, or measured in the pilot); "guess" = rough start value that the mapper estimates.

| Group | Images | Type | Session | Device | Lens | Size | COLMAP model | Initial focal length |
|---|---|---|---|---|---|---|---|---|
{camera_table}
Files: `colmap/camera_priors.json` (what is in the database), `colmap/groups.tsv` (group, model, start parameters),
`colmap/image_cameras.csv` (image, camera, number of features), `manifest.csv` (one row per image: source file, frame, time,
device, lens, exposure, sharpness; `blurred=1` marks {blurred_keyframes} motion-blurred keyframes that help registration but should not be trained on).

## 1. Install

See `colmap/00_env.md`. In short:

    mamba create -n colmap_gpu -c conda-forge "colmap=3.11.1=cuda*" "glomap=*=cuda*"
    mamba create -n or_tools  -c conda-forge python=3.11 "pycolmap=3.11.1" numpy scipy opencv matplotlib

## 2. Unpack

    tar xzf or_colmap_meta.tar.gz && tar xzf or_colmap_database.tar.gz
    tar xf or_images_2mp.tar                                              # and/or the two full-resolution archives
    cd or_colmap

## 3. Camera reconstruction

The database holds keypoints in full-resolution pixel coordinates. Mapping needs only the database; the images are read
only to colour the sparse points. So you can map before the full-resolution images have arrived.

    conda activate colmap_gpu
    bash colmap/run_glomap.sh                 # global SfM, result in colmap/sparse_glomap/0
    bash colmap/run_colmap_mapper.sh          # incremental SfM, result in colmap/sparse_raw/<n> (largest model = the room)

Both scripts copy the database to `/dev/shm` first (set `LOCAL_TMP` to change), because SQLite on a network filesystem can
block. Run them one after the other or in parallel; they do not share files. Bundle adjustment runs on CPU cores unless
Ceres was built with CUDA and cuDSS (`USE_GPU_BA=1`, see `colmap/00_env.md`). Expect hours for the incremental mapper on
3,441 images; GLOMAP is usually much faster. Options are the ones used at ZIB.

If `images/` is missing or incomplete, the point colours of the model are wrong (geometry is not affected); recolour later with
`colmap color_extractor --image_path images --input_path <model> --output_path <model>`.

To redo matching or extraction on GPU: `colmap/rerun_features_and_matching.sh` (not needed).

## 4. Check the result

    conda activate or_tools
    python scripts/validate_sfm.py colmap/sparse_glomap/0 meta/validation_glomap     # per-group registration, reprojection error, focal lengths, path jumps

Accept a model when at least 80 % of the images and most of the {photos} photographs are registered and the mean reprojection error is
below 1.5 px. The two iPhone 18 photo groups hold the {photos_from_heic} HEIC photographs.

## 5. Training dataset

`scripts/finalize_dataset.sh` turns a raw model into the training set: alignment to the room (z up, floor at z = 0, metres
from an assumed camera height of 1.45 m, so the scale is provisional), room bounds, wall openings, masks, train/validation
split, undistortion, colour harmonisation between devices, and a 2 MP training set with COLMAP model in `train_2mp/`.
CPU only; needs `colmap` on the PATH and the python environment `or_tools` (`PYTHON=<path to its python>` if not active).

With the full-resolution images (recommended, best quality):

    PYTHON=$(conda run -n or_tools which python) bash scripts/finalize_dataset.sh colmap/sparse_glomap/0 out

With only the 2 MP images:

    bash colmap/make_2mp_model.sh colmap/sparse_glomap/0 colmap/sparse_2mp        # rescales cameras and keypoints to the 2 MP images
    OR_IMAGES=$PWD/images_2mp MANUAL_MASKS=$PWD/meta/manual_masks_2mp.json bash scripts/finalize_dataset.sh colmap/sparse_2mp out_2mp

(In the 2 MP route the focal-length comparison in the validation table is not meaningful, and pixel thresholds are twice as lenient.)

Result: `out/train_2mp/` with `images/`, `masks/`, `sparse/0/` (pinhole cameras, `test.txt` = validation images),
`transforms.json`; `out/meta/room_bounds.json`, `room_bounds.png`, `openings.png`, `gate.json`. Look at the two PNG files
before training: they show whether walls and openings were found correctly.

## 6. Masks

Mask PNGs have the image name; 255 = use the pixel, 0 = ignore. `masks/` and `masks_2mp/` contain the two hand-drawn masks
that exist before reconstruction (photographer's shoes in two ultra-wide photos; polygons in `meta/manual_masks.json`).
Masks for what is seen through doors and windows depend on the reconstruction and are written by step 5.

## 7. Gaussian Splatting

`methods/<method>/` holds, for gsplat-MCMC, 3DGUT-MCMC, 2DGS and PGSR: `INSTALL.md`, a patch where needed, and
`train.sh <dataset> <output>` (dataset = `out/train_2mp`). Each writes `export/model.ply` (3DGS layout, opens in Brush) and
its native files. `scripts/clean_ply.py <model.ply> out/meta/room_bounds.json <clean.ply>` removes Gaussians outside the room and floaters;
`scripts/render_eval.py` measures PSNR, SSIM and LPIPS on the validation cameras (needs gsplat and torch).
A script that could not yet be tested on a GPU says so in its `INSTALL.md`.

## How the matches were made

Sequential matching inside each video (overlap 15, quadratic overlap, guided matching), then exhaustive matching inside a
subset of 1,066 images (all photographs, every third sharp keyframe, every eighth blurred one: `colmap/subset_images.txt`,
`colmap/subset_pairs.txt`) to connect clips, sessions and devices. Features: SIFT with affine shape and domain size
pooling, up to 10,000 per image, images limited to 3,200 px for extraction.
