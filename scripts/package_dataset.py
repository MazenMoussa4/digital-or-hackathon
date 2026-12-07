#!/usr/bin/env python
"""Build the portable, self-contained dataset package (no absolute paths, no symlinks) from a finalized dataset root.

usage: package_dataset.py <dataset_root> <out_dir> [parts]      parts: comma list of core,fullres,methods (default all)
Writes <out_dir>/or_dataset_v1_core.tar.gz, or_dataset_v1_fullres.tar.gz, or_methods_tools.tar.gz, SHA256SUMS, DOWNLOAD.md.
All three archives unpack into the same folder `or_dataset_v1/`.
"""
import csv, glob, hashlib, json, os, re, shutil, socket, subprocess, sys
import numpy as np, pycolmap

ROOT, OUT = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
PARTS = (sys.argv[3] if len(sys.argv) > 3 else "core,fullres,methods").split(",")
W = "/scratch/htc/skhawari/medtech_or"; SRC = W + "/or_dataset_v1"; TOP = "or_dataset_v1"
STAGE = W + "/work/package_stage"
os.makedirs(OUT, exist_ok=True)
TEXT = (".json", ".txt", ".csv", ".md", ".sh", ".py", ".yaml", ".yml", ".diff", ".cfg", ".toml")


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst): os.remove(dst)
    src = os.path.realpath(src)
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)


def text(src, dst):                                   # copy a text file with site-specific absolute paths removed
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    s = open(src, errors="replace").read()
    s = s.replace(SRC + "/", "").replace(SRC, ".").replace(ROOT + "/", "").replace(ROOT, ".")
    s = re.sub(r"/scratch/htc/[A-Za-z0-9_]+/", "", s)
    open(dst, "w").write(s)


def tree(src, dst, skip=()):
    n = 0
    for d, _, fs in os.walk(src, followlinks=True):
        for f in fs:
            if any(f.startswith(k) or f.endswith(k) for k in skip): continue
            p = os.path.join(d, f); q = os.path.join(dst, os.path.relpath(p, src))
            (text if f.endswith(TEXT) else link)(p, q); n += 1
    return n


split = {r["image"]: r["split"] for r in csv.DictReader(open(ROOT + "/splits/splits.csv"))}
sel = sorted(n for n, s in split.items() if s in ("train", "val"))
man = {r["image"][7:]: r for r in csv.DictReader(open(SRC + "/manifest.csv"))}
info = {}

if "core" in PARTS:
    S = STAGE + "/core/" + TOP; shutil.rmtree(STAGE + "/core", ignore_errors=True)
    info["train_2mp files"] = tree(ROOT + "/train_2mp", S + "/train_2mp")
    tree(ROOT + "/sparse_train/0", S + "/colmap_original/sparse/0"); tree(ROOT + "/sparse/0", S + "/colmap_original/sparse_all/0")
    if os.path.isdir(ROOT + "/masks"): tree(ROOT + "/masks", S + "/masks_original")
    tree(ROOT + "/splits", S + "/splits"); tree(ROOT + "/meta", S + "/meta", skip=("log_",))
    text(SRC + "/manifest.csv", S + "/manifest.csv"); text(ROOT + "/transforms.json", S + "/transforms_original.json"); link(ROOT + "/sparse_points.ply", S + "/sparse_points.ply")
    # calibration: intrinsics and extrinsics as plain text for both models
    for tag, mdl in (("original", ROOT + "/sparse_train/0"), ("train_2mp", ROOT + "/train_2mp/sparse/0")):
        rec = pycolmap.Reconstruction(mdl); os.makedirs(S + "/calibration", exist_ok=True)
        cams = {int(cid): dict(model=c.model.name, width=c.width, height=c.height, params=[float(x) for x in c.params], params_info=c.params_info,
                               images=sum(im.camera_id == cid for im in rec.images.values())) for cid, c in rec.cameras.items()}
        json.dump(cams, open(S + "/calibration/cameras_%s.json" % tag, "w"), indent=1)
        with open(S + "/calibration/poses_%s.csv" % tag, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["image", "split", "camera_id", "qw", "qx", "qy", "qz", "tx", "ty", "tz", "centre_x", "centre_y", "centre_z"])
            for im in sorted(rec.images.values(), key=lambda i: i.name):
                q = im.cam_from_world.rotation.quat; t = im.cam_from_world.translation; c = im.projection_center()
                w.writerow([im.name, split.get(im.name, ""), im.camera_id] + ["%.9f" % x for x in (q[3], q[0], q[1], q[2], t[0], t[1], t[2], c[0], c[1], c[2])])
    rb = json.load(open(ROOT + "/meta/room_bounds.json")); al = json.load(open(ROOT + "/meta/alignment.json")); gate = json.load(open(ROOT + "/meta/gate.json")) if os.path.exists(ROOT + "/meta/gate.json") else {}
    vs = json.load(open(ROOT + "/meta/validation_summary.json"))
    ntr, nva = sum(s == "train" for s in split.values()), sum(s == "val" for s in split.values())
    readme = """# Operating room dataset v1 (portable package)

Training-ready multi-camera dataset of one operating room: {ntr} training and {nva} validation images selected from {reg} registered
images (phone videos and photos from five capture sessions, three devices). Camera reconstruction: {model}; mean reprojection
error {err:.3f} px. All paths in this package are relative. The three archives unpack into this same folder.

## Layout

| Path | Archive | Content |
|---|---|---|
| `train_2mp/` | core | The shared training set: undistorted PINHOLE images reduced to about 2 MP (long edge about 1920 px), colour-harmonised, with `sparse/0/` (cameras, images, points3D), `sparse/0/test.txt` (validation list), `masks/`, `transforms.json` (nerfstudio), `sparse_points.ply`, `eval_pack.npz` |
| `colmap_original/sparse/0/` | core | COLMAP model for the ORIGINAL images (lens distortion models OPENCV / RADIAL / SIMPLE_RADIAL), training + validation images only, with `test.txt` |
| `colmap_original/sparse_all/0/` | core | The same model with every registered image (also blurred frames kept only for SfM) |
| `masks_original/` | core | Masks for the original images (only images that need one) |
| `splits/` | core | `train.txt`, `val.txt`, `sfm_only.txt`, `excluded.txt`, `unregistered.txt`, `splits.csv` (with reasons) |
| `calibration/` | core | Intrinsics (`cameras_*.json`) and extrinsics (`poses_*.csv`, world-to-camera quaternion + translation, camera centre) for the original and the 2 MP set |
| `meta/` | core | `room_bounds.json`, `alignment.json` (similarity transform SfM frame -> room frame), `openings.json`, colour gains, registration validation, acceptance gates |
| `manifest.csv` | core | One row per extracted image: source file, device, lens, EXIF, sharpness, blur flag |
| `transforms_original.json` | core | nerfstudio-style file for the original (distorted) images, `file_path` relative to `images_original/..` (rename the folder to `images` or edit the prefix) |
| `sparse_points.ply` | core | Initial sparse point cloud (room frame) |
| `images_original/` | fullres | Full-resolution original images (training + validation), sRGB PNG, upright, EXIF kept for photos |
| `undistorted/` | fullres | Full-resolution undistorted PINHOLE images with `sparse/0/`, `masks/`, `transforms.json` |
| `methods/`, `tools/` | methods | Install instructions, patches, configurations and standalone training scripts for gsplat-MCMC, 3DGUT, 2DGS and PlanarGS/PGSR; shared cleaning and evaluation tools |

## Conventions

- Coordinate frame: metres, z up, floor at z = 0, x and y parallel to the walls, origin at the centre of the room box. The scale is
  PROVISIONAL (derived from an assumed hand-held camera height; expect about +-10 %). Do not let a trainer re-normalise or
  re-orient the scene if you want to use `meta/room_bounds.json`.
- Room box (metres): x {xmin:.2f}..{xmax:.2f}, y {ymin:.2f}..{ymax:.2f}, z 0..{zmax:.2f}; recommended pruning margin {mg:.2f} m.
- Masks: 8-bit PNG, 255 = use the pixel, 0 = ignore in the loss. An image without a mask file is fully valid. Masked are wall
  openings (window, open door) and the photographer's shoes in two photos.
- Validation images are listed in `sparse/0/test.txt` (names include the camera-group folder). They were chosen about 5 % per camera
  group; training images closer than 12 cm and 10 degrees to a validation image were moved to `sfm_only`.
- Camera groups = sub-folders of the image folders; each group is one physical camera mode with its own intrinsics.
- Colour: `train_2mp` images carry a per-image exposure/white-balance gain estimated on shared SfM points (`meta/colour_gains.csv`);
  `images_original` and `undistorted` are NOT colour-modified.
- Images in `train_2mp` have different sizes (landscape and portrait); every trainer must read per-image intrinsics.

## Quick start

    tar -xzf or_dataset_v1_core.tar.gz            # creates or_dataset_v1/
    tar -xzf or_methods_tools.tar.gz              # adds or_dataset_v1/methods and tools
    tar -xzf or_dataset_v1_fullres.tar.gz         # optional: full-resolution images
    # then follow or_dataset_v1/methods/<method>/INSTALL.md and run
    bash or_dataset_v1/methods/<method>/train.sh or_dataset_v1/train_2mp <output_dir>

Checksums are in `SHA256SUMS` next to the archives (`sha256sum -c SHA256SUMS`).
""".format(ntr=ntr, nva=nva, reg=vs["registered"], model=gate.get("model", "COLMAP/GLOMAP"), err=vs["mean_reproj"], xmin=rb["bounds"]["x_min"], xmax=rb["bounds"]["x_max"],
           ymin=rb["bounds"]["y_min"], ymax=rb["bounds"]["y_max"], zmax=rb["bounds"]["z_max"], mg=rb.get("recommended_margin", 0.3))
    open(S + "/README.md", "w").write(readme)

if "fullres" in PARTS:
    S = STAGE + "/fullres/" + TOP; shutil.rmtree(STAGE + "/fullres", ignore_errors=True)
    for n in sel: link(SRC + "/images/" + n, S + "/images_original/" + n)
    info["original full-resolution images"] = len(sel)
    info["undistorted files"] = tree(ROOT + "/undistorted", S + "/undistorted", skip=("READY",))
    for k in ("images_2", "images_4", "masks_2", "masks_4"): shutil.rmtree(S + "/undistorted/" + k, ignore_errors=True)

if "methods" in PARTS:
    S = STAGE + "/methods/" + TOP; shutil.rmtree(STAGE + "/methods", ignore_errors=True)
    found = []
    for m in ("gsplat_mcmc", "3dgut", "2dgs", "planargs", "pgsr"):
        p = W + "/methods/" + m + "/portable"
        if os.path.isdir(p) and os.listdir(p): tree(p, S + "/methods/" + m); found.append(m)
    for f in ("plyio.py", "clean_ply.py", "render_eval.py", "export_eval_pack.py"): text(W + "/scripts/" + f, S + "/tools/" + f)
    open(S + "/tools/README.md", "w").write("""# Shared tools

- `clean_ply.py <in.ply> <meta/room_bounds.json> <out.ply>`: conservative removal of Gaussians outside the room box, invisible,
  oversized, needle-shaped or isolated (numpy + scipy). The input file is not changed.
- `render_eval.py <ply> <dataset>/train_2mp <out_dir> [label]`: renders the validation cameras with gsplat and reports PSNR, SSIM,
  LPIPS (masks applied), depth agreement with the sparse SfM points, speed and size (torch, gsplat, torchmetrics, opencv).
- `export_eval_pack.py <dataset_root>`: rebuilds `train_2mp/eval_pack.npz` (needs pycolmap).
- `plyio.py`: PLY reader/writer used by the two tools above.
""")
    info["methods packaged"] = ", ".join(found) or "none yet"

# ---- archives, checks, checksums, download commands
res = []
names = {"core": "or_dataset_v1_core.tar.gz", "fullres": "or_dataset_v1_fullres.tar.gz", "methods": "or_methods_tools.tar.gz"}
for part in PARTS:
    S = STAGE + "/" + part
    links = [p for d, ds, fs in os.walk(S) for p in (os.path.join(d, x) for x in ds + fs) if os.path.islink(p)]
    bad = []
    for d, _, fs in os.walk(S):
        for f in fs:
            if f.endswith(TEXT) and "/scratch/" in open(os.path.join(d, f), errors="replace").read(): bad.append(os.path.relpath(os.path.join(d, f), S))
    assert not links, "symlinks in package: %s" % links[:5]
    if bad: print("WARNING: absolute paths left in:", bad[:10])
    nfiles = sum(len(fs) for _, _, fs in os.walk(S)); nbytes = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(S) for f in fs)
    arc = OUT + "/" + names[part]
    subprocess.check_call("tar -C %s --owner=0 --group=0 -cf - %s | pigz -1 -p %d > %s.tmp && mv %s.tmp %s" % (S, TOP, os.cpu_count() or 8, arc, arc, arc), shell=True)
    res.append((names[part], nfiles, nbytes, os.path.getsize(arc), bad))
    print("%s: %d files, %.2f GB unpacked, %.2f GB archive%s" % (names[part], nfiles, nbytes / 2 ** 30, os.path.getsize(arc) / 2 ** 30, " | PATH WARNINGS: %d" % len(bad) if bad else ""))
    shutil.rmtree(S, ignore_errors=True)
sums = {}
for f in sorted(glob.glob(OUT + "/*.tar.gz")):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    sums[os.path.basename(f)] = h.hexdigest()
open(OUT + "/SHA256SUMS", "w").write("".join("%s  %s\n" % (v, k) for k, v in sums.items()))
host = socket.getfqdn() if "login" in socket.getfqdn() else "htc-login03.zib.de"; user = os.environ.get("USER", "skhawari")
rp = W + "/Exports/" + os.path.basename(OUT)          # space-free link to the Exports folder
L = ["# Portable dataset package — download\n", "| Archive | Size | Files | SHA-256 |\n|---|---|---|---|"]
for f in sorted(sums): L.append("| `%s` | %.2f GB | %s | `%s` |" % (f, os.path.getsize(OUT + "/" + f) / 2 ** 30, next((str(r[1]) for r in res if r[0] == f), ""), sums[f]))
L += ["", "Run on the target machine (the path has no spaces; it is a link to `Exports/%s`):\n" % os.path.basename(OUT), "```bash",
      "# everything, resumable", "rsync -avP --partial %s@%s:%s/ ./or_package/" % (user, host, rp),
      "# or with scp", "scp -r %s@%s:%s ./or_package" % (user, host, rp),
      "# only the training-ready core set and the method scripts", "rsync -avP %s@%s:%s/{or_dataset_v1_core.tar.gz,or_methods_tools.tar.gz,SHA256SUMS} ./or_package/" % (user, host, rp),
      "# verify and unpack", "cd or_package && sha256sum -c SHA256SUMS --ignore-missing && for f in *.tar.gz; do tar -xzf $f; done", "```", "",
      "Contents: see `or_dataset_v1/README.md` after unpacking. " + "; ".join("%s: %s" % kv for kv in info.items()) + "."]
open(OUT + "/DOWNLOAD.md", "w").write("\n".join(L) + "\n")
print("checksums and DOWNLOAD.md written to", OUT)
