#!/usr/bin/env python
"""Prepare the inputs of the 3DGUT smoke test (CPU only, writes only below <out>).

usage: python smoke_prep.py <smoke_ds> <out> <downsample>
 - prints cameras / image counts of the COLMAP model
 - <out>/val_list.txt : <smoke_ds>/sparse/0/test.txt if present, else every 15th image
 - <out>/ds_distorted : a view of the dataset whose two PINHOLE cameras are re-declared as OPENCV and SIMPLE_RADIAL
                        with a small k1 (0.02). Only meant to exercise the distorted-camera code path of 3DGUT.
 - CPU check of the patched loader: split sizes, masks found, mask resolution
"""
import os
import struct
import sys

import numpy as np
from PIL import Image

from threedgrut.datasets.dataset_colmap import ColmapDataset
from threedgrut.datasets.utils import read_colmap_extrinsics_binary, read_colmap_intrinsics_binary

ds, out, factor = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(out, exist_ok=True)
cams = read_colmap_intrinsics_binary(os.path.join(ds, "sparse/0/cameras.bin"))
imgs = read_colmap_extrinsics_binary(os.path.join(ds, "sparse/0/images.bin"))
print(f"{len(imgs)} images, {len(cams)} cameras")
for c in cams.values():
    n = sum(i.camera_id == c.id for i in imgs)
    print(f"  camera {c.id}: {c.model} {c.width}x{c.height} params={np.round(c.params, 2).tolist()} images={n}")

# validation list
test_txt = os.path.join(ds, "sparse/0/test.txt")
val_list = os.path.join(out, "val_list.txt")
if os.path.isfile(test_txt):
    names = [l.strip() for l in open(test_txt) if l.strip()]
    src = "sparse/0/test.txt"
else:
    names = [i.name for i in imgs][::15]
    src = "every 15th image"
open(val_list, "w").write("".join(n + "\n" for n in names))
print(f"val list: {len(names)} names from {src}")

# masks
suffix = "" if factor == 1 else f"_{factor}"
mask_dir = "masks" + suffix
has_masks = os.path.isdir(os.path.join(ds, mask_dir))
print(f"mask dir {mask_dir}: {'found' if has_masks else 'MISSING'}")

# distorted view
dd = os.path.join(out, "ds_distorted")
os.makedirs(os.path.join(dd, "sparse/0"), exist_ok=True)
for name in ["images" + suffix, mask_dir]:
    link = os.path.join(dd, name)
    if os.path.isdir(os.path.join(ds, name)) and not os.path.islink(link):
        os.symlink(os.path.join(ds, name), link)
for name in ["images.bin", "points3D.bin"]:
    link = os.path.join(dd, "sparse/0", name)
    if not os.path.islink(link):
        os.symlink(os.path.join(ds, "sparse/0", name), link)
with open(os.path.join(dd, "sparse/0/cameras.bin"), "wb") as f:
    f.write(struct.pack("<Q", len(cams)))
    for k, c in enumerate(sorted(cams.values(), key=lambda c: c.id)):
        assert c.model == "PINHOLE", c.model
        fx, fy, cx, cy = c.params
        if k % 2 == 0:
            model_id, params = 4, [fx, fy, cx, cy, 0.02, 0.0, 0.0, 0.0]  # OPENCV
        else:
            model_id, params = 2, [(fx + fy) / 2, cx, cy, 0.02]  # SIMPLE_RADIAL
        f.write(struct.pack("<iiQQ", c.id, model_id, c.width, c.height))
        f.write(struct.pack("<" + "d" * len(params), *params))
print("distorted view written:", dd)

# CPU check of the patched loader
for root, label in ((ds, "undistorted"), (dd, "distorted view")):
    kw = dict(device="cpu", downsample_factor=factor, val_list=val_list, mask_dir=mask_dir if has_masks else None)
    tr = ColmapDataset(root, split="train", **kw)
    va = ColmapDataset(root, split="val", **kw)
    n_mask = sum(os.path.exists(p) for p in tr.mask_paths)
    print(f"[{label}] train {len(tr)} / val {len(va)} images, train masks found {n_mask}, frames per camera {tr.get_frames_per_camera()}, names {tr.get_camera_names()}")
    assert not set(tr.image_paths) & set(va.image_paths)
    assert {os.path.splitext(os.path.relpath(p, os.path.join(root, 'images' + suffix)))[0] for p in va.image_paths} <= {os.path.splitext(n)[0] for n in names}
    seen = set()
    for i in range(len(tr)):
        cid = tr.get_intrinsics_idx(i)
        if cid in seen or not os.path.exists(tr.mask_paths[i]):
            continue
        seen.add(cid)
        item = tr[i]
        m = item["mask"].numpy()
        print(f"   camera {cid}: image {tuple(item['data'].shape)} mask {m.shape} values {np.unique(m).tolist()} use-fraction {(m > 127).mean():.4f} model {tr.intrinsics[cid][3]} {Image.open(tr.mask_paths[i]).mode}")
        p = tr.intrinsics[cid][0]
        print(f"      focal {np.round(p['focal_length'], 2).tolist()} pp {np.round(p['principal_point'], 2).tolist()} radial {np.round(p['radial_coeffs'], 3).tolist()} res {np.asarray(p['resolution']).tolist()}")
print("PREP OK")
