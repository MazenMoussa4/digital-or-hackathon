#!/usr/bin/env python
"""Build the dataset layout PGSR expects from an undistorted COLMAP dataset, without touching the source.

Source layout (read-only):   <src>/images[_N]/<group>/<name>.png, <src>/masks[_N]/<group>/<name>.png (optional, 255 = use),
                             <src>/sparse/0/{cameras,images,points3D}.bin (PINHOLE), optional <src>/sparse/0/test.txt
Output layout (PGSR):        <out>/images/<group>__<name>.png   (symlinks, flat: the PGSR loader takes the basename of the image name)
                             <out>/masks/<group>__<name>.png    (symlinks, read by the local mask patch)
                             <out>/sparse/{cameras,images,points3D}.bin  (cameras rescaled to the image files actually used)
                             <out>/split.json                   (from test.txt or --val_list; image names without extension)
                             <out>/name_map.tsv                 (flat name <tab> original name)
PGSR then writes <out>/sparse/points3D.ply next to it.

usage: prep_dataset.py --src <DS> --out <dir> [--factor 1|2|4|8] [--val_list file] [--subset_list file] [--sep __]
"""
import argparse, json, os, struct, sys
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--factor", type=int, default=1, help="use <src>/images_<factor> (and masks_<factor>); cameras are rescaled")
ap.add_argument("--sparse", default="sparse/0")
ap.add_argument("--val_list", default=None, help="text file with validation image names (default: <src>/<sparse>/test.txt)")
ap.add_argument("--subset_list", default=None, help="text file with the image names to keep (default: all)")
ap.add_argument("--sep", default="__")
a = ap.parse_args()

img_dir = "images" if a.factor == 1 else "images_%d" % a.factor
msk_dir = "masks" if a.factor == 1 else "masks_%d" % a.factor
sp = os.path.join(a.src, a.sparse)
NUM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


cams = {}
with open(sp + "/cameras.bin", "rb") as f:
    for _ in range(rd(f, "Q")[0]):
        cid, model, w, h = rd(f, "iiQQ")
        cams[cid] = [model, w, h, list(rd(f, "d" * NUM_PARAMS[model]))]
        if model not in (0, 1):
            sys.exit("camera %d is not PINHOLE/SIMPLE_PINHOLE: undistort first" % cid)

images = []
with open(sp + "/images.bin", "rb") as f:
    for _ in range(rd(f, "Q")[0]):
        iid = rd(f, "i")[0]; qt = rd(f, "d" * 7); cid = rd(f, "i")[0]
        name = b""
        while True:
            c = f.read(1)
            if c == b"\0": break
            name += c
        n2 = rd(f, "Q")[0]
        p2 = np.frombuffer(f.read(24 * n2), dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")])).copy()
        images.append([iid, qt, cid, name.decode(), p2])

keep = None
if a.subset_list:
    keep = {l.strip() for l in open(a.subset_list) if l.strip()}
    images = [im for im in images if im[3] in keep]
vl = a.val_list or (sp + "/test.txt")
val = {l.strip() for l in open(vl) if l.strip()} if os.path.exists(vl) else set()

os.makedirs(a.out + "/images", exist_ok=True)
os.makedirs(a.out + "/sparse", exist_ok=True)
flat = lambda n: n.replace("/", a.sep)
names = [flat(im[3]) for im in images]
assert len(set(os.path.splitext(n)[0] for n in names)) == len(names), "flattened names collide"

# actual size of the image files per camera -> rescale intrinsics (and check that a camera has one size only)
scale = {}
have_masks = os.path.isdir(os.path.join(a.src, msk_dir))
n_mask = 0
for im in images:
    src = os.path.join(a.src, img_dir, im[3])
    if not os.path.exists(src): sys.exit("missing image " + src)
    cid = im[2]
    if cid not in scale:
        w, h = Image.open(src).size
        scale[cid] = (w / cams[cid][1], h / cams[cid][2], w, h)
    dst = os.path.join(a.out, "images", flat(im[3]))
    if not os.path.lexists(dst): os.symlink(src, dst)
    if have_masks:
        m = os.path.join(a.src, msk_dir, os.path.splitext(im[3])[0] + ".png")
        if os.path.exists(m):
            os.makedirs(a.out + "/masks", exist_ok=True)
            dm = os.path.join(a.out, "masks", os.path.splitext(flat(im[3]))[0] + ".png")
            if not os.path.lexists(dm): os.symlink(m, dm)
            n_mask += 1

with open(a.out + "/sparse/cameras.bin", "wb") as f:
    used = sorted(scale)
    f.write(struct.pack("<Q", len(used)))
    for cid in used:
        model, w, h, p = cams[cid]; sx, sy, nw, nh = scale[cid]
        p = [p[0] * sx, p[1] * sx, p[2] * sy] if model == 0 else [p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy]
        if model == 0 and abs(sx - sy) > 1e-3 * sx: sys.exit("SIMPLE_PINHOLE with anisotropic scaling")
        f.write(struct.pack("<iiQQ", cid, model, nw, nh) + struct.pack("<" + "d" * len(p), *p))
        print("camera %d: %dx%d -> %dx%d  (scale %.4f, %.4f)  principal point offset from centre: %.1f, %.1f px"
              % (cid, w, h, nw, nh, sx, sy, p[-2] - nw / 2 if model else p[1] - nw / 2, p[-1] - nh / 2 if model else p[2] - nh / 2))

with open(a.out + "/sparse/images.bin", "wb") as f:
    f.write(struct.pack("<Q", len(images)))
    for (iid, qt, cid, name, p2), fn in zip(images, names):
        sx, sy = scale[cid][:2]
        p2["x"] *= sx; p2["y"] *= sy
        f.write(struct.pack("<i7di", iid, *qt, cid) + fn.encode() + b"\0" + struct.pack("<Q", len(p2)) + p2.tobytes())

dst = a.out + "/sparse/points3D.bin"
if not os.path.lexists(dst): os.symlink(os.path.abspath(sp + "/points3D.bin"), dst)

tr = [fn for im, fn in zip(images, names) if im[3] not in val]
te = [fn for im, fn in zip(images, names) if im[3] in val]
stem = lambda n: n.split(".")[0]
assert all(n.count(".") == 1 for n in names), "PGSR takes the part before the first dot as the image name"
json.dump({"train": [stem(n) for n in tr], "test": [stem(n) for n in te]}, open(a.out + "/split.json", "w"), indent=0)
with open(a.out + "/name_map.tsv", "w") as f:
    for im, fn in zip(images, names): f.write(fn + "\t" + im[3] + "\n")
print("%d images (%d train, %d val), %d cameras, %d masks -> %s" % (len(images), len(tr), len(te), len(scale), n_mask, a.out))
