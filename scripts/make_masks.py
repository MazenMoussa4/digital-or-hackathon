#!/usr/bin/env python
"""Per-image training masks (255 = use, 0 = ignore) for the original (distorted) dataset images.

Sources of masked pixels
  1. wall openings (window, open door) from openings.json: every pixel whose viewing ray leaves the room through an
     opening rectangle (enlarged by pad_m) is masked. Exact for any camera model; no occlusion test (objects standing
     in front of an opening are masked with it - documented limitation of mask set v1).
  2. manual polygons (people, photographer's shoes) from a JSON file {image: [[[x, y], ...], ...]} in full-resolution pixels.

usage: make_masks.py <aligned_dir> <out_masks_dir> [manual_polygons.json] [group]
Only images with at least one masked pixel get a mask file; mask_index.csv lists them with the masked fraction.
"""
import csv, json, os, sys
import numpy as np, pycolmap, cv2
from common import DS

d, out = sys.argv[1], sys.argv[2]
manual = json.load(open(sys.argv[3])) if len(sys.argv) > 3 and sys.argv[3] != "-" else {}
only = sys.argv[4] if len(sys.argv) > 4 else None
SUB = 8
rec = pycolmap.Reconstruction(d + "/sparse")
op = json.load(open(d + "/openings.json")); pad = op["pad_m"]
man = {r["image"][len("images/"):]: r for r in csv.DictReader(open(DS + "/manifest.csv"))}
rays = {}
for cid, cam in rec.cameras.items():
    w, h = cam.width // SUB, cam.height // SUB
    u, v = np.meshgrid((np.arange(w) + 0.5) * SUB, (np.arange(h) + 0.5) * SUB)
    xy = cam.cam_from_img(np.stack([u.ravel(), v.ravel()], 1))
    rays[cid] = (np.concatenate([xy, np.ones((len(xy), 1))], 1), w, h)
rows = []
for im in sorted(rec.images.values(), key=lambda i: i.name):
    if only and man[im.name]["group"] != only: continue
    r, w, h = rays[im.camera_id]
    c = im.projection_center(); D = r @ im.cam_from_world.rotation.matrix()          # camera rays in the world frame (row vectors)
    m = np.zeros(len(r), bool)
    for o in op["openings"]:
        if man[im.name]["session"] not in o["apply_sessions"]: continue
        a = o["axis"]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (o["coord"] - c[a]) / D[:, a]
        hu = c[o["u_axis"]] + s * D[:, o["u_axis"]]; hv = c[o["v_axis"]] + s * D[:, o["v_axis"]]
        m |= (s > 0) & (hu > o["u_range"][0] - pad) & (hu < o["u_range"][1] + pad) & (hv > o["v_range"][0] - pad) & (hv < o["v_range"][1] + pad)
    cam = rec.cameras[im.camera_id]
    full = None
    if m.any():
        full = cv2.resize(m.reshape(h, w).astype(np.uint8) * 255, (cam.width, cam.height), interpolation=cv2.INTER_LINEAR) > 96
    if im.name in manual:
        if full is None: full = np.zeros((cam.height, cam.width), bool)
        mm = np.zeros((cam.height, cam.width), np.uint8)
        for poly in manual[im.name]: cv2.fillPoly(mm, [np.array(poly, np.int32)], 255)
        full |= mm > 0
    if full is None or not full.any(): continue
    p = out + "/" + os.path.splitext(im.name)[0] + ".png"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cv2.imwrite(p, np.where(full, 0, 255).astype(np.uint8), [cv2.IMWRITE_PNG_BILEVEL, 1])
    rows.append((im.name, round(float(full.mean()), 4), int(im.name in manual)))
with open(out + "/mask_index%s.csv" % ("_" + only if only else ""), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["image", "masked_fraction", "manual_polygon"]); w.writerows(rows)
print("masks written: %d images%s | mean masked fraction of those %.3f" % (len(rows), " (" + only + ")" if only else "", np.mean([r[1] for r in rows]) if rows else 0))
