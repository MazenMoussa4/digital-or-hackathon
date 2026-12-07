#!/usr/bin/env python
"""Measure the operating-table top in the model and derive the metric scale factor from its measured length.
usage: table_scale.py <out_dir> <true_length_m> <seed_x> <seed_y> <cloud.ply> [<cloud2.ply> ...]
Per cloud: points within 2.2 m (xy) of the seed, tabletop height = densest horizontal layer in 0.6-1.2 m, slab +-4 cm,
DBSCAN on the slab, the largest cluster = tabletop; length/width = 0.5-99.5 % extent along its principal axes."""
import json, os, sys
import numpy as np, open3d as o3d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plyio import read_ply
out, L_true, sx, sy = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); os.makedirs(out, exist_ok=True)
res = []; fig, axs = plt.subplots(1, len(sys.argv) - 5, figsize=(7 * (len(sys.argv) - 5), 7), squeeze=False)
for k, path in enumerate(sys.argv[5:]):
    v = read_ply(path); P = np.stack([v["x"], v["y"], v["z"]], 1).astype(float)
    if "opacity" in v.dtype.names: P = P[1 / (1 + np.exp(-v["opacity"])) > 0.1]
    P = P[np.hypot(P[:, 0] - sx, P[:, 1] - sy) < 2.2]
    h, e = np.histogram(P[:, 2], bins=60, range=(0.6, 1.2)); zt = e[np.argmax(h)] + 0.005
    S = P[np.abs(P[:, 2] - zt) < 0.04]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(S)); cl = np.asarray(pc.cluster_dbscan(eps=0.05, min_points=8))
    best = np.bincount(cl[cl >= 0]).argmax(); T = S[cl == best][:, :2]
    c = T.mean(0); w, V = np.linalg.eigh(np.cov((T - c).T)); a = V[:, 1]; b = V[:, 0]
    pa, pb = (T - c) @ a, (T - c) @ b
    L = np.percentile(pa, 99.5) - np.percentile(pa, 0.5); W = np.percentile(pb, 99.5) - np.percentile(pb, 0.5)
    r = dict(cloud=os.path.abspath(path), slab_points=int(len(S)), tabletop_points=int(len(T)), tabletop_z_m=round(float(zt), 3),
             length_model=round(float(L), 4), width_model=round(float(W), 4), axis_deg=round(float(np.degrees(np.arctan2(a[1], a[0])) % 180), 1),
             centre_xy=np.round(c, 3).tolist(), scale_factor=round(L_true / float(L), 4))
    res.append(r); ax = axs[0, k]; ax.scatter(S[:, 0], S[:, 1], s=0.5, c="0.7"); ax.scatter(T[:, 0], T[:, 1], s=0.8, c="k")
    for sgn in (-1, 1):
        ax.plot(*np.c_[c + a * np.percentile(pa, 99.5 if sgn > 0 else 0.5) - b * W / 2, c + a * np.percentile(pa, 99.5 if sgn > 0 else 0.5) + b * W / 2], c="r")
    ax.set_aspect("equal"); ax.set_title("%s\ntabletop z=%.2f  length %.3f  width %.3f (model units) -> scale %.4f" % (os.path.basename(path), zt, L, W, L_true / L), fontsize=9)
fig.savefig(out + "/table_scale.png", dpi=110, bbox_inches="tight")
json.dump(dict(true_length_m=L_true, measurements=res), open(out + "/table_scale.json", "w"), indent=1)
for r in res: print(r)
