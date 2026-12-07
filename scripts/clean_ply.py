#!/usr/bin/env python
"""Conservative cleaning of a Gaussian PLY in the aligned metric room frame. The input file is never changed.
usage: clean_ply.py <in.ply> <room_bounds.json> <out.ply>
Removed (each rule only catches clearly invalid Gaussians):
  outside   centre more than MARGIN outside the room box (below the floor counts: mirror ghosts of reflections)
  invisible opacity below 0.005
  oversized largest axis above 1.5 m
  needle    largest axis above 0.4 m and more than 60x the middle axis
  isolated  mean distance to the 6 nearest neighbours above 0.25 m (free-floating specks)
CLEAN_KEEP_BELOW_FLOOR=1 keeps Gaussians below the floor (glossy-floor reflections; removing them cost 2DGS 2.8 dB PSNR).
Writes <out.ply> and <out>.json with the counts."""
import json, sys
import numpy as np
from scipy.spatial import cKDTree
from plyio import read_ply, write_ply

src, bj, dst = sys.argv[1:4]
v = read_ply(src); J = json.load(open(bj)); B = J["bounds"]; mg = float(J.get("recommended_margin", 0.3))
xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
op = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
sn = [k for k in v.dtype.names if k.startswith("scale_")]
sc = np.sort(np.exp(np.stack([v[k] for k in sn], 1).astype(np.float64)), axis=1)
zmax = B["z_max"] + (mg if J.get("ceiling_observed", True) else 1.0)
r = {}
import os
KEEP_BELOW = os.environ.get("CLEAN_KEEP_BELOW_FLOOR", "0") == "1"   # opt-in: keep mirror Gaussians of glossy-floor reflections (view quality)
r["outside"] = (xyz[:, 0] < B["x_min"] - mg) | (xyz[:, 0] > B["x_max"] + mg) | (xyz[:, 1] < B["y_min"] - mg) | (xyz[:, 1] > B["y_max"] + mg) | ((xyz[:, 2] < -mg) & (not KEEP_BELOW)) | (xyz[:, 2] > zmax)
r["invisible"] = op < 0.005
r["oversized"] = sc[:, -1] > 1.5
r["needle"] = (sc[:, -1] > 0.4) & (sc[:, -1] > 60 * np.maximum(sc[:, -2] if sc.shape[1] > 2 else sc[:, 0], 1e-6)) if sc.shape[1] > 2 else np.zeros(len(v), bool)
keep0 = ~(r["outside"] | r["invisible"] | r["oversized"] | r["needle"])
iso = np.zeros(len(v), bool)
idx = np.where(keep0)[0]
if len(idx) > 10:
    d, _ = cKDTree(xyz[idx]).query(xyz[idx], k=7, workers=-1)
    iso[idx[d[:, 1:].mean(1) > 0.25]] = True
r["isolated"] = iso
rm = np.zeros(len(v), bool); rep = {}
for k in ("outside", "invisible", "oversized", "needle", "isolated"):
    rep[k] = int((r[k] & ~rm).sum()); rm |= r[k]
write_ply(dst, v[~rm])
rep.update(keep_below_floor=KEEP_BELOW, input=int(len(v)), kept=int((~rm).sum()), removed=int(rm.sum()), removed_fraction=float(rm.mean()), margin_m=mg,
           opacity_mass_removed=float(op[rm].sum() / max(op.sum(), 1e-9)), outside_fraction_before=float(r["outside"].mean()))
json.dump(rep, open(dst[:-4] + ".json", "w"), indent=1)
print("clean %s: %d -> %d Gaussians (removed %.2f%%: %s)" % (src.split("/")[-1], len(v), rep["kept"], 100 * rep["removed_fraction"], {k: rep[k] for k in ("outside", "invisible", "oversized", "needle", "isolated")}))
