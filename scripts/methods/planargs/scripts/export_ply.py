#!/usr/bin/env python
"""Write a PlanarGS point_cloud.ply as a Brush-compatible standard 3DGS PLY.

PlanarGS stores ordinary 3D Gaussians with the Inria property layout (x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity
scale_0..2 rot_0..3, float32, log scales, logit opacity) in the COLMAP = dataset frame, but its scale loss drives the
smallest scale of every Gaussian towards zero (flat Gaussians). Here: Gaussians with a non-finite value are dropped,
log scales are clamped to >= log(min_scale) (default 1e-4 scene units, the same thickness as the 2DGS converter), so no
covariance is numerically singular; all other values and the coordinates are unchanged.
usage: export_ply.py <src.ply> <dst.ply> [min_scale]"""
import os, sys
import numpy as np
from plyfile import PlyData, PlyElement

src, dst = sys.argv[1], sys.argv[2]
min_scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
v = PlyData.read(src)["vertex"].data
names = v.dtype.names
need = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
missing = [n for n in need if n not in names]
assert not missing, "missing properties: %s" % missing
a = np.stack([v[n].astype(np.float32) for n in names], axis=1)
ok = np.isfinite(a).all(axis=1)
out = np.empty(int(ok.sum()), dtype=[(n, "f4") for n in names])
for n in names:
    out[n] = v[n][ok]
lo = np.float32(np.log(min_scale))
n_clamped = 0
for n in ("scale_0", "scale_1", "scale_2"):
    n_clamped += int((out[n] < lo).sum())
    out[n] = np.maximum(out[n], lo)
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
PlyData([PlyElement.describe(out, "vertex")]).write(dst + ".tmp")
os.replace(dst + ".tmp", dst)
print("export: %d Gaussians written, %d dropped as non-finite, %d scale values clamped to >= %g -> %s"
      % (len(out), int((~ok).sum()), n_clamped, min_scale, dst))
