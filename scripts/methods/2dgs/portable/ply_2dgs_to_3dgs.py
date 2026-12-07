#!/usr/bin/env python
"""Convert a 2DGS point_cloud.ply (two scales per surfel) into a standard 3DGS PLY (three scales).

The surfel normal is the third column of the rotation matrix, so a third, very small scale along that axis
gives a flat 3D Gaussian with the same footprint. Field order follows the Inria 3DGS convention
(x y z nx ny nz f_dc_* f_rest_* opacity scale_0..2 rot_0..3), all float32, activations unchanged
(log scale, logit opacity).

usage: ply_2dgs_to_3dgs.py <in.ply> <out.ply> [thickness in scene units, default 1e-4]
"""
import sys
import numpy as np
from plyfile import PlyData, PlyElement

src, dst = sys.argv[1], sys.argv[2]
thickness = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
v = PlyData.read(src)["vertex"].data
names = v.dtype.names
assert "scale_1" in names and "scale_2" not in names, "input is not a 2DGS PLY (expects scale_0, scale_1 only)"
out_names = []
for n in names:
    out_names.append(n)
    if n == "scale_1":
        out_names.append("scale_2")
out = np.empty(len(v), dtype=[(n, "f4") for n in out_names])
for n in names:
    out[n] = v[n]
out["scale_2"] = np.log(thickness)
PlyData([PlyElement.describe(out, "vertex")]).write(dst)
print("wrote %s: %d Gaussians, fields: %s" % (dst, len(out), " ".join(n for n in out_names if not n.startswith("f_rest"))))
