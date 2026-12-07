#!/usr/bin/env python
"""Copy a PGSR point_cloud.ply to the export location; Gaussians with a non-finite value are dropped (count is printed).
The property layout (standard 3DGS: x y z nx ny nz f_dc_* f_rest_* opacity scale_* rot_*) and the coordinates are unchanged.
usage: export_ply.py <src.ply> <dst.ply>"""
import os, sys
import numpy as np
from plyfile import PlyData, PlyElement
src, dst = sys.argv[1], sys.argv[2]
v = PlyData.read(src)["vertex"].data
a = v.view(np.float32).reshape(len(v), -1)          # all properties are float32
ok = np.isfinite(a).all(axis=1)
PlyData([PlyElement.describe(v[ok], "vertex")]).write(dst + ".tmp")
os.replace(dst + ".tmp", dst)
print("export: %d Gaussians written, %d dropped as non-finite -> %s" % (int(ok.sum()), int((~ok).sum()), dst))
