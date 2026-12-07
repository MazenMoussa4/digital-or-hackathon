#!/usr/bin/env python
"""Uniformly scale a 3DGS Gaussian PLY about the origin: positions x s, log-scales + ln(s); rotations, opacity, colours unchanged.
usage: scale_gaussians.py <in.ply> <out.ply> <scale_factor>"""
import sys, numpy as np
src, dst, s = sys.argv[1], sys.argv[2], float(sys.argv[3])
with open(src, "rb") as f:
    head = b""
    while not head.endswith(b"end_header\n"): head += f.readline()
    hdr = head.decode().splitlines(); assert "format binary_little_endian 1.0" in hdr
    n = int([l for l in hdr if l.startswith("element vertex")][0].split()[2])
    props = [l.split() for l in hdr if l.startswith("property")]
    tmap = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}
    dt = np.dtype([(p[2], tmap[p[1]]) for p in props]); v = np.fromfile(f, dtype=dt, count=n)
assert len(v) == n
for k in ("x", "y", "z"): v[k] *= s
for k in dt.names:
    if k.startswith("scale_"): v[k] += np.log(s)
with open(dst, "wb") as f:
    f.write(head.replace(b"format binary_little_endian 1.0\n", ("format binary_little_endian 1.0\ncomment metric: dataset frame x %.4f (table-length scale)\n" % s).encode(), 1))
    v.tofile(f)
print("scaled %d Gaussians by %.4f -> %s" % (n, s, dst))
