#!/usr/bin/env python
"""Rescale a COLMAP model reconstructed from the full-resolution database so that it matches the 2 MP images
(same integer factor per camera as make_2mp.py: long edge / 1920, rounded). Needs pycolmap >= 3.11.
usage: rescale_model.py <model_in> <model_out>"""
import os, sys
import pycolmap
rec = pycolmap.Reconstruction(sys.argv[1]); os.makedirs(sys.argv[2], exist_ok=True)
fac = {cid: max(1, int(round(max(c.width, c.height) / 1920.0))) for cid, c in rec.cameras.items()}
for im in rec.images.values():
    k = fac[im.camera_id]
    if k > 1:
        for p in im.points2D: p.xy = p.xy / k
for cid, c in rec.cameras.items():
    w, h = int(round(c.width / fac[cid])), int(round(c.height / fac[cid]))
    print("camera %d %s %dx%d -> %dx%d" % (cid, c.model.name, c.width, c.height, w, h)); c.rescale(w, h)
rec.write(sys.argv[2])
