#!/usr/bin/env python
"""Camera pack for the uniform evaluation (so the evaluation needs no COLMAP reader): validation cameras of train_2mp,
their sparse SfM depths (points with track >= 4) and the fixed list of comparison views.
usage: export_eval_pack.py <dataset_root>   -> <root>/train_2mp/eval_pack.npz"""
import os, sys
import numpy as np, pycolmap
R = sys.argv[1]; F = R + "/train_2mp"
rec = pycolmap.Reconstruction(F + "/sparse/0")
val = [l.strip() for l in open(F + "/sparse/0/test.txt") if l.strip()]
by = {im.name: im for im in rec.images.values()}
names, K, W2C, WH, pts, ptr = [], [], [], [], [], [0]
for n in val:
    im = by[n]; cam = rec.cameras[im.camera_id]; p = cam.params
    M = np.eye(4); M[:3] = im.cam_from_world.matrix()
    uvd = []
    for p2 in im.points2D:
        if not p2.has_point3D(): continue
        P = rec.points3D[p2.point3D_id]
        if P.track.length() < 4 or P.error > 1.5: continue
        xc = M[:3, :3] @ P.xyz + M[:3, 3]
        u, v = p[0] * xc[0] / xc[2] + p[2], p[1] * xc[1] / xc[2] + p[3]
        if xc[2] > 0.05 and 0 <= u < cam.width and 0 <= v < cam.height: uvd.append((u, v, xc[2]))
    names.append(n); K.append([p[0], p[1], p[2], p[3]]); W2C.append(M); WH.append([cam.width, cam.height]); pts += uvd; ptr.append(len(pts))
groups = sorted({n.split("/")[0] for n in names})
views = []                                           # comparison views: spread over the camera groups, deterministic
for g in groups:
    gi = [i for i, n in enumerate(names) if n.startswith(g + "/")]
    views += [gi[len(gi) // 2]]
views = sorted(set(views))[:12]
np.savez(F + "/eval_pack.npz", names=np.array(names), K=np.array(K), w2c=np.array(W2C), wh=np.array(WH), uvd=np.array(pts, np.float32).reshape(-1, 3), ptr=np.array(ptr), views=np.array(views))
print("eval pack: %d validation cameras, %d sparse depth samples, %d comparison views" % (len(names), len(pts), len(views)))
