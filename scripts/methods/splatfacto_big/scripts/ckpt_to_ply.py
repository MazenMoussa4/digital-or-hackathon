#!/usr/bin/env python
"""Standalone fallback: nerfstudio splatfacto checkpoint (step-*.ckpt) -> standard 3DGS PLY (same layout as train_driver.py).
Valid only for runs whose dataparser transform is the identity with scale 1 (checked in frame_check_train.json), so the
coordinates are the dataset frame.   usage: ckpt_to_ply.py <step-XXXXXXXXX.ckpt> <out.ply>   (CPU is enough)"""
import sys
import numpy as np
import torch

ck = torch.load(sys.argv[1], map_location="cpu")
p = {k.split(".")[-1]: v for k, v in ck["pipeline"].items() if k.startswith("_model.gauss_params.")}
n = p["means"].shape[0]
cols = [p["means"], torch.zeros_like(p["means"]), p["features_dc"].reshape(n, 3), p["features_rest"].permute(0, 2, 1).reshape(n, -1),
        p["opacities"].reshape(n, 1), p["scales"], p["quats"]]
data = torch.cat([c.float() for c in cols], 1).numpy()
ok = np.isfinite(data).all(1); data = np.ascontiguousarray(data[ok]).astype("<f4")
k = p["features_rest"].shape[1] * 3
names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + ["f_rest_%d" % i for i in range(k)] \
    + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
with open(sys.argv[2], "wb") as f:
    f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(data)
             + "".join("property float %s\n" % q for q in names) + "end_header\n").encode("ascii"))
    f.write(data.tobytes())
print("step %s: %d Gaussians (%d non-finite dropped) -> %s" % (ck.get("step"), len(data), (~ok).sum(), sys.argv[2]))
