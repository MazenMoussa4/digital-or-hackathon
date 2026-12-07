#!/usr/bin/env python
"""Export a standard 3DGS PLY in the exact Inria property layout from a gsplat simple_trainer checkpoint.

Layout (binary little endian, float32): x y z nx ny nz f_dc_0..2 f_rest_0..(3K-1) opacity scale_0..2 rot_0..3
with the Inria conventions: f_rest channel-first (all R coefficients, then G, then B), opacity = logit, scale = log,
rot = quaternion w x y z (not normalised), normals = 0. gsplat's own exporter writes the same values but omits
nx ny nz. Rows with NaN/Inf are dropped. Only for runs without --app_opt (SH colours).
Coordinates are those used in training: train with --no-normalize-world-space to stay in the dataset frame.

usage: ckpt_to_ply.py <ckpt.pt> <out.ply> [export_info.json]
"""
import json, sys
import numpy as np
import torch

ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
s = ckpt["splats"]
assert "sh0" in s, "checkpoint has no SH colours (trained with --app_opt?)"
n = len(s["means"])
sh0 = s["sh0"].reshape(n, 3).numpy()                                   # [N,1,3] -> f_dc_0..2
shN = s["shN"].permute(0, 2, 1).reshape(n, -1).numpy()                 # [N,K,3] -> channel-first, as Inria
cols = [s["means"].numpy(), np.zeros((n, 3), np.float32), sh0, shN, s["opacities"].reshape(n, 1).numpy(),
        s["scales"].numpy(), s["quats"].numpy()]
data = np.concatenate([c.astype(np.float32) for c in cols], axis=1)
ok = np.isfinite(data).all(axis=1)
data = np.ascontiguousarray(data[ok]).astype("<f4")
names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + ["f_rest_%d" % i for i in range(shN.shape[1])] \
    + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
assert data.shape[1] == len(names)
with open(sys.argv[2], "wb") as f:
    f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(data)
             + "".join("property float %s\n" % p for p in names) + "end_header\n").encode("ascii"))
    f.write(data.tobytes())
info = {"method": "gsplat_mcmc", "gsplat": "1.5.3", "step": int(ckpt["step"]) + 1, "num_gaussians": int(len(data)),
        "dropped_non_finite": int((~ok).sum()), "sh_degree": int(round((shN.shape[1] // 3 + 1) ** 0.5)) - 1,
        "coordinates": "dataset (no normalisation)",
        "layout": "x y z nx ny nz f_dc_0..2 f_rest_* opacity(logit) scale_0..2(log) rot_0..3(wxyz)"}
if len(sys.argv) > 3:
    json.dump(info, open(sys.argv[3], "w"), indent=1)
print("step %d: wrote %s with %d Gaussians (%d non-finite dropped), SH degree %d" % (
    info["step"], sys.argv[2], info["num_gaussians"], info["dropped_non_finite"], info["sh_degree"]))
