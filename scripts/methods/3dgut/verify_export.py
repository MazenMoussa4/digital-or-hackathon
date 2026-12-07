#!/usr/bin/env python
"""Check the outputs of run_full.sh (CPU): usage  python verify_export.py <OUT> <DS>"""
import json
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from plyfile import PlyData

OmegaConf.register_new_resolver("int_list", lambda l: [int(x) for x in l], replace=True)
from threedgrut.datasets.utils import read_colmap_points3D_binary  # noqa: E402

out, ds = sys.argv[1], sys.argv[2]
for f in ("export/model.ply", "export/native/ckpt_best.pt", "export/native/config.yaml", "export/native/export_info.json",
          "train_metrics.json", "train.log"):
    assert os.path.getsize(os.path.join(out, f)) > 0, f
    print(f"  {f}: {os.path.getsize(os.path.join(out, f)) / 1e6:.2f} MB")
metrics = json.load(open(os.path.join(out, "train_metrics.json")))
for m in metrics:
    assert set(m) == {"step", "psnr", "ssim", "lpips", "elapsed_s", "num_gaussians"}, m
    print("  ", m)
info = json.load(open(os.path.join(out, "export/native/export_info.json")))
print("  best_step", info["best_step"], "last_step", info["last_step"], "stopped_early", info["stopped_early"], "|", info["stop_reason"])
assert info["best_step"] == max(metrics, key=lambda m: m["psnr"])["step"] or os.environ.get("GUT3D_TEST_KEEP_FIRST_BEST") == "1"

v = PlyData.read(os.path.join(out, "export/model.ply"))["vertex"]
names = [p.name for p in v.properties]
expected = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)] + \
    ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
assert names == expected, names
assert all(str(p.val_dtype) in ("f4", "float32") for p in v.properties), [p.val_dtype for p in v.properties]
xyz = np.stack([v["x"], v["y"], v["z"]], 1)
print(f"  PLY: {len(xyz)} Gaussians, {len(names)} float32 properties in the Inria 3DGS order; all finite: {all(np.isfinite(v[n]).all() for n in names)}")

ck = torch.load(os.path.join(out, "export/native/ckpt_best.pt"), map_location="cpu", weights_only=False)
assert int(ck["global_step"]) == info["best_step"], (ck["global_step"], info["best_step"])
pos = ck["positions"].detach().numpy()
assert pos.shape == xyz.shape and np.abs(pos - xyz).max() == 0, "PLY positions differ from the native best checkpoint"
print(f"  PLY positions are identical to export/native/ckpt_best.pt (step {int(ck['global_step'])}); normalize_world_space =", ck["config"].dataset.normalize_world_space)

pts, _, _ = read_colmap_points3D_binary(os.path.join(ds, "sparse/0/points3D.bin"))
q = [1, 50, 99]
print("  COLMAP points3D percentiles 1/50/99 (x,y,z):", np.percentile(pts, q, axis=0).round(3).tolist())
print("  PLY positions     percentiles 1/50/99 (x,y,z):", np.percentile(xyz, q, axis=0).round(3).tolist())
lo, hi = np.percentile(pts, [0.5, 99.5], axis=0)
inside = ((xyz > lo - 0.5) & (xyz < hi + 0.5)).all(1).mean()
print(f"  fraction of PLY positions inside the COLMAP point bounds (+0.5): {inside:.3f}")
assert inside > 0.8
print("VERIFY OK", out)
