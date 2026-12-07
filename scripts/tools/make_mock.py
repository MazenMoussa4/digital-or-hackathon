"""Fake raw inputs (I3 scene_raw.ply + I4 objects_raw.json) for an OR-like room, in a random-ish
'COLMAP' frame (tilted, scaled, shifted), so align.py can be built and tested before real data.

    py scripts/tools/make_mock.py            # writes data/recon/scene_raw.ply, data/seg/objects_raw.json
"""
import json
from pathlib import Path

import numpy as np

from align import C0, quat_from_matrix, quat_mul, write_ply

S_RAW = 0.37
_ax = np.array([1.0, 0.3, 0.2]) / np.linalg.norm([1.0, 0.3, 0.2])
_K = np.array([[0, -_ax[2], _ax[1]], [_ax[2], 0, -_ax[0]], [-_ax[1], _ax[0], 0]])
R_RAW = np.eye(3) + np.sin(np.radians(110)) * _K + (1 - np.cos(np.radians(110))) * _K @ _K
T_RAW = np.array([0.5, -1.2, 2.0])
OBJECTS = [  # world truth, same as the I5 example
    {"id": "or_table", "label": "OR table", "center": [0, 0, 0.45], "size": [2.0, 0.6, 0.9], "yaw_deg": 0, "confidence": 0.9},
    {"id": "lamp_1", "label": "surgical lamp", "center": [0.3, 0.5, 2.1], "size": [0.7, 0.7, 0.3], "yaw_deg": 0, "confidence": 0.7},
]


def grid(a, b, step):
    u, w = np.meshgrid(np.arange(*a, step), np.arange(*b, step))
    return u.ravel(), w.ravel()


def world_scene(rng):
    parts = []  # (xyz, rgb, opacity_logit)
    x, y = grid((-4, 4), (-3, 3), 0.05)
    parts.append((np.c_[x, y, rng.normal(0, 0.003, len(x))], (0.6, 0.6, 0.6), 2.0))  # floor
    for sx in (-4, 4):
        y, z = grid((-3, 3), (0, 3), 0.1)
        parts.append((np.c_[np.full_like(y, sx), y, z], (0.7, 0.85, 0.75), 2.0))  # walls
    for sy in (-3, 3):
        x, z = grid((-4, 4), (0, 3), 0.1)
        parts.append((np.c_[x, np.full_like(x, sy), z], (0.7, 0.85, 0.75), 2.0))
    for o, rgb in zip(OBJECTS, [(0.2, 0.3, 0.6), (0.95, 0.95, 0.95)]):  # box surfaces
        u = rng.uniform(-1, 1, (4000, 3))
        i = np.abs(u).argmax(1)
        u[np.arange(len(u)), i] = np.sign(u[np.arange(len(u)), i])
        parts.append((u * np.array(o["size"]) / 2 + o["center"], rgb, 2.0))
    parts.append((rng.uniform([-4, -3, 0], [4, 3, 3], (300, 3)), (1, 0, 1), -3.0))  # floaters, transparent

    xyz = np.concatenate([p[0] for p in parts])
    names = ["x", "y", "z", "nx", "ny", "nz", *[f"f_dc_{i}" for i in range(3)], *[f"f_rest_{i}" for i in range(45)],
             "opacity", *[f"scale_{i}" for i in range(3)], *[f"rot_{i}" for i in range(4)]]
    v = np.zeros(len(xyz), [(n, "<f4") for n in names])
    v["x"], v["y"], v["z"] = xyz.T
    k = 0
    for p, rgb, op in parts:
        sl = slice(k, k + len(p))
        for i in range(3):
            v[f"f_dc_{i}"][sl] = (rgb[i] - 0.5) / C0
        v["opacity"][sl] = op
        k += len(p)
    for i in range(3):
        v[f"scale_{i}"] = np.log(0.02)
    v["rot_0"] = 1.0
    v["f_rest_0"] = rng.normal(0, 0.05, len(v))
    return v


def to_raw(v):
    """world -> raw: raw = S_RAW * R_RAW @ world + T_RAW (rotations and log-scales follow)."""
    out = v.copy()
    xyz = np.stack([v["x"], v["y"], v["z"]], 1) @ R_RAW.T * S_RAW + T_RAW
    out["x"], out["y"], out["z"] = xyz.T
    q = quat_mul(quat_from_matrix(R_RAW), np.stack([v[f"rot_{i}"] for i in range(4)], 1))
    for i in range(4):
        out[f"rot_{i}"] = q[:, i]
    for i in range(3):
        out[f"scale_{i}"] += np.log(S_RAW)
    objs = [dict(o, center=(S_RAW * R_RAW @ o["center"] + T_RAW).round(4).tolist(),
                 size=(np.array(o["size"]) * S_RAW).round(4).tolist()) for o in OBJECTS]
    return out, objs


if __name__ == "__main__":
    raw, objs = to_raw(world_scene(np.random.default_rng(0)))
    Path("data/recon").mkdir(parents=True, exist_ok=True)
    Path("data/seg").mkdir(parents=True, exist_ok=True)
    write_ply("data/recon/scene_raw.ply", raw)
    Path("data/seg/objects_raw.json").write_text(json.dumps(objs, indent=2))
    print(f"wrote data/recon/scene_raw.ply ({len(raw)} gaussians), data/seg/objects_raw.json")
