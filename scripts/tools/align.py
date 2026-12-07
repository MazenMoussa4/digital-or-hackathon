"""Align a raw 3DGS splat (I3) to the OR world frame and write a release bundle (I5).

World frame (I0, REP-103): meters, Z up, origin on the floor under the OR table center,
X along the table's long axis.

    py scripts/tools/align.py data/recon/scene_raw.ply release/v1 \
        --objects data/seg/objects_raw.json --robot assets/robot --table-length 2.0

Without --objects: floor is leveled, origin = scene median, no yaw.
Without --table-length/--scale: scale stays 1 (raw COLMAP units, NOT meters).
"""
import argparse
import json
import re
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

C0 = 0.28209479177387814  # SH degree-0 constant
PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
             "char": "i1", "int8": "i1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
             "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4"}
PLY_NAMES = {"f4": "float", "f8": "double", "u1": "uchar", "i1": "char", "i2": "short", "u2": "ushort",
             "i4": "int", "u4": "uint"}


def read_ply(path):
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        n, props = 0, []
        while (line := f.readline().decode("ascii").strip()) != "end_header":
            w = line.split()
            if not w or w[0] == "comment":
                continue
            if w[0] == "format" and w[1] != "binary_little_endian":
                raise ValueError(f"{path}: only binary_little_endian PLY supported, got {w[1]}")
            if w[0] == "element":
                if w[1] != "vertex":
                    raise ValueError(f"{path}: unexpected element '{w[1]}' (3DGS PLY has only vertex)")
                n = int(w[2])
            if w[0] == "property":
                props.append((w[2], "<" + PLY_TYPES[w[1]]))
        return np.fromfile(f, dtype=np.dtype(props), count=n)


def write_ply(path, v):
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(v)}"]
    head += [f"property {PLY_NAMES[v.dtype[k].str[1:]]} {k}" for k in v.dtype.names]
    with open(path, "wb") as f:
        f.write(("\n".join(head + ["end_header"]) + "\n").encode("ascii"))
        v.tofile(f)


def xyz_of(v):
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)


def quat_from_matrix(R):
    """Rotation matrix -> quaternion (w, x, y, z). Bar-Itzhack, robust for any angle."""
    K = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], R[1, 0] + R[0, 1], R[2, 0] + R[0, 2], R[2, 1] - R[1, 2]],
        [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], R[2, 1] + R[1, 2], R[0, 2] - R[2, 0]],
        [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], R[1, 0] - R[0, 1]],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3
    x, y, z, w = np.linalg.eigh(K)[1][:, -1]
    return np.array([w, x, y, z])


def quat_mul(a, b):
    """a: single quaternion (w,x,y,z), b: (N,4). Returns a*b."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def rot_between(a, b):
    """Smallest rotation taking direction a onto direction b."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    c = a @ b
    if c < -0.999999:  # opposite: 180 deg about any perpendicular axis
        ax = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        ax /= np.linalg.norm(ax)
        return 2 * np.outer(ax, ax) - np.eye(3)
    v = np.cross(a, b)
    V = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + V + V @ V / (1 + c)


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fit_floor(xyz, up=None, iters=500, seed=0, normal=None):
    """RANSAC the biggest plane (optionally within 30 deg of an `up` hint). Returns unit normal n
    pointing into the room and offset d (n.p = d on the floor).
    With `normal` (trusted up, e.g. from cameras held at constant height) only the floor height is searched."""
    rng = np.random.default_rng(seed)
    p = xyz[rng.choice(len(xyz), min(len(xyz), 50000), replace=False)]
    lo, hi = np.percentile(p, [5, 95], axis=0)
    tol = 0.01 * np.linalg.norm(hi - lo)  # ponytail: 1% of scene size; tighten if floor picks up clutter
    if normal is not None:
        n = np.asarray(normal, float) / np.linalg.norm(normal)
        return (n, *_lowest_layer(p, n, tol)[1:])
    up = None if up is None else np.asarray(up, float) / np.linalg.norm(up)
    best = None
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        if up is not None and abs(n @ up) < np.cos(np.radians(30)):
            continue
        inl = np.abs((p - a) @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None:
        raise RuntimeError("no floor plane found (check --up hint)")
    q = p[best]
    m = q.mean(0)
    n = np.linalg.svd(q - m)[2][-1]
    # Room is above the floor. With a hint, trust the hint; otherwise most of the scene must be on the + side.
    if (up is not None and n @ up < 0) or (up is None and np.median((p - m) @ n) < 0):
        n = -n
    # The biggest level plane is often a tabletop: take the lowest well-supported layer parallel to it,
    # then refine its tilt from that layer's own points.
    q = _lowest_layer(p, n, tol)[0]
    m = q.mean(0)
    n2 = np.linalg.svd(q - m)[2][-1]
    n = n2 if n2 @ n > 0 else -n2
    return n, m @ n, len(q) / len(p)


def _lowest_layer(p, n, tol):
    """Points of the lowest well-supported layer along n, its offset (n.p) and inlier fraction."""
    # ponytail: 15% of the biggest layer; lower it if a sparse floor gets skipped
    h = p @ n
    c, e = np.histogram(h, np.arange(h.min(), h.max() + tol, tol))
    low = next(i for i in range(len(c)) if c[i] >= 0.15 * c.max() and c[i] == c[max(0, i - 2):i + 3].max())
    sel = np.abs(h - (e[low] + e[low + 1]) / 2) < tol
    return p[sel], float(np.median(h[sel])), sel.mean()


def quat_to_matrix(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_colmap_cameras(sparse):
    """Camera centers and 'up' directions (image -y) in the reconstruction frame, from COLMAP images.bin.
    Splat trainers (Brush, gsplat, Postshot) keep the COLMAP frame, so these line up with the raw splat."""
    centers, ups = [], []
    with open(Path(sparse) / "images.bin", "rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            _, qw, qx, qy, qz, tx, ty, tz, _ = struct.unpack("<I7dI", f.read(64))
            while f.read(1) != b"\0":  # image name
                pass
            f.seek(24 * struct.unpack("<Q", f.read(8))[0], 1)  # skip 2D points
            Rc = quat_to_matrix(qw, qx, qy, qz)
            centers.append(-Rc.T @ [tx, ty, tz])
            ups.append(Rc.T @ [0, -1, 0])
    return np.array(centers), np.array(ups)


def solve(v, table=None, table_length=None, scale=None, up=None, cams=None, camera_height=None):
    """Find R, t, s with world = s * (R @ raw + t). Returns (R, t, s, info).
    cams = (centers, ups) from read_colmap_cameras: gives up (if not set) and, with camera_height, the scale."""
    xyz = xyz_of(v)
    normal = None
    if cams is not None and up is None:
        up = cams[1].mean(0)  # people hold phones upright: average image-up is world up
    if cams is not None and camera_height:
        # Constant capture height: camera centers lie on a level plane, so its normal IS world up.
        c = cams[0] - cams[0].mean(0)
        sv, vt = np.linalg.svd(c, full_matrices=False)[1:]
        if sv[1] > 0.2 * sv[0]:  # cameras spread in 2D, not a single straight line
            normal = vt[-1] if vt[-1] @ cams[1].mean(0) > 0 else -vt[-1]
    solid = v["opacity"] > 0 if "opacity" in v.dtype.names else slice(None)  # transparent floaters fake planes
    n, d, frac = fit_floor(xyz[solid], up, normal=normal)
    R = rot_between(n, [0, 0, 1])
    t = np.array([0.0, 0.0, -d])
    p = xyz @ R.T + t  # leveled, floor at z=0, still raw units
    info = {"floor_inlier_frac": round(float(frac), 3)}
    if cams is not None:
        h = (cams[0] @ R.T + t)[:, 2]
        info["camera_height_raw_p10_p50_p90"] = np.percentile(h, [10, 50, 90]).round(3).tolist()
        if camera_height and scale is None and not table_length:
            scale = camera_height / np.median(h)

    if table is None:
        center, Rz, dims = np.median(p[:, :2], 0), np.eye(3), None
    else:
        c = R @ np.asarray(table["center"], float) + t
        r = 0.5 * np.linalg.norm(table["size"])
        sel = (np.linalg.norm(p[:, :2] - c[:2], axis=1) < r) & (p[:, 2] > 0.2 * c[2]) & (p[:, 2] < 2.2 * c[2])
        if sel.sum() < 50:
            raise RuntimeError(f"only {sel.sum()} splat points near the table box; check objects_raw.json")
        q = p[sel]
        m = q[:, :2].mean(0)
        ax = np.linalg.svd(q[:, :2] - m, full_matrices=False)[2][0]  # long axis (sign arbitrary: 180 deg ambiguity)
        Rz = rot_z(-np.arctan2(ax[1], ax[0]))
        # ponytail: 1-99 percentile extents; equipment touching the table inflates them, override with --scale
        local = (q[:, :2] - m) @ Rz[:2, :2].T
        lo, hi = np.percentile(local, [1, 99], axis=0)
        center = m + Rz[:2, :2].T @ ((lo + hi) / 2)
        dims = np.array([hi[0] - lo[0], hi[1] - lo[1], np.percentile(q[:, 2], 99)])

    t = Rz @ (t - np.array([center[0], center[1], 0.0]))
    R = Rz @ R
    if scale is None and table_length and dims is not None:
        scale = table_length / dims[0]
    if scale is None:
        print("WARNING: no --table-length/--scale; output stays in raw units, not meters", file=sys.stderr)
        scale = 1.0
    if dims is not None:
        info["table_size_m"] = (dims * scale).round(3).tolist()
    info["scale"] = round(float(scale), 5)
    return R, t, float(scale), info


def apply(v, R, t, s):
    out = v.copy()
    xyz = (xyz_of(v) @ R.T + t) * s
    out["x"], out["y"], out["z"] = xyz.T
    names = v.dtype.names
    if "rot_0" in names:
        q = np.stack([v[f"rot_{i}"] for i in range(4)], 1).astype(np.float64)
        q = quat_mul(quat_from_matrix(R), q)
        for i in range(4):
            out[f"rot_{i}"] = q[:, i]
    for k in names:
        if k.startswith("scale_"):
            out[k] = v[k] + np.log(s)  # 3DGS stores log-scales
        # ponytail: rotating SH bands 1-3 is ~100 lines (Wigner D); zeroing loses only view-dependent shine
        if k.startswith("f_rest_") or k in ("nx", "ny", "nz"):
            out[k] = 0
    return out


def find_table(objs):
    return next((o for o in objs if o.get("id") == "or_table"), None) or \
        next((o for o in objs if "table" in o.get("label", "").lower()), None)


def transform_objects(objs, R, t, s, info):
    out = []
    for o in objs:
        o = dict(o)
        o["center"] = (s * (R @ np.asarray(o["center"], float) + t)).round(3).tolist()
        # ponytail: raw boxes have no meaningful yaw/axis order after rotation; only scaled.
        # Re-fit boxes in the world frame if labels/sizes look wrong in the viewer.
        o["size"] = (np.asarray(o["size"], float) * s).round(3).tolist()
        out.append(o)
    table = find_table(out)
    if table is not None and "table_size_m" in info:
        L, W, H = info["table_size_m"]
        table.update(center=[0.0, 0.0, round(H / 2, 3)], size=[L, W, H], yaw_deg=0)
    return out


def points_ply(v, min_opacity=0.5):
    """XYZRGB of Gaussian centers with opacity > min_opacity (stored as a logit)."""
    logit = np.log(min_opacity / (1 - min_opacity))
    keep = v["opacity"] > logit if "opacity" in v.dtype.names else np.ones(len(v), bool)
    v = v[keep]
    pts = np.zeros(len(v), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                            ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    pts["x"], pts["y"], pts["z"] = v["x"], v["y"], v["z"]
    for i, c in enumerate(("red", "green", "blue")):
        pts[c] = np.clip((0.5 + C0 * v[f"f_dc_{i}"]) * 255, 0, 255) if f"f_dc_{i}" in v.dtype.names else 200
    return pts


def release_points(release, min_opacity=0.5):
    """The release's obstacle/visual cloud. Surface-cloud releases (points_kind "surface") always use points.ply;
    otherwise min_opacity 0.5 means points.ply and lower values re-read scene.ply for a denser cloud."""
    release = Path(release)
    scene = json.loads((release / "scene.json").read_text())
    if scene.get("points_kind") == "surface" or min_opacity == 0.5:
        return read_ply(release / scene["points"])
    return points_ply(read_ply(release / "scene.ply"), min_opacity)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_ply", type=Path)
    ap.add_argument("out", type=Path, help="release/vN (must not exist: releases are never overwritten)")
    ap.add_argument("--objects", type=Path, help="objects_raw.json (I4); its or_table sets origin + X axis")
    ap.add_argument("--robot", type=Path, help="folder with robot.urdf (+ meshes/), copied to out/robot")
    ap.add_argument("--table-length", type=float, help="real OR table length in meters, sets scale")
    ap.add_argument("--scale", type=float, help="explicit raw->meters scale (overrides --table-length)")
    ap.add_argument("--up", type=float, nargs=3, help="rough up direction in raw frame, if floor pick is wrong")
    ap.add_argument("--colmap", type=Path, help="COLMAP sparse/0 used for training: sets up from the cameras")
    ap.add_argument("--camera-height", type=float,
                    help="with --colmap: real camera height above floor (m) during capture, sets scale")
    ap.add_argument("--robot-pos", type=float, nargs=3, default=[1.2, -0.8, 0.0])
    ap.add_argument("--robot-yaw", type=float, default=90.0)
    a = ap.parse_args(argv)

    if a.out.exists():
        sys.exit(f"{a.out} exists; never overwrite a release, use the next vN")
    v = read_ply(a.raw_ply)
    objs = json.loads(a.objects.read_text()) if a.objects else []
    table = find_table(objs)
    if a.objects and table is None:
        print("WARNING: no table in objects file; origin = scene median, no yaw", file=sys.stderr)

    cams = read_colmap_cameras(a.colmap) if a.colmap else None
    R, t, s, info = solve(v, table, a.table_length, a.scale, a.up, cams, a.camera_height)
    out = apply(v, R, t, s)
    pts = points_ply(out)
    p = xyz_of(pts)
    lo, hi = np.percentile(p, [1, 99], axis=0)

    a.out.mkdir(parents=True)
    write_ply(a.out / "scene.ply", out)
    # ponytail: browser copy is the full PLY; swap for .spz/.splat once the web devs pick a loader
    shutil.copyfile(a.out / "scene.ply", a.out / "scene_web.ply")
    write_ply(a.out / "points.ply", pts)
    (a.out / "objects.json").write_text(json.dumps(transform_objects(objs, R, t, s, info), indent=2))
    joints = {"joint1": 0.0, "joint2": 0.5}  # I5 example, used when no robot folder is given
    if a.robot:
        shutil.copytree(a.robot, a.out / "robot", ignore=shutil.ignore_patterns("*.md"))
        urdf = ET.parse(a.out / "robot" / "robot.urdf").getroot()
        joints = {j.get("name"): 0.0 for j in urdf.iter("joint") if j.get("type") in ("revolute", "continuous", "prismatic")}
    m = re.search(r"v(\d+)$", a.out.name)
    scene = {
        "version": int(m.group(1)) if m else 0,
        "units": "meters",
        "up_axis": "z",
        "splat": "scene_web.ply",
        "points": "points.ply",
        "objects": "objects.json",
        "floor_z": 0.0,
        "bounds": {"min": (np.floor(lo * 10) / 10).tolist(),
                   "max": (np.ceil(hi * 10) / 10).tolist()},
        "robot": {"urdf": "robot/robot.urdf", "position": a.robot_pos, "yaw_deg": a.robot_yaw,
                  "joints": joints},
        "align": {**info, "R": R.round(6).tolist(), "t": t.round(6).tolist()},  # world = scale*(R@raw + t)
    }
    (a.out / "scene.json").write_text(json.dumps(scene, indent=2))
    print(f"wrote {a.out}: {len(out)} gaussians, {len(pts)} points, {info}")


if __name__ == "__main__":
    main()
