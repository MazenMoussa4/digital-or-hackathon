#!/usr/bin/env python
"""Prepare a nerfstudio data folder for splatfacto from the read-only dataset <DS> (nothing is written into <DS>).

usage: prep_data.py <DS> <OUT_DATA> [--bounds room_bounds.json] [--margin 0.3]

Writes <OUT_DATA>/transforms.json, a copy of <DS>/transforms.json with
  * absolute image paths (file_path, *_filenames), so no symlinks are needed;
  * mask_path for EVERY frame (nerfstudio requires all or none): <DS>/masks/<group>/<name>.png where it exists
    (255 = use, 0 = ignore), otherwise an all-white mask of the frame's size in <OUT_DATA>/white_masks/;
  * ply_file_path -> <OUT_DATA>/seed_points.ply = <DS>/sparse_points.ply cropped to the room bounds + margin.
Also checks that the poses of transforms.json are exactly the COLMAP poses of <DS>/sparse/0 (OpenGL axis flip only, no
world transform, no scale) and that sparse_points.ply matches points3D.bin; result in <OUT_DATA>/frame_check.json.
Exit code 1 if the frame check fails.
"""
import argparse, json, os, struct, sys
import numpy as np
from PIL import Image


def read_images_bin(path):
    """name -> (qvec wxyz, tvec) from COLMAP images.bin; the 2D point lists are skipped with seek()."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid, qw, qx, qy, qz, tx, ty, tz, cid = struct.unpack("<idddddddi", f.read(64))
            name = bytearray()
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            np2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(24 * np2d, 1)
            out[name.decode()] = (np.array([qw, qx, qy, qz]), np.array([tx, ty, tz]))
    return out


def read_points3d_xyz(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        xyz = np.empty((n, 3))
        for i in range(n):
            b = f.read(51)                      # id u64, xyz 3*f64, rgb 3*u8, error f64, track_length u64
            xyz[i] = struct.unpack("<ddd", b[8:32])
            tl = struct.unpack("<Q", b[43:51])[0]
            f.seek(8 * tl, 1)
    return xyz


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_ply_xyzrgb(path):
    with open(path, "rb") as fh:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += fh.readline()
        lines = head.decode().splitlines()
        assert "format binary_little_endian 1.0" in lines, "expected binary little endian PLY"
        n = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        T = {"float": "<f4", "double": "<f8", "uchar": "u1"}
        dt = np.dtype([(l.split()[2], T[l.split()[1]]) for l in lines if l.startswith("property")])
        return np.fromfile(fh, dt, n)


def write_ply(path, v):
    names = {"<f4": "float", "<f8": "double", "|u1": "uchar"}
    with open(path, "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(v)
                  + "".join("property %s %s\n" % (names[v.dtype[k].str], k) for k in v.dtype.names)
                  + "end_header\n").encode())
        v.tofile(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds"); ap.add_argument("out")
    ap.add_argument("--bounds", default=None); ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--skip-points-check", action="store_true")
    a = ap.parse_args()
    DS = os.path.abspath(a.ds); OUT = os.path.abspath(a.out)
    os.makedirs(os.path.join(OUT, "white_masks"), exist_ok=True)
    meta = json.load(open(os.path.join(DS, "transforms.json")))
    ab = lambda p: os.path.join(DS, p)

    # ---- frame check: transforms.json poses vs COLMAP sparse/0 -------------------------------------------------------
    cm = read_images_bin(os.path.join(DS, "sparse/0/images.bin"))
    dr, dt, missing = 0.0, 0.0, []
    for fr in meta["frames"]:
        name = fr["file_path"][len("images/"):] if fr["file_path"].startswith("images/") else fr["file_path"]
        if name not in cm:
            missing.append(name); continue
        q, t = cm[name]
        R = qvec2rotmat(q)
        c2w = np.eye(4); c2w[:3, :3] = R.T; c2w[:3, 3] = -R.T @ t
        c2w[:3, 1:3] *= -1                                         # COLMAP/OpenCV camera axes -> nerfstudio/OpenGL
        M = np.array(fr["transform_matrix"])
        dr = max(dr, float(np.abs(M[:3, :3] - c2w[:3, :3]).max())); dt = max(dt, float(np.abs(M[:3, 3] - c2w[:3, 3]).max()))
    check = {"frames": len(meta["frames"]), "colmap_images": len(cm), "frames_missing_in_colmap": len(missing),
             "max_abs_rotation_diff": dr, "max_abs_translation_diff_m": dt,
             "convention": "transform_matrix == COLMAP c2w with y,z camera axes flipped (OpenGL); no world transform, no scale"}

    # ---- seed points: sparse_points.ply (dataset frame) cropped to the room bounds + margin --------------------------
    pts = read_ply_xyzrgb(ab(meta["ply_file_path"]))
    P = np.stack([pts["x"], pts["y"], pts["z"]], 1).astype(np.float64)
    if not a.skip_points_check:
        X = read_points3d_xyz(os.path.join(DS, "sparse/0/points3D.bin"))
        check["points3D_bin"] = len(X); check["sparse_points_ply"] = len(P)
        check["points_mean_diff_m"] = float(np.abs(X.mean(0) - P.mean(0)).max())
        check["points_bbox_diff_m"] = float(max(np.abs(X.min(0) - P.min(0)).max(), np.abs(X.max(0) - P.max(0)).max()))
    keep = np.ones(len(P), bool)
    if a.bounds:
        b = json.load(open(a.bounds))["bounds"]; m = a.margin
        lo = np.array([b["x_min"], b["y_min"], b["z_min"]]) - m; hi = np.array([b["x_max"], b["y_max"], b["z_max"]]) + m
        keep = np.all((P >= lo) & (P <= hi), axis=1)
        check["seed_crop"] = {"lo": lo.tolist(), "hi": hi.tolist(), "kept": int(keep.sum()), "removed": int((~keep).sum())}
    # remove exact duplicates: splatfacto initialises each scale with log(mean distance to the 3 nearest neighbours); a point
    # with >= 3 coincident copies gets log(0) = -inf, and the scale regulariser then evaluates 0/0 = NaN at step 0
    idx = np.flatnonzero(keep)
    _, first = np.unique(P[idx].astype(np.float32), axis=0, return_index=True)
    sel = idx[np.sort(first)]
    check["seed_dedup"] = {"before": int(len(idx)), "after": int(len(sel)), "removed_duplicates": int(len(idx) - len(sel))}
    write_ply(os.path.join(OUT, "seed_points.ply"), pts[sel])

    ok = (not missing) and dr < 1e-5 and dt < 1e-5
    if "points_mean_diff_m" in check:
        ok = ok and check["points3D_bin"] == check["sparse_points_ply"] and check["points_mean_diff_m"] < 1e-4 \
            and check["points_bbox_diff_m"] < 1e-4
    check["ok"] = bool(ok)

    # ---- transforms.json with absolute paths and a mask for every frame ----------------------------------------------
    nm, nw, bad = 0, 0, []
    for fr in meta["frames"]:
        rel = fr["file_path"]
        fr["file_path"] = ab(rel)
        mrel = "masks/" + rel[len("images/"):] if rel.startswith("images/") else None
        if mrel and os.path.exists(ab(mrel)):
            with Image.open(ab(mrel)) as im:
                if im.size != (fr["w"], fr["h"]):
                    bad.append(mrel)
            fr["mask_path"] = ab(mrel); nm += 1
        else:
            wp = os.path.join(OUT, "white_masks", "w%d_h%d.png" % (fr["w"], fr["h"]))
            if not os.path.exists(wp):
                Image.new("1", (fr["w"], fr["h"]), 1).save(wp)
            fr["mask_path"] = wp; nw += 1
    if bad:
        print("ERROR: mask size differs from image size: %s" % bad[:5]); sys.exit(1)
    for k in ("train_filenames", "val_filenames", "test_filenames"):
        if k in meta:
            meta[k] = [ab(p) for p in meta[k]]
    meta["ply_file_path"] = os.path.join(OUT, "seed_points.ply")
    meta["note_medtech"] = "derived from %s/transforms.json by prep_data.py (absolute paths, masks, cropped seed points)" % DS
    json.dump(meta, open(os.path.join(OUT, "transforms.json"), "w"), indent=1)
    check["masks"] = {"dataset_masks": nm, "white_masks": nw}
    check["split"] = {k: len(meta[k]) for k in ("train_filenames", "val_filenames") if k in meta}
    json.dump(check, open(os.path.join(OUT, "frame_check.json"), "w"), indent=1)
    print(json.dumps(check))
    if not ok:
        print("ERROR: frame check failed (transforms.json poses or sparse_points.ply differ from sparse/0)"); sys.exit(1)


if __name__ == "__main__":
    main()
