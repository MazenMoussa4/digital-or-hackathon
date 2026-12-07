#!/usr/bin/env python
"""Registration validation for a COLMAP model: per-group registration, per-image quality, intrinsics, path smoothness.
usage: validate_sfm.py <model_dir> [out_prefix]"""
import csv, json, os, sys
from collections import defaultdict
import numpy as np, pycolmap
from common import DS
model = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else DS + "/colmap/validation"
rec = pycolmap.Reconstruction(model)
man = {r["image"][len("images/"):]: r for r in csv.DictReader(open(DS + "/manifest.csv"))}
reg = {im.name: im for im in rec.images.values()}
pts = rec.points3D
rows = []
for name, im in reg.items():
    cam = rec.cameras[im.camera_id]
    ids = [(p.point3D_id, p.xy) for p in im.points2D if p.has_point3D()]
    errs, tl = [], []
    R = im.cam_from_world.rotation.matrix(); t = im.cam_from_world.translation
    for pid, xy in ids:
        P = pts[pid]; xc = R @ P.xyz + t
        if xc[2] <= 0: errs.append(np.inf); continue
        errs.append(float(np.linalg.norm(cam.img_from_cam(xc[:2] / xc[2]) - xy))); tl.append(P.track.length())
    c = im.projection_center()
    rows.append(dict(image=name, group=man[name]["group"], role=man[name]["role"], frame=man[name]["frame"], time_s=man[name]["time_s"],
                     n_points3D=len(ids), n_features=len(im.points2D), mean_reproj_px=round(float(np.mean(errs)), 3) if errs else "",
                     median_track=float(np.median(tl)) if tl else 0, cx=c[0], cy=c[1], cz=c[2],
                     qw=im.cam_from_world.rotation.quat[3], qx=im.cam_from_world.rotation.quat[0], qy=im.cam_from_world.rotation.quat[1], qz=im.cam_from_world.rotation.quat[2]))
rows.sort(key=lambda r: r["image"])
with open(out + "_images.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("model:", model)
print("registered %d of %d images | points %d | mean track %.2f | mean reproj %.3f px" % (len(reg), len(man), len(pts), rec.compute_mean_track_length(), rec.compute_mean_reprojection_error()))
by = defaultdict(list)
for r in rows: by[r["group"]].append(r)
tot = defaultdict(int)
for r in man.values(): tot[r["group"]] += 1
print("\n%-14s %9s | %7s %7s | %7s %7s | %s" % ("group", "reg/total", "pts med", "pts p5", "err med", "err p95", "camera (model, focal px, prior px, distortion)"))
prior = {l.split("\t")[0]: float(l.split("\t")[2].split(",")[0]) for l in open(DS + "/colmap/groups.tsv")}
summary = {}
for g in sorted(tot):
    rs = by.get(g, [])
    if not rs:
        print("%-14s %4d/%-4d | NOT REGISTERED" % (g, 0, tot[g])); summary[g] = dict(registered=0, total=tot[g]); continue
    n3 = np.array([r["n_points3D"] for r in rs]); e = np.array([r["mean_reproj_px"] for r in rs if r["mean_reproj_px"] != ""])
    cam = rec.cameras[reg[rs[0]["image"]].camera_id]
    ncam = len({reg[r["image"]].camera_id for r in rs})
    f = cam.params[0]
    print("%-14s %4d/%-4d | %7.0f %7.0f | %7.2f %7.2f | %s f=%.0f (prior %.0f, %+.1f%%) dist=%s%s" % (g, len(rs), tot[g], np.median(n3), np.percentile(n3, 5),
          np.median(e), np.percentile(e, 95), cam.model.name, f, prior[g], 100 * (f / prior[g] - 1), np.round(cam.params[(4 if cam.model.name == "OPENCV" else 3):], 4).tolist(), "" if ncam == 1 else " [%d cameras!]" % ncam))
    summary[g] = dict(registered=len(rs), total=tot[g], pts_median=float(np.median(n3)), err_median=float(np.median(e)), model=cam.model.name, params=[float(x) for x in cam.params], width=cam.width, height=cam.height)
missing = sorted(set(man) - set(reg))
print("\nunregistered images:", len(missing)); print("  " + "\n  ".join(missing[:40]))
# camera-path smoothness per clip: speed between consecutive keyframes relative to the clip's median speed
print("\npath smoothness (video clips): jumps = steps whose speed exceeds 6x the clip median, or rotation > 35 deg between consecutive keyframes")
jumps = []
for g, rs in sorted(by.items()):
    if rs[0]["role"] != "video": continue
    rs = sorted(rs, key=lambda r: float(r["time_s"]))
    C = np.array([[r["cx"], r["cy"], r["cz"]] for r in rs]); T = np.array([float(r["time_s"]) for r in rs])
    Q = np.array([[r["qw"], r["qx"], r["qy"], r["qz"]] for r in rs])
    d = np.linalg.norm(np.diff(C, axis=0), axis=1); dt = np.maximum(np.diff(T), 1e-3); v = d / dt
    ang = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(Q[1:] * Q[:-1], axis=1)), 0, 1)))
    bad = np.where((v > 6 * np.median(v)) | (ang > 35))[0]
    for i in bad: jumps.append((g, rs[i]["image"], rs[i + 1]["image"], round(float(v[i] / np.median(v)), 1), round(float(ang[i]), 1), round(float(dt[i]), 2)))
    print("  %-14s steps %4d | median step %.4f units | speed p50 %.4f p99 %.4f units/s | max rot %.1f deg | jumps %d" % (g, len(v), np.median(d), np.median(v), np.percentile(v, 99), ang.max(), len(bad)))
for j in jumps[:30]: print("   jump:", j)
json.dump(dict(model=model, registered=len(reg), total=len(man), points=len(pts), mean_reproj=rec.compute_mean_reprojection_error(),
               mean_track=rec.compute_mean_track_length(), groups=summary, unregistered=missing, jumps=jumps), open(out + "_summary.json", "w"), indent=1)
