#!/usr/bin/env python
"""Training / validation / SfM-only lists from the aligned model (metric poses) and the manifest.

usage: make_splits.py <aligned_dir> <out_dir>
Rules
  - photos are always kept for training unless chosen for validation (never thinned, never dropped for blur)
  - video keyframes flagged `blurred` stay in the SfM model only
  - pose-based thinning (video only): a frame is dropped if a sharper kept video frame of the same device lies within
    THIN_D metres and THIN_A degrees (repeated passes over the same viewpoint)
  - validation: about 5 % per group, evenly spread in time (video) or picked among the most redundant photos
  - leakage guard: every training image within GUARD_D metres and GUARD_A degrees of a validation image is moved to SfM-only
"""
import csv, os, sys
from collections import defaultdict
import numpy as np, pycolmap
from scipy.spatial import cKDTree
from common import DS

d, out = sys.argv[1], sys.argv[2]
THIN_D, THIN_A, GUARD_D, GUARD_A, VAL_FRAC = 0.04, 4.0, 0.12, 10.0, 0.05
os.makedirs(out, exist_ok=True)
rec = pycolmap.Reconstruction(d + "/sparse")
man = {r["image"][len("images/"):]: r for r in csv.DictReader(open(DS + "/manifest.csv"))}
names = sorted(im.name for im in rec.images.values())
byname = {im.name: im for im in rec.images.values()}
idx = {n: i for i, n in enumerate(names)}
C = np.array([byname[n].projection_center() for n in names])
V = np.array([byname[n].viewing_direction() for n in names])
row = [man[n] for n in names]
state = {n: "train" for n in names}; reason = {n: "" for n in names}
for n in sorted(set(man) - set(names)): state[n] = "unregistered"; reason[n] = "not registered by COLMAP"
for n in names:
    if man[n]["role"] == "video" and man[n]["blurred"] == "1": state[n] = "sfm_only"; reason[n] = "motion blur"
# weakly or wrongly registered cameras (from validate_sfm.py) are excluded from training and validation
vdir = sys.argv[3] if len(sys.argv) > 3 else None
if vdir:
    import json
    jc = defaultdict(int)
    for j in json.load(open(vdir + "/validation_summary.json"))["jumps"]: jc[j[1]] += 1; jc[j[2]] += 1
    for r in csv.DictReader(open(vdir + "/validation_images.csv")):
        n = r["image"]; photo = r["role"] == "photo"; e = float(r["mean_reproj_px"] or 99)
        if int(r["n_points3D"]) < (25 if photo else 40) or e > (2.5 if photo else 2.0): state[n] = "excluded"; reason[n] = "weak registration (%s points, %.2f px)" % (r["n_points3D"], e)
        elif jc[n] >= 2: state[n] = "excluded"; reason[n] = "camera path outlier"


def ang(i, js):
    return np.degrees(np.arccos(np.clip(V[js] @ V[i], -1, 1)))


# pose-based thinning, greedy from sharpest to least sharp, per device
dev = defaultdict(list)
for n in names:
    if state[n] == "train" and man[n]["role"] == "video": dev[man[n]["device"]].append(n)
for dv, ns in dev.items():
    ns.sort(key=lambda n: -float(man[n]["rel_sharp"] or 0))
    ii = np.array([idx[n] for n in ns]); tree = cKDTree(C[ii]); kept = np.zeros(len(ns), bool)
    for k, n in enumerate(ns):
        nb = [j for j in tree.query_ball_point(C[ii[k]], THIN_D) if kept[j]]
        if nb and (ang(ii[k], ii[nb]) < THIN_A).any(): state[n] = "sfm_only"; reason[n] = "pose duplicate of a sharper frame"
        else: kept[k] = True

# validation selection
groups = defaultdict(list)
for n in names:
    if state[n] == "train": groups[man[n]["group"]].append(n)
obs = {n: {p.point3D_id for p in byname[n].points2D if p.has_point3D()} for n in names if man[n]["role"] == "photo"}
seen = defaultdict(int)
for n in names:
    if state[n] == "train":
        for p in byname[n].points2D:
            if p.has_point3D(): seen[p.point3D_id] += 1
val = []
for g, ns in sorted(groups.items()):
    k = int(round(VAL_FRAC * len(ns)))
    if k == 0: continue
    if man[ns[0]]["role"] == "video":
        ns.sort(key=lambda n: float(man[n]["time_s"]))
        for s in np.array_split(np.arange(len(ns)), k):                     # one frame per equal time segment: the sharpest of the middle third
            mid = s[len(s) // 3: max(len(s) // 3 + 1, 2 * len(s) // 3)]
            val.append(ns[max(mid, key=lambda i: float(man[ns[i]]["rel_sharp"] or 0))])
    else:
        red = {n: (np.mean([seen[p] >= 4 for p in obs[n]]) if obs[n] else 0.0) for n in ns}   # share of its points seen by >= 3 other training images
        ns.sort()
        for s in np.array_split(np.arange(len(ns)), k):
            val.append(max((ns[i] for i in s), key=lambda n: red[n]))
for n in val: state[n] = "val"; reason[n] = "validation"
# leakage guard
tr = [n for n in names if state[n] == "train"]; ti = np.array([idx[n] for n in tr]); tree = cKDTree(C[ti])
for n in val:
    nb = tree.query_ball_point(C[idx[n]], GUARD_D)
    if not nb: continue
    a = ang(idx[n], ti[nb])
    for j, aa in zip(nb, a):
        if aa < GUARD_A and state[tr[j]] == "train": state[tr[j]] = "sfm_only"; reason[tr[j]] = "too close to validation image " + n
# nearest remaining training neighbour of every validation image (documents the guard)
tr = [n for n in names if state[n] == "train"]; ti = np.array([idx[n] for n in tr]); tree = cKDTree(C[ti])
gap = {}
for n in val:
    dd, jj = tree.query(C[idx[n]], k=min(8, len(tr)))
    a = ang(idx[n], ti[jj]); gap[n] = (float(dd[0]), float(a[0]), float(min(np.hypot(dd / GUARD_D, a / GUARD_A))))
with open(out + "/splits.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["image", "group", "role", "split", "reason", "nearest_train_m", "nearest_train_deg"])
    for n in sorted(state):
        w.writerow([n, man[n]["group"], man[n]["role"], state[n], reason[n]] + (["%.3f" % gap[n][0], "%.1f" % gap[n][1]] if n in gap else ["", ""]))
for s in ("train", "val", "sfm_only", "excluded", "unregistered"):
    open(out + "/%s.txt" % s, "w").write("".join(n + "\n" for n in sorted(state) if state[n] == s))
print("%-14s %6s %6s %6s %9s %6s %6s" % ("group", "total", "train", "val", "sfm_only", "excl", "unreg"))
tot = defaultdict(lambda: defaultdict(int))
for n, s in state.items(): tot[man[n]["group"]][s] += 1; tot["ALL"][s] += 1
for g in sorted(tot):
    t = tot[g]; print("%-14s %6d %6d %6d %9d %6d %6d" % (g, sum(t.values()), t["train"], t["val"], t["sfm_only"], t["excluded"], t["unregistered"]))
rs = defaultdict(int)
for n in state: rs[reason[n].split(" image ")[0]] += 1
print({k: v for k, v in rs.items() if k})
g = np.array(list(gap.values()))
print("validation images: %d | nearest training neighbour: median %.2f m, min %.3f m; min normalised pose distance %.2f (>= 1 means outside the guard)" % (
    len(val), np.median(g[:, 0]), g[:, 0].min(), g[:, 2].min()))
ph = [n for n in state if man[n]["role"] == "photo"]
print("photos: %d total, %d train, %d val, %d sfm_only, %d excluded, %d unregistered" % (len(ph), *(sum(state[n] == s for n in ph) for s in ("train", "val", "sfm_only", "excluded", "unregistered"))))
hp = [n for n in ph if man[n]["source"].lower().endswith(".heic")]
print("HEIC photos: %d total, %d train, %d val, %d excluded, %d unregistered" % (len(hp), *(sum(state[n] == s for n in hp) for s in ("train", "val", "excluded", "unregistered"))))
