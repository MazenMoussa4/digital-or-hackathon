#!/usr/bin/env python
"""Colour harmonisation measured on the SfM model: the same 3D points must have the same colour in every image.

usage: colour_stats.py <model_dir> sample <group> <work_dir>   -> <work_dir>/<group>.npz (linear RGB of every observed 3D point, per image)
       colour_stats.py <model_dir> solve <work_dir> <out_meta_dir> [ref_group]
Solve: alternate (a) consensus colour of each 3D point = median over its observations, (b) per-image RGB gain = median ratio
consensus/observed. Gains are anchored to the reference group (its median gain is 1) and clamped to [0.6, 1.7].
Writes colour_gains.csv (per image) and colour_harmonisation.json (per group summary). Images themselves are not modified here.
"""
import csv, json, os, sys
from collections import defaultdict
import numpy as np, pycolmap, cv2
from common import DS

model, stage = sys.argv[1], sys.argv[2]
man = {r["image"][len("images/"):]: r for r in csv.DictReader(open(DS + "/manifest.csv"))}
if stage == "sample":
    g, wd = sys.argv[3], sys.argv[4]; os.makedirs(wd, exist_ok=True)
    rec = pycolmap.Reconstruction(model)
    names, ptr, ids, cols = [], [0], [], []
    for im in sorted((im for im in rec.images.values() if man[im.name]["group"] == g), key=lambda i: i.name):
        img = cv2.imread(DS + "/images/" + im.name)
        k = max(1, int(round(max(img.shape[:2]) / 1920.0)))
        img = cv2.blur(img, (5 * k, 5 * k)).astype(np.float32) / 255.0
        xy = np.array([p.xy for p in im.points2D if p.has_point3D()]).reshape(-1, 2); pid = np.array([p.point3D_id for p in im.points2D if p.has_point3D()], np.int64)
        x = np.clip(xy[:, 0].astype(int), 0, img.shape[1] - 1); y = np.clip(xy[:, 1].astype(int), 0, img.shape[0] - 1)
        c = img[y, x][:, ::-1]
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        ok = (lin.min(1) > 0.01) & (lin.max(1) < 0.80)                       # not clipped, not noise floor
        names.append(im.name); ids.append(pid[ok]); cols.append(lin[ok].astype(np.float32)); ptr.append(ptr[-1] + int(ok.sum()))
    np.savez(wd + "/%s.npz" % g, names=np.array(names), ptr=np.array(ptr), ids=np.concatenate(ids) if ids else np.zeros(0, np.int64),
             rgb=np.concatenate(cols) if cols else np.zeros((0, 3), np.float32))
    print(g, len(names), "images", ptr[-1], "samples")
else:
    wd, out = sys.argv[3], sys.argv[4]; ref = sys.argv[5] if len(sys.argv) > 5 else "ALL"       # ALL: anchor on the median of all images (least total change)
    names, img_of, ids, rgb = [], [], [], []
    for f in sorted(os.listdir(wd)):
        if not f.endswith(".npz"): continue
        d = np.load(wd + "/" + f)
        for i, n in enumerate(d["names"]):
            a, b = d["ptr"][i], d["ptr"][i + 1]
            img_of.append(np.full(b - a, len(names), np.int32)); ids.append(d["ids"][a:b]); rgb.append(d["rgb"][a:b]); names.append(str(n))
    img_of, ids, L = np.concatenate(img_of), np.concatenate(ids), np.log(np.concatenate(rgb))
    uid, pidx = np.unique(ids, return_inverse=True)
    grp = np.array([man[n]["group"] for n in names]); nimg = len(names)
    gain = np.zeros((nimg, 3)); cnt = np.bincount(img_of, minlength=nimg)
    order_p = np.argsort(pidx, kind="stable"); bounds_p = np.searchsorted(pidx[order_p], np.arange(len(uid) + 1))
    order_i = np.argsort(img_of, kind="stable"); bounds_i = np.searchsorted(img_of[order_i], np.arange(nimg + 1))
    multi = np.diff(bounds_p) >= 2

    def seg_median(vals, order, bounds):
        v = vals[order]; out = np.zeros((len(bounds) - 1, 3))
        for k in range(len(bounds) - 1):
            if bounds[k + 1] > bounds[k]: out[k] = np.median(v[bounds[k]:bounds[k + 1]], axis=0)
        return out
    hist = []
    for it in range(6):
        corr = L + gain[img_of]
        cons = seg_median(corr, order_p, bounds_p)                           # consensus log colour per point
        res = (cons[pidx] - corr)[multi[pidx]]
        hist.append(float(np.sqrt((res ** 2).mean())))
        gain = seg_median(cons[pidx] - L, order_i, bounds_i)                 # per-image log gain
        gain[cnt < 100] = 0
        gain -= np.median(gain[((grp == ref) | (ref == "ALL")) & (cnt >= 100)], axis=0)   # anchor
        for g in set(grp):                                                   # images with too few samples take their group's median
            m = grp == g
            if (m & (cnt >= 100)).any(): gain[m & (cnt < 100)] = np.median(gain[m & (cnt >= 100)], axis=0)
        gain = np.clip(gain, np.log(0.6), np.log(1.7))
    print("rms colour disagreement between images (log units) per iteration:", np.round(hist, 4).tolist())
    ok = hist[-1] < 0.97 * hist[0]
    with open(out + "/colour_gains.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image", "gain_r", "gain_g", "gain_b", "samples"])
        for n, gv, c in zip(names, np.exp(gain), cnt): w.writerow([n] + ["%.4f" % x for x in gv] + [int(c)])
    summ = {}
    print("%-14s %7s %9s %22s   %s" % ("group", "images", "exposure", "white balance R/G, B/G", "per-image exposure spread (EV, p5..p95)"))
    for g in sorted(set(grp)):
        x = -gain[grp == g]; ev = x.mean(1) / np.log(2); med = np.median(x, axis=0)
        summ[g] = dict(images=int((grp == g).sum()), exposure_ev_vs_ref=float(np.median(ev)), rg=float(np.exp(med[0] - med[1])), bg=float(np.exp(med[2] - med[1])),
                       ev_p5=float(np.percentile(ev, 5)), ev_p95=float(np.percentile(ev, 95)))
        print("%-14s %7d %+6.2f EV %10.3f %10.3f   %+.2f .. %+.2f" % (g, summ[g]["images"], summ[g]["exposure_ev_vs_ref"], summ[g]["rg"], summ[g]["bg"], summ[g]["ev_p5"], summ[g]["ev_p95"]))
    json.dump(dict(reference=ref, apply=bool(ok), rms_before=hist[0], rms_after=hist[-1], note="x_corrected_linear = gain * x_linear (per image, see colour_gains.csv); "
                   "applied only to the train_2mp images, never to the originals", groups=summ), open(out + "/colour_harmonisation.json", "w"), indent=1)
    print("harmonisation %s: rms %.4f -> %.4f" % ("accepted" if ok else "REJECTED (no improvement), gains will not be applied", hist[0], hist[-1]))
