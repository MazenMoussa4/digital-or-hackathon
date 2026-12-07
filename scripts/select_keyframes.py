#!/usr/bin/env python
"""Adaptive keyframe selection from the per-frame scores: a new keyframe every ~5% of the image diagonal of
image motion (min gap 0.25 s, max gap 1.25 s); inside each window the sharpest frame is taken."""
import csv, json, sys
import numpy as np
from common import W, VIDEOS
PCT, MIN_GAP, MAX_GAP, PICK_GAP = 0.05, 0.25, 1.25, 0.15
out = []
for g in VIDEOS:
    meta = json.load(open("%s/work/scores/%s.json" % (W, g)))
    r = list(csv.DictReader(open("%s/work/scores/%s.csv" % (W, g))))
    N, fps = len(r), meta["fps"]
    sharp = np.array([float(x["blk_p90"]) for x in r]); reb = np.array([float(x["reblur"]) for x in r])
    idx = np.array([i for i, x in enumerate(r) if x["flow_p90"] != ""])
    rate = np.interp(np.arange(N), idx, [float(r[i]["flow_p90"]) for i in idx])       # native px/s
    rate_med = np.interp(np.arange(N), idx, [float(r[i]["flow_med"]) for i in idx])
    thr = PCT * float(np.hypot(meta["w"], meta["h"]))
    start, acc, last = 0, 0.0, -10 ** 9
    for n in range(N):
        acc += rate[n] / fps
        gap = (n - start + 1) / fps
        if (acc >= thr and gap >= MIN_GAP) or gap >= MAX_GAP or n == N - 1:
            lo = max(start, last + int(np.ceil(PICK_GAP * fps)))
            if lo <= n:
                p = lo + int(np.argmax(sharp[lo:n + 1]))
                h = int(2 * fps)
                out.append(dict(group=g, n=p, time_s=round(p / fps, 3), blk_p90=sharp[p], reblur=reb[p],
                                rel_sharp=round(float(sharp[p] / sharp[max(0, p - h):p + h + 1].max()), 3),
                                low_tex=float(r[p]["low_tex"]), luma=float(r[p]["luma"]),
                                flow_p90=round(float(rate[p]), 1), flow_med=round(float(rate_med[p]), 1), window_frames=n - start + 1))
                last = p
            start, acc = n + 1, 0.0
with open(W + "/work/keyframes.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("%-14s %5s %6s %6s | %s" % ("group", "kf", "fps", "med gap", "rel_sharp p10/p50 | reblur p10/p50/p90 | flow_p90 p50/p90"))
for g in VIDEOS:
    s = [o for o in out if o["group"] == g]; meta = json.load(open("%s/work/scores/%s.json" % (W, g)))
    t = np.array([o["time_s"] for o in s]); rs = np.array([o["rel_sharp"] for o in s]); rb = np.array([o["reblur"] for o in s]); fl = np.array([o["flow_p90"] for o in s])
    print("%-14s %5d %6.2f %6.2f | %.2f %.2f | %.1f %.1f %.1f | %.0f %.0f | decoded %d/%d" % (g, len(s), len(s) / (meta["decoded"] / meta["fps"]), np.median(np.diff(t)),
          np.percentile(rs, 10), np.median(rs), np.percentile(rb, 10), np.median(rb), np.percentile(rb, 90), np.median(fl), np.percentile(fl, 90), meta["decoded"], meta["nb_frames"]))
print("total keyframes:", len(out))
