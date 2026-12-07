#!/usr/bin/env python
"""Flag motion-blurred video keyframes in manifest.csv (calibrated on native-resolution crops, see analysis/compare/blur_calibration.jpg).
4K iPhone clips: re-blur ratio < 20 or image motion > 900 px/s.  1080p Samsung clips: re-blur ratio < 15 or motion > 750 px/s.
Flagged frames stay in the SfM set but are excluded from the default training list."""
import csv
from collections import Counter
from common import DS
rows = list(csv.DictReader(open(DS + "/manifest.csv")))
for r in rows:
    if r["role"] != "video": r["blurred"] = 0; continue
    rb, fl = float(r["reblur"]), float(r["flow_p90"])
    t_rb, t_fl = (15.0, 750.0) if r["group"].startswith("sam_") else (20.0, 900.0)
    r["blurred"] = int(rb < t_rb or fl > t_fl)
with open(DS + "/manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
tot, bl = Counter(r["group"] for r in rows if r["role"] == "video"), Counter(r["group"] for r in rows if r["blurred"] == 1)
for g in sorted(tot): print("%-14s %4d keyframes, %4d flagged blurred (%2.0f%%)" % (g, tot[g], bl[g], 100.0 * bl[g] / tot[g]))
print("total flagged:", sum(bl.values()), "of", sum(tot.values()), "| sharp keyframes:", sum(tot.values()) - sum(bl.values()))
