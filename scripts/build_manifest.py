#!/usr/bin/env python
"""Build manifest.csv, per-group image lists, camera priors and the photo pair list for COLMAP."""
import csv, glob, json, os
import numpy as np
from common import W, DS, VIDEOS
BLUR_REBLUR = float(os.environ.get("BLUR_REBLUR", "0"))      # keyframes below this re-blur ratio are flagged blurred
rows = list(csv.DictReader(open(DS + "/meta/manifest_photos.csv")))
for r in rows: r.update(reblur="", rel_sharp="", flow_p90="", blurred=0)
kf = list(csv.DictReader(open(W + "/work/keyframes.csv")))
for k in kf:
    g = k["group"]; src, session, device, lens, colour, fprior, model = VIDEOS[g]
    meta = json.load(open("%s/work/scores/%s.json" % (W, g)))
    rel = "images/%s/%s_f%06d.png" % (g, g, int(k["n"]))
    assert os.path.exists(DS + "/" + rel), rel
    rows.append(dict(image=rel, group=g, role="video", session=session, source=src, frame=k["n"], time_s=k["time_s"], capture_time="",
                     device=device, lens=lens, focal_mm="", f35="", exposure_s="", iso="", fnumber="", width=meta["w"], height=meta["h"],
                     src_orientation="rotation %d" % meta["rot"], src_colour="HLG BT.2020 10-bit" if colour == "hlg" else "BT.709 SDR",
                     sharp_blk_p90=k["blk_p90"], luma=k["luma"], src_md5="", reblur=k["reblur"], rel_sharp=k["rel_sharp"], flow_p90=k["flow_p90"],
                     blurred=int(float(k["reblur"]) < BLUR_REBLUR)))
rows.sort(key=lambda r: r["image"])
with open(DS + "/manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
# COLMAP inputs
os.makedirs(DS + "/colmap/lists", exist_ok=True)
groups = {}
for r in rows: groups.setdefault(r["group"], []).append(r)
PHOTO = {"sam_p": ("OPENCV", 2658), "ip18_p_main": ("OPENCV", 3958), "ip18_p_uw": ("RADIAL", 2310), "ip14_p": ("SIMPLE_RADIAL", 2795), "unk_p_uw": ("SIMPLE_RADIAL", 961)}
with open(DS + "/colmap/groups.tsv", "w") as fh:
    for g, rs in sorted(groups.items()):
        open("%s/colmap/lists/%s.txt" % (DS, g), "w").write("\n".join(r["image"][len("images/"):] for r in rs) + "\n")
        model, f = PHOTO[g] if g in PHOTO else (VIDEOS[g][6], VIDEOS[g][5])
        wd, ht = int(rs[0]["width"]), int(rs[0]["height"])
        p = {"OPENCV": [f, f, wd / 2, ht / 2, 0, 0, 0, 0], "RADIAL": [f, wd / 2, ht / 2, 0, 0], "SIMPLE_RADIAL": [f, wd / 2, ht / 2, 0]}[model]
        fh.write("%s\t%s\t%s\n" % (g, model, ",".join("%g" % v for v in p)))
photos = [r["image"][len("images/"):] for r in rows if r["role"] == "photo"]
with open(DS + "/colmap/photo_pairs.txt", "w") as fh:
    for i, a in enumerate(photos):
        for b in photos[i + 1:]: fh.write("%s %s\n" % (a, b))
from collections import Counter
c = Counter((r["group"], r["role"]) for r in rows)
print("images:", len(rows), "| video keyframes:", sum(1 for r in rows if r["role"] == "video"), "| photos:", len(photos), "| flagged blurred:", sum(int(r["blurred"]) for r in rows))
for (g, role), n in sorted(c.items()): print("  %-14s %-5s %4d  blurred %d" % (g, role, n, sum(int(r["blurred"]) for r in groups[g])))
print(open(DS + "/colmap/groups.tsv").read())
