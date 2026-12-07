#!/usr/bin/env python
"""Acceptance gates for the finalized dataset. Exit 0 and write <out>/.validated when all pass; exit 1 otherwise.
usage: gate.py <out_root> <label>"""
import csv, json, os, sys
out, label = sys.argv[1], sys.argv[2]
v = json.load(open(out + "/meta/validation_summary.json")); b = json.load(open(out + "/room_bounds.json" if os.path.exists(out + "/room_bounds.json") else out + "/aligned/room_bounds.json"))
sp = list(csv.DictReader(open(out + "/splits/splits.csv")))
n = lambda **k: sum(all(r[a] == c for a, c in k.items()) for r in sp)
ph_ok = n(role="photo", split="train") + n(role="photo", split="val")
und = len([l for l in open(out + "/train_2mp/sparse/0/test.txt")]) if os.path.exists(out + "/train_2mp/sparse/0/test.txt") else 0
img = sum(len(f) for _, _, f in os.walk(out + "/train_2mp/images"))
checks = {
 "registered images >= 80 %% (%d of %d)" % (v["registered"], v["total"]): v["registered"] >= 0.80 * v["total"],
 "photos usable for training >= 85 %% (%d of 198)" % ph_ok: ph_ok >= 0.85 * 198,
 "mean reprojection error <= 1.5 px (%.3f)" % v["mean_reproj"]: v["mean_reproj"] <= 1.5,
 "cameras inside the room box (with margin) >= 90 %% (%d of %d)" % (b["cameras_inside"], b["cameras_total"]): b["cameras_inside"] >= 0.90 * b["cameras_total"],
 "room size plausible (%.1f x %.1f x %.1f m)" % tuple(b["size_xyz"]): all(2.0 < s < 20.0 for s in b["size_xyz"][:2]) and 1.5 < b["size_xyz"][2] < 8.0,
 "training images >= 1200 (%d) and validation images >= 30 (%d)" % (n(split="train"), n(split="val")): n(split="train") >= 1200 and n(split="val") >= 30,
 "training set written (%d images, expected %d)" % (img, n(split="train") + n(split="val")): img == n(split="train") + n(split="val") and und > 0,
}
ok = all(checks.values())
for k, c in checks.items(): print("  [%s] %s" % ("PASS" if c else "FAIL", k))
json.dump(dict(model=label, passed=ok, checks={k: bool(c) for k, c in checks.items()}), open(out + "/meta/gate.json", "w"), indent=1)
if ok: open(out + "/.validated", "w").write(label + "\n")
print("GATE", "PASSED" if ok else "FAILED", "for", label)
sys.exit(0 if ok else 1)
