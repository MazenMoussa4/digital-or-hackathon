#!/usr/bin/env python
"""Find wall openings (windows, open doors) from sparse points that lie outside the room box.

For every well-observed 3D point outside the room, the rays from its observing cameras are intersected with the
room box; ray exits through a wall are accumulated on that wall and clustered into rectangles.

usage: find_openings.py <aligned_dir>      (reads sparse/ and room_bounds.json, writes openings.json + openings.png)
"""
import csv, json, sys
from collections import Counter, defaultdict
import numpy as np, pycolmap
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import DS

d = sys.argv[1]
OUT_MIN, CELL, MIN_RAYS, MIN_PTS = 0.25, 0.05, 60, 15
rec = pycolmap.Reconstruction(d + "/sparse")
B = json.load(open(d + "/room_bounds.json"))["bounds"]
man = {r["image"][len("images/"):]: r for r in csv.DictReader(open(DS + "/manifest.csv"))}
lo = np.array([B["x_min"], B["y_min"], 0.0]); hi = np.array([B["x_max"], B["y_max"], B["z_max"]])
cen = {i: im.projection_center() for i, im in rec.images.items()}
ses = {i: man[im.name]["session"] for i, im in rec.images.items()}
faces = defaultdict(list)                       # face -> (u, v, point id, session)
n_out = 0
for pid, p in rec.points3D.items():
    x = p.xyz
    if p.track.length() < 3 or p.error > 2.0: continue
    if np.all((x > lo - OUT_MIN) & (x < hi + OUT_MIN)): continue
    n_out += 1
    for el in p.track.elements:
        c = cen[el.image_id]
        if not np.all((c > lo) & (c < hi)): continue
        v = x - c
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(v > 0, (hi - c) / v, np.where(v < 0, (lo - c) / v, np.inf))
        a = int(np.argmin(s))
        if not 0 < s[a] < 1: continue
        h = c + s[a] * v
        face = "xyz"[a] + ("_max" if v[a] > 0 else "_min")
        o = [i for i in range(3) if i != a]
        faces[face].append((h[o[0]], h[o[1]], pid, ses[el.image_id]))
print("points outside the room box (> %.2f m): %d" % (OUT_MIN, n_out))
openings = []
fig, axs = plt.subplots(2, 3, figsize=(22, 11)); axs = axs.ravel()
for k, face in enumerate(["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]):
    a = "xyz".index(face[0]); o = [i for i in range(3) if i != a]
    H = faces.get(face, [])
    print("%s: %d ray exits, %d points" % (face, len(H), len({h[2] for h in H})))
    ax = axs[k]; ax.set_title("%s  (%d ray exits)" % (face, len(H))); ax.set_aspect("equal")
    ax.set_xlim(lo[o[0]], hi[o[0]]); ax.set_ylim(lo[o[1]], hi[o[1]]); ax.set_xlabel("xyz"[o[0]] + " [m]"); ax.set_ylabel("xyz"[o[1]] + " [m]")
    if not H: continue
    uv = np.array([[h[0], h[1]] for h in H])
    ax.scatter(uv[:, 0], uv[:, 1], s=0.3, c="k", alpha=0.3, rasterized=True)
    if a == 2: continue                         # floor/ceiling exits are reflections or noise, not openings
    nu, nv = int((hi[o[0]] - lo[o[0]]) / CELL) + 1, int((hi[o[1]] - lo[o[1]]) / CELL) + 1
    iu = np.clip(((uv[:, 0] - lo[o[0]]) / CELL).astype(int), 0, nu - 1); iv = np.clip(((uv[:, 1] - lo[o[1]]) / CELL).astype(int), 0, nv - 1)
    img = np.zeros((nu, nv)); np.add.at(img, (iu, iv), 1)
    lab, n = ndimage.label(ndimage.binary_closing(img >= 3, np.ones((5, 5))), np.ones((3, 3)))
    for j in range(1, n + 1):
        m = lab[iu, iv] == j
        pts = {H[i][2] for i in np.where(m)[0]}
        if m.sum() < MIN_RAYS or len(pts) < MIN_PTS: continue
        u0, u1 = np.percentile(uv[m, 0], [0.5, 99.5]); v0, v1 = np.percentile(uv[m, 1], [0.5, 99.5])
        if min(u1 - u0, v1 - v0) < 0.3 or (u1 - u0) * (v1 - v0) < 0.25: continue      # too small to be a window or door
        w = hi[a] if face.endswith("max") else lo[a]
        corners = []
        for uu, vv in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
            q = np.zeros(3); q[a] = w; q[o[0]] = uu; q[o[1]] = vv; corners.append(q.tolist())
        sc = Counter(H[i][3] for i in np.where(m)[0])
        openings.append(dict(name="opening_%d" % len(openings), wall=face, axis=a, coord=float(w), u_axis=o[0], v_axis=o[1],
                             u_range=[float(u0), float(u1)], v_range=[float(v0), float(v1)], rays=int(m.sum()), points=len(pts),
                             rays_per_session=dict(sc), apply_sessions=sorted(sc), corners=corners))
        ax.add_patch(plt.Rectangle((u0, v0), u1 - u0, v1 - v0, fill=False, ec="r", lw=1.5)); ax.text(u0, v1, openings[-1]["name"], color="r", va="bottom")
        print("  %s on %s: %s %.2f..%.2f m, %s %.2f..%.2f m | %d rays, %d points | sessions %s" % (
            openings[-1]["name"], face, "xyz"[o[0]], u0, u1, "xyz"[o[1]], v0, v1, m.sum(), len(pts), dict(sc)))
fig.tight_layout(); fig.savefig(d + "/openings.png", dpi=100)
json.dump(dict(pad_m=0.03, openings=openings), open(d + "/openings.json", "w"), indent=1)
print("wrote %s/openings.json (%d openings)" % (d, len(openings)))
