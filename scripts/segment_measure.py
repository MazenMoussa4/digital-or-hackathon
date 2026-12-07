#!/usr/bin/env python
"""Segment a reconstructed operating room into floor, ceiling, walls and object clusters, and measure it.

usage: segment_measure.py <model.ply> <room_bounds.json> <openings.json> <out_dir> [label]

<model.ply>  3DGS Gaussian PLY (x,y,z, opacity, scale_*, f_dc_*) or a plain point cloud (x,y,z[,red,green,blue]),
             in the dataset frame: z up, floor at z = 0, metres (PROVISIONAL scale, see room_bounds.json).
Outputs in <out_dir>:
  segments/<class>.ply        subsets of the input with all original properties (Gaussian subsets open in Brush)
  segments/obj_<id>.ply       one file per object cluster
  segmented_colours.ply       x,y,z + class colour (point cloud for Blender / CloudCompare)
  measurements.json / .md     room dimensions, openings, objects (size, height, position, distance to walls), object gaps
  topview.png                 floor plan with walls, openings and numbered object boxes
Method: planes from histogram peaks of the Gaussian centres (floor, main ceiling, four wall faces); a Gaussian belongs to a
structure when it lies within TOL of its plane (walls: also inside niches behind the face); the rest inside the room is
voxelised (VOX) and split into connected components = objects; everything more than 0.6 m below the main ceiling surface
belongs to the object zone, the band above it is the ceiling-fixture zone (lamps, pendant arms), kept as one class. Only opaque (> 0.2), small (< 0.3 m) Gaussians are used.
"""
import json, os, sys
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plyio import read_ply, write_ply

TOL, VOX, MIN_PTS, MIN_SIZE = 0.05, 0.04, 150, 0.12
ply, rb_path, op_path, out = sys.argv[1:5]; label = sys.argv[5] if len(sys.argv) > 5 else os.path.basename(ply)
os.makedirs(out + "/segments", exist_ok=True)
v = read_ply(ply); names = v.dtype.names
P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
gauss = "opacity" in names
if gauss:
    op = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
    sc = np.exp(np.stack([v[k] for k in names if k.startswith("scale_")], 1).astype(np.float64)).max(1)
    use = (op > 0.2) & (sc < 0.3)
    rgb = np.clip(0.5 + 0.28209479 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1)
else:
    use = np.ones(len(P), bool)
    rgb = np.stack([v["red"], v["green"], v["blue"]], 1) / 255.0 if "red" in names else np.full((len(P), 3), 0.5)
rb = json.load(open(rb_path)); B = rb["bounds"]; F = rb["wall_faces_m"]
openings = json.load(open(op_path)); openings = openings.get("openings", openings) if isinstance(openings, dict) else openings
inside = use & (P[:, 0] > B["x_min"] - 0.3) & (P[:, 0] < B["x_max"] + 0.3) & (P[:, 1] > B["y_min"] - 0.3) & (P[:, 1] < B["y_max"] + 0.3) \
    & (P[:, 2] > B["z_min"] - 0.3) & (P[:, 2] < B["z_max"] + 0.3)


def peak(vals, lo, hi, step=0.01):
    """Coordinate of the strongest surface layer in [lo, hi] (histogram peak, refined by the mean of points within 2 cm)."""
    s = vals[(vals > lo) & (vals < hi)]
    if len(s) < 50: return None
    h, e = np.histogram(s, bins=max(1, int((hi - lo) / step)), range=(lo, hi)); c = e[np.argmax(h)] + step / 2
    near = s[np.abs(s - c) < 0.02]; return float(near.mean()) if len(near) else float(c)


Q = P[inside]
z_floor = peak(Q[:, 2], -0.3, 0.4)
z_ceil = peak(Q[:, 2], 2.3, B["z_max"] + 0.2)                       # main ceiling surface (strongest layer)
z_top = float(np.percentile(Q[Q[:, 2] > z_ceil - 0.1, 2], 99.0))   # highest ceiling parts (recesses)
Z_FIX = z_ceil - 0.6                                               # above: ceiling-mounted equipment zone
walls = {}
for k, ax, sgn in (("x_min", 0, -1), ("x_max", 0, 1), ("y_min", 1, -1), ("y_max", 1, 1)):
    f = F[k]; mid = (Q[:, 2] > z_floor + 0.3) & (Q[:, 2] < z_ceil - 0.3)
    walls[k] = peak(Q[mid, ax], f - 0.35, f + 0.35) or f
cls = np.full(len(P), "outside", object); cls[inside] = "object"
z = P[:, 2]
cls[inside & (np.abs(z - z_floor) < TOL)] = "floor"
cls[inside & (z > z_ceil - TOL)] = "ceiling"
for k, (ax, sgn) in {"x_min": (0, -1), "x_max": (0, 1), "y_min": (1, -1), "y_max": (1, 1)}.items():
    d = sgn * (P[:, ax] - walls[k])                                 # > 0 behind the wall face (niches, door recesses)
    cls[inside & (cls == "object") & (d > -TOL) & (z > z_floor + TOL) & (z < z_ceil - TOL)] = "wall_" + k
cls[inside & (cls == "object") & (z > Z_FIX)] = "ceiling_fixture"     # lamps, pendant arms, rails, ducts (clustered separately)
cls[~use] = "transparent_or_large"
# object clusters: connected components of occupied voxels
oi = np.where(cls == "object")[0]; O = P[oi]
lo = np.array([walls["x_min"], walls["y_min"], z_floor]) - VOX
idx = np.floor((O - lo) / VOX).astype(int); shape = idx.max(0) + 1
occ = np.zeros(shape, np.int32); np.add.at(occ, tuple(idx.T), 1)
lab, nlab = ndimage.label(occ >= 2)                                  # 6-connectivity: thin diagonal bridges do not merge objects
pl = lab[tuple(idx.T)]
objs = []
for l in range(1, nlab + 1):
    m = pl == l
    if m.sum() < MIN_PTS: continue
    X = O[m]; ext = X.max(0) - X.min(0)
    if ext.max() < MIN_SIZE: continue
    objs.append((m.sum(), l, X, oi[m]))
objs.sort(key=lambda t: -t[0])
seg = np.full(len(P), -1); res_objs = []
for i, (n, l, X, gi) in enumerate(objs):
    seg[gi] = i
    rect = cv2.minAreaRect(X[:, :2].astype(np.float32)); (cx, cy), (w, h), ang = rect
    dists = {"x_min": float(X[:, 0].min() - walls["x_min"]), "x_max": float(walls["x_max"] - X[:, 0].max()),
             "y_min": float(X[:, 1].min() - walls["y_min"]), "y_max": float(walls["y_max"] - X[:, 1].max())}
    res_objs.append(dict(id=i, gaussians=int(n), centre_xy=[round(float(cx), 3), round(float(cy), 3)],
                         footprint_m=[round(float(max(w, h)), 3), round(float(min(w, h)), 3)], footprint_angle_deg=round(float(ang), 1),
                         bottom_m=round(float(X[:, 2].min() - z_floor), 3), top_m=round(float(X[:, 2].max() - z_floor), 3),
                         height_m=round(float(X[:, 2].max() - X[:, 2].min()), 3),
                         bbox_min=np.round(X.min(0), 3).tolist(), bbox_max=np.round(X.max(0), 3).tolist(),
                         distance_to_walls_m={k: round(d, 3) for k, d in dists.items()},
                         nearest_wall=min(dists, key=dists.get), nearest_wall_distance_m=round(min(dists.values()), 3),
                         mean_colour=np.round(rgb[gi].mean(0), 3).tolist()))
# gaps between the largest objects (closest points in the floor plan)
big = res_objs[:12]; trees = {o["id"]: cKDTree(objs[o["id"]][2][:, :2]) for o in big}; gaps = []
for a in range(len(big)):
    for b in range(a + 1, len(big)):
        A = objs[big[a]["id"]][2][:, :2]; d, _ = trees[big[b]["id"]].query(A[:: max(1, len(A) // 3000)])
        gaps.append(dict(a=big[a]["id"], b=big[b]["id"], gap_m=round(float(d.min()), 3),
                         centre_distance_m=round(float(np.hypot(*(np.array(big[a]["centre_xy"]) - big[b]["centre_xy"]))), 3)))
room = dict(length_x_m=round(walls["x_max"] - walls["x_min"], 3), width_y_m=round(walls["y_max"] - walls["y_min"], 3),
            ceiling_height_main_m=round(z_ceil - z_floor, 3), ceiling_height_max_m=round(z_top - z_floor, 3),
            floor_area_m2=round((walls["x_max"] - walls["x_min"]) * (walls["y_max"] - walls["y_min"]), 2),
            volume_m3=round((walls["x_max"] - walls["x_min"]) * (walls["y_max"] - walls["y_min"]) * (z_ceil - z_floor), 1),
            planes=dict(floor_z=round(z_floor, 3), ceiling_z=round(z_ceil, 3), **{k: round(w, 3) for k, w in walls.items()}))
ops = [dict(name=o["name"], wall=o["wall"], width_m=round(o["u_range"][1] - o["u_range"][0], 3), height_m=round(o["v_range"][1] - o["v_range"][0], 3),
            sill_m=round(o["v_range"][0] - z_floor, 3), top_m=round(o["v_range"][1] - z_floor, 3), sessions=o.get("apply_sessions")) for o in openings]
counts = {c: int((cls == c).sum()) for c in sorted(set(cls))}
M = dict(model=label, source=os.path.abspath(ply), units=rb["units"], scale_note="All lengths scale with the provisional metric scale (camera height assumption, +-10 %). "
         "One measured reference length in the real room fixes it: multiply every value by (true length / model length).",
         room=room, openings=ops, class_counts=counts, objects=res_objs, object_gaps=sorted(gaps, key=lambda g: g["gap_m"]),
         parameters=dict(plane_tolerance_m=TOL, voxel_m=VOX, min_gaussians=MIN_PTS, min_size_m=MIN_SIZE, opacity_min=0.2 if gauss else None))
json.dump(M, open(out + "/measurements.json", "w"), indent=1)
# per-class and per-object PLY subsets (all original properties)
for c in sorted(set(cls)):
    if c != "outside": write_ply(out + "/segments/%s.ply" % c, v[cls == c])
for o in res_objs[:40]: write_ply(out + "/segments/obj_%02d.ply" % o["id"], v[seg == o["id"]])
pal = {"floor": (150, 120, 90), "ceiling": (230, 230, 230), "wall_x_min": (90, 140, 220), "wall_x_max": (60, 100, 200), "wall_y_min": (120, 170, 240),
       "wall_y_max": (40, 80, 170), "ceiling_fixture": (250, 200, 0), "transparent_or_large": (60, 60, 60), "object": (255, 0, 255)}
col = np.zeros((len(P), 3), np.uint8)
for c, k in pal.items(): col[cls == c] = k
rng = np.random.default_rng(1); oc = rng.integers(60, 255, (max(1, len(res_objs)), 3))
for o in res_objs: col[seg == o["id"]] = oc[o["id"]]
keep = cls != "outside"
cv = np.zeros(keep.sum(), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
cv["x"], cv["y"], cv["z"] = P[keep].T.astype(np.float32); cv["red"], cv["green"], cv["blue"] = col[keep].T
write_ply(out + "/segmented_colours.ply", cv)
# floor plan
fig, ax = plt.subplots(figsize=(10, 11))
S = P[keep][:: max(1, keep.sum() // 400000)]; Sc = col[keep][:: max(1, keep.sum() // 400000)]
ax.scatter(S[:, 0], S[:, 1], s=0.2, c=Sc / 255.0)
ax.add_patch(plt.Rectangle((walls["x_min"], walls["y_min"]), room["length_x_m"], room["width_y_m"], fill=False, ec="k", lw=1.5))
for o in openings:
    u0, u1 = o["u_range"]
    if o["wall"].startswith("x"): ax.plot([walls[o["wall"]]] * 2, [u0, u1], c="orange", lw=5)
    else: ax.plot([u0, u1], [walls[o["wall"]]] * 2, c="orange", lw=5)
for o in res_objs[:25]:
    box = cv2.boxPoints(((o["centre_xy"][0], o["centre_xy"][1]), tuple(o["footprint_m"]) if True else None, o["footprint_angle_deg"]))
    X = objs[o["id"]][2]; r = cv2.minAreaRect(X[:, :2].astype(np.float32)); box = cv2.boxPoints(r)
    ax.add_patch(plt.Polygon(box, fill=False, ec="red", lw=1))
    ax.text(o["centre_xy"][0], o["centre_xy"][1], "%d\n%.2fx%.2f\nh%.2f" % (o["id"], o["footprint_m"][0], o["footprint_m"][1], o["top_m"]), fontsize=7, ha="center", va="center", color="darkred")
ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
ax.set_title("%s: %.2f x %.2f m, ceiling %.2f m (max %.2f m), %d objects (provisional scale)" % (label, room["length_x_m"], room["width_y_m"],
             room["ceiling_height_main_m"], room["ceiling_height_max_m"], len(res_objs)), fontsize=9)
fig.savefig(out + "/topview.png", dpi=130, bbox_inches="tight")
# markdown table
L = ["# Segmentation and measurements: %s" % label, "", "Provisional metric scale (camera height assumption, +-10 %); see the note in measurements.json.", "",
     "## Room", "", "| Quantity | Value |", "|---|---|",
     "| Length (x, wall to wall) | %.2f m |" % room["length_x_m"], "| Width (y, wall to wall) | %.2f m |" % room["width_y_m"],
     "| Ceiling height, main surface | %.2f m |" % room["ceiling_height_main_m"], "| Ceiling height, highest parts | %.2f m |" % room["ceiling_height_max_m"],
     "| Floor area | %.1f m2 |" % room["floor_area_m2"], "| Volume (to main ceiling) | %.0f m3 |" % room["volume_m3"], "",
     "## Openings (area seen through; for doors this is not the frame size)", "", "| Name | Wall | Width | Height | Sill above floor |", "|---|---|---|---|---|"]
L += ["| %s | %s | %.2f m | %.2f m | %.2f m |" % (o["name"], o["wall"], o["width_m"], o["height_m"], o["sill_m"]) for o in ops]
L += ["", "## Objects (largest 25)", "", "| ID | Gaussians | Footprint | Top above floor | Centre (x, y) | Nearest wall | Distance |", "|---|---|---|---|---|---|---|"]
L += ["| %d | %d | %.2f x %.2f m | %.2f m | %.2f, %.2f | %s | %.2f m |" % (o["id"], o["gaussians"], o["footprint_m"][0], o["footprint_m"][1], o["top_m"],
      o["centre_xy"][0], o["centre_xy"][1], o["nearest_wall"], o["nearest_wall_distance_m"]) for o in res_objs[:25]]
L += ["", "## Smallest gaps between the 12 largest objects", "", "| Objects | Gap | Centre distance |", "|---|---|---|"]
L += ["| %d - %d | %.2f m | %.2f m |" % (g["a"], g["b"], g["gap_m"], g["centre_distance_m"]) for g in sorted(gaps, key=lambda g: g["gap_m"])[:15]]
L += ["", "Class counts: " + ", ".join("%s %d" % kv for kv in counts.items())]
open(out + "/measurements.md", "w").write("\n".join(L) + "\n")
print("room %.2f x %.2f m, ceiling %.2f (max %.2f) m | %d objects | classes %s" % (room["length_x_m"], room["width_y_m"], room["ceiling_height_main_m"],
      room["ceiling_height_max_m"], len(res_objs), counts))
