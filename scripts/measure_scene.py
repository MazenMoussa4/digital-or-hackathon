#!/usr/bin/env python
"""Robot / operating-table localisation and minimum surface-to-surface distances (directive sections 4-6).

usage: measure_scene.py <seg_dir> <metric_scale.json> <room_bounds.json> <names.json> <out_dir> [<aligned_model_dir> <images_dir> <photo> ...]
<seg_dir>    output of seg_open3d.py (labels.npz, segments.json), dataset frame (model units)
<names.json> manual identification: {"robot": <instance id>, "table": <instance id>, "names": {"<id>": "<label>", ...}}
             (ids from segments.json, confirmed visually in reference photos)
Everything written to <out_dir> is METRIC (dataset frame x scale_factor; z up, floor z = 0):
  objects.json, distances.csv, room_segmented.ply, boxes_lineset.ply,
  screenshots/{01_segmentation_topview, 02_robot_localisation, 03_distances}.png, screenshots/photo_*.jpg (optional photo overlays)
Distances: minimum over the voxelised (2 cm) surface points of one object to the other object's points (KD-tree), or to the wall plane.
"""
import json, os, sys, csv
import numpy as np, cv2, open3d as o3d
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

seg, scale_path, rb_path, names_path, out = sys.argv[1:6]; photo_args = sys.argv[6:]
os.makedirs(out + "/screenshots", exist_ok=True)
S = json.load(open(seg + "/segments.json")); L = np.load(seg + "/labels.npz")
X0, lab, col = L["points"].astype(np.float64), L["labels"], L["colours"]
sc = json.load(open(scale_path)); s = float(sc["scale_factor"])
RB = json.load(open(rb_path)); NM = json.load(open(names_path))
X = X0 * s
MINPTS = int(NM.get("min_points", 150))
inst = {d["id"]: d for d in S["instances"]}
STATUS = "PROVISIONAL (metric scale from a single reference: operating-table length 2.525 m; no independent validation measurement)"

def pts(i): return X[lab == 1000 + i]
def box_m(d):
    b = d["box"]; return dict(centre=[round(c * s, 3) for c in b["centre"]], size=[round(c * s, 3) for c in b["size"]], yaw_deg=b["yaw_deg"])
def corners(d):  # metric footprint corners
    b = d["box"]; return cv2.boxPoints(((b["centre"][0] * s, b["centre"][1] * s), (b["size"][0] * s, b["size"][1] * s), b["yaw_deg"])).astype(np.float64)

# ---- walls: RANSAC planes if found, otherwise the room-bounds wall faces (axis-aligned)
walls = {}
for p in S["planes"]:
    if p["kind"].startswith("wall"):
        n = np.array(p["normal"], float); n /= np.linalg.norm(n); P = X[lab == p["id"]]
        walls[p["kind"]] = dict(normal=n, offset=float(np.median(P @ n)), source="RANSAC plane (%d pts; %s)" % (len(P), p.get("rule", "global RANSAC")))
for k, v in RB["wall_faces_m"].items():
    key = "wall_%s_%s" % (k[0], k[2:])
    if key not in walls:
        n = np.array([1.0, 0, 0]) if k[0] == "x" else np.array([0, 1.0, 0])
        walls[key] = dict(normal=n, offset=float(v) * s, source="room-bounds wall face (wall not segmented as plane)")

def dist_sets(A, B):
    d, j = cKDTree(B).query(A, k=1); i = int(np.argmin(d)); return float(d[i]), A[i], B[j[i]]
def dist_wall(A, w):
    sd = A @ w["normal"] - w["offset"]; i = int(np.argmin(np.abs(sd))); return float(abs(sd[i])), A[i], A[i] - sd[i] * w["normal"]

# ---- objects: identified by manually confirmed reference positions (dataset frame), so the names carry over between segmentations
big = [d for d in S["instances"] if d["points"] >= MINPTS]
trees = {d["id"]: cKDTree(X0[lab == 1000 + d["id"]]) for d in big}
names, cls_of, notes, missing = {}, {}, {}, []
for e in NM["objects"]:
    if "id" in e: best, dbest = int(e["id"]), 0.0
    else:
        dists = {i: t.query(np.array(e["ref"], float))[0] for i, t in trees.items() if i not in names}
        best = min(dists, key=dists.get); dbest = dists[best]
    if dbest > float(e.get("tol", 0.25)): missing.append(e["name"]); continue
    names[best] = e["name"]; cls_of[best] = e["cls"]; notes[best] = e.get("note", "")
ROBOT = [i for i, c in cls_of.items() if c == "robot"][0]; TABLE = [i for i, c in cls_of.items() if c == "operating_table"][0]
if missing: print("NOT FOUND in this segmentation:", missing)
R, T = pts(ROBOT), pts(TABLE)
near = [(inst[i], dist_sets(R, pts(i))[0], dist_sets(T, pts(i))[0]) for i, c in cls_of.items() if c == "nearby_equipment"]
near.sort(key=lambda t: min(t[1], t[2]))
objs = []
def obj_entry(d, cls):
    P = pts(d["id"])
    return dict(id=d["id"], name=names.get(d["id"], "segment_%d" % d["id"]), cls=cls, zone=d["zone"], points=d["points"],
                centroid_m=np.round(P.mean(0), 3).tolist(), aabb_min_m=np.round(P.min(0), 3).tolist(), aabb_max_m=np.round(P.max(0), 3).tolist(),
                upright_box_m=box_m(d), footprint_corners_m=np.round(corners(d), 3).tolist(), mean_colour=d["mean_colour"],
                identification=("manually confirmed in reference photos" if d["id"] in names else "automatic geometric segment (unlabelled)"),
                note=notes.get(d["id"], ""))
objs.append(obj_entry(inst[ROBOT], "robot")); objs.append(obj_entry(inst[TABLE], "operating_table"))
for d, dr, dt in near: objs.append(obj_entry(d, "nearby_equipment"))
for d in S["instances"]:
    if d["id"] not in names and d["points"] >= MINPTS: objs.append(obj_entry(d, "other_segment"))

# ---- distances
rows = []
def add(a, b, dist, pa, pb, method):
    rows.append(dict(object_a=a, object_b=b, min_distance_m=round(dist, 3), point_a_m=np.round(pa, 3).tolist(), point_b_m=np.round(pb, 3).tolist(), method=method, status=STATUS))
add("robot", "operating_table", *dist_sets(R, T), "point-to-point (KD-tree, 2 cm voxels)")
for k, w in sorted(walls.items()):
    add("robot", k, *dist_wall(R, w), "point-to-plane; " + w["source"])
for k, w in sorted(walls.items()):
    add("operating_table", k, *dist_wall(T, w), "point-to-plane; " + w["source"])
for d, dr, dt in near:
    nm = names[d["id"]]; P = pts(d["id"])
    add("robot", nm, *dist_sets(R, P), "point-to-point (KD-tree, 2 cm voxels)")
    add("operating_table", nm, *dist_sets(T, P), "point-to-point (KD-tree, 2 cm voxels)")
with open(out + "/distances.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["object_a", "object_b", "min_distance_m", "closest_point_a_xyz_m", "closest_point_b_xyz_m", "method", "status"])
    for r in rows: wr.writerow([r["object_a"], r["object_b"], "%.3f" % r["min_distance_m"], " ".join("%.3f" % v for v in r["point_a_m"]), " ".join("%.3f" % v for v in r["point_b_m"]), r["method"], r["status"]])
json.dump(dict(frame="metric dataset frame: x/y horizontal, z up, floor z = 0, units metres (dataset coordinates x %.4f)" % s,
               scale=dict(factor=s, reference=sc["reference"], uncertainty=sc["uncertainty"]), status=STATUS,
               source_segmentation=os.path.abspath(seg), objects=objs,
               walls={k: dict(normal=np.round(w["normal"], 4).tolist(), offset_m=round(w["offset"], 3), source=w["source"]) for k, w in walls.items()},
               distances=rows), open(out + "/objects.json", "w"), indent=1)

# ---- metric segmented cloud + boxes for Blender
rng = np.random.default_rng(7); icol = rng.uniform(0.15, 1.0, (len(S["instances"]) + 1, 3))
oc = np.full((len(X), 3), 0.3)
for p in S["planes"]: oc[lab == p["id"]] = {"floor": (0.55, 0.45, 0.35), "ceiling": (0.85, 0.85, 0.85)}.get(p["kind"], (0.35, 0.55, 0.9))
for d in S["instances"]: oc[lab == 1000 + d["id"]] = icol[d["id"]]
oc[lab == 1000 + ROBOT] = (0.95, 0.1, 0.1); oc[lab == 1000 + TABLE] = (0.1, 0.3, 0.95)
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)); pc.colors = o3d.utility.Vector3dVector(oc)
o3d.io.write_point_cloud(out + "/room_segmented.ply", pc, write_ascii=False)
E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
bp, bl, bc = [], [], []
for o in objs[:40]:
    c4 = np.array(o["footprint_corners_m"]); z0, z1 = o["aabb_min_m"][2], o["aabb_max_m"][2]; base = len(bp)
    bp += [[x, y, z0] for x, y in c4] + [[x, y, z1] for x, y in c4]; bl += [[base + i, base + j] for i, j in E]
    bc += [[0.95, 0.1, 0.1] if o["cls"] == "robot" else [0.1, 0.3, 0.95] if o["cls"] == "operating_table" else [1.0, 0.75, 0.0] if o["cls"] == "nearby_equipment" else [0.6, 0.6, 0.6]] * 12
ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.array(bp)), o3d.utility.Vector2iVector(np.array(bl))); ls.colors = o3d.utility.Vector3dVector(np.array(bc))
o3d.io.write_line_set(out + "/boxes_lineset.ply", ls)

# ---- screenshots (matplotlib renders of the metric data; no custom viewer)
below = X[:, 2] < (2.3 * s)  # hide the ceiling layer in top views
struct = np.isin(lab, [p["id"] for p in S["planes"]])
def draw_box(ax, o, c, lw=1.5, text=None):
    ax.add_patch(Polygon(np.array(o["footprint_corners_m"]), closed=True, fill=False, ec=c, lw=lw))
    if text: ax.text(o["centroid_m"][0], o["centroid_m"][1], text, fontsize=7, ha="center", va="center", color="k", bbox=dict(fc="w", ec=c, alpha=0.8, pad=1))
wl = [(k, w) for k, w in walls.items()]
def draw_walls(ax):
    xmn = walls["wall_x_min"]["offset"] if "wall_x_min" in walls else None
    for k, w in wl:
        if abs(w["normal"][0]) > 0.9: ax.axvline(w["offset"] / w["normal"][0], c="0.4", lw=2, ls="-" if "RANSAC" in w["source"] else "--")
        elif abs(w["normal"][1]) > 0.9: ax.axhline(w["offset"] / w["normal"][1], c="0.4", lw=2, ls="-" if "RANSAC" in w["source"] else "--")
# 1 segmentation
fig, ax = plt.subplots(figsize=(11, 12)); m = below & ~(lab == -1)
ax.scatter(X[m & struct, 0], X[m & struct, 1], s=0.2, c=oc[m & struct], alpha=0.25, rasterized=True)
ax.scatter(X[m & ~struct, 0], X[m & ~struct, 1], s=0.3, c=oc[m & ~struct], rasterized=True)
for o in objs:
    if o["cls"] != "other_segment": draw_box(ax, o, "r" if o["cls"] == "robot" else "b" if o["cls"] == "operating_table" else "darkorange", 1.5, o["name"])
draw_walls(ax); ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(True, lw=0.3)
ax.set_title("Open3D segmentation (top view, ceiling hidden): %d coloured instances, planes: %s\nvoxel 2 cm, SOR, RANSAC planes, DBSCAN; boxes = identified objects; metric scale %.4f (PROVISIONAL)" %
             (len(S["instances"]), ", ".join(sorted(set(p["kind"] for p in S["planes"]))), s), fontsize=10)
fig.savefig(out + "/screenshots/01_segmentation_topview.png", dpi=120, bbox_inches="tight"); plt.close(fig)
# 2 robot localisation: top view zoom + two elevations
ro = objs[0]; to = objs[1]; c = np.array(ro["centroid_m"])
fig, axs = plt.subplots(1, 3, figsize=(22, 8), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
zoom = (np.abs(X[:, 0] - c[0]) < 3.2) & (np.abs(X[:, 1] - c[1]) < 3.2)
ax = axs[0]; mm = zoom & below & ~struct
ax.scatter(X[mm, 0], X[mm, 1], s=0.4, c=np.where((lab[mm] == 1000 + ROBOT)[:, None], [[0.95, 0.1, 0.1]], np.where((lab[mm] == 1000 + TABLE)[:, None], [[0.1, 0.3, 0.95]], [[0.65, 0.65, 0.65]])), rasterized=True)
for o in objs:
    if o["cls"] in ("robot", "operating_table", "nearby_equipment"): draw_box(ax, o, "r" if o["cls"] == "robot" else "b" if o["cls"] == "operating_table" else "orange", 1.5, o["name"])
draw_walls(ax); ax.plot(*c[:2], "k+", ms=14, mew=2)
ax.set_xlim(c[0] - 3.2, c[0] + 3.2); ax.set_ylim(c[1] - 3.2, c[1] + 3.2); ax.set_aspect("equal"); ax.grid(True, lw=0.3); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
ax.set_title("Robot (red) relative to table (blue) and nearby equipment (orange) - top view\nrobot centroid (%.2f, %.2f, %.2f) m; box %.2f x %.2f x %.2f m, yaw %.0f deg" %
             (*ro["centroid_m"], *ro["upright_box_m"]["size"], ro["upright_box_m"]["yaw_deg"]), fontsize=10)
for ax, (i, j, nm) in zip(axs[1:], [(0, 2, "x"), (1, 2, "y")]):
    mm = zoom & ~struct & (np.abs(X[:, 1 - i] - c[1 - i]) < 2.0)
    ax.scatter(X[mm, i], X[mm, 2], s=0.3, c=np.where((lab[mm] == 1000 + ROBOT)[:, None], [[0.95, 0.1, 0.1]], np.where((lab[mm] == 1000 + TABLE)[:, None], [[0.1, 0.3, 0.95]], [[0.65, 0.65, 0.65]])), rasterized=True)
    ax.axhline(0, c="0.3", lw=2); ax.set_aspect("equal"); ax.grid(True, lw=0.3); ax.set_xlabel(nm + " [m]"); ax.set_ylabel("z [m]")
    ax.set_xlim(c[i] - 3.0, c[i] + 3.0); ax.set_ylim(-0.1, 3.0); ax.set_title("elevation along %s (slab +-2 m around the robot)" % nm, fontsize=10)
fig.savefig(out + "/screenshots/02_robot_localisation.png", dpi=110, bbox_inches="tight"); plt.close(fig)
# 3 distances
fig, ax = plt.subplots(figsize=(13, 12)); mm = zoom & below & ~struct
ax.scatter(X[mm, 0], X[mm, 1], s=0.4, c=np.where((lab[mm] == 1000 + ROBOT)[:, None], [[0.95, 0.1, 0.1]], np.where((lab[mm] == 1000 + TABLE)[:, None], [[0.1, 0.3, 0.95]], [[0.7, 0.7, 0.7]])), rasterized=True)
for o in objs:
    if o["cls"] in ("robot", "operating_table", "nearby_equipment"): draw_box(ax, o, "r" if o["cls"] == "robot" else "b" if o["cls"] == "operating_table" else "orange", 1.0)
draw_walls(ax)
for r in rows:
    if r["object_a"] != "robot" and not r["object_b"].startswith("wall") and r["object_b"] != "robot": continue
    if r["object_b"].startswith("wall") and r["min_distance_m"] > 4.0: continue
    a, b = np.array(r["point_a_m"]), np.array(r["point_b_m"])
    cl = "m" if r["object_b"].startswith("wall") else "g" if r["object_b"] == "operating_table" else "darkorange"
    if r["object_a"] == "operating_table": cl = "c"
    ax.plot([a[0], b[0]], [a[1], b[1]], "-", c=cl, lw=2); ax.plot([a[0], b[0]], [a[1], b[1]], "o", c=cl, ms=4)
    mid = (a + b) / 2; ax.text(mid[0], mid[1], "%s-%s\n%.2f m" % (r["object_a"].replace("operating_", ""), r["object_b"].replace("operating_", ""), r["min_distance_m"]), fontsize=7,
                               bbox=dict(fc="w", ec=cl, alpha=0.85, pad=1))
B = np.r_[X[below].min(0)[:2], X[below].max(0)[:2]]; ax.set_xlim(B[0] - 0.3, B[2] + 0.3); ax.set_ylim(B[1] - 0.3, B[3] + 0.3); ax.set_aspect("equal"); ax.grid(True, lw=0.3); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
ax.set_title("Minimum surface-to-surface distances (3D, drawn in top view) - PROVISIONAL metric scale %.4f\nwalls: solid = RANSAC plane, dashed = room-bounds wall face" % s, fontsize=10)
fig.savefig(out + "/screenshots/03_distances.png", dpi=120, bbox_inches="tight"); plt.close(fig)

# ---- optional photo overlays (manual confirmation): robot / table / nearby equipment boxes in registered photos
if len(photo_args) >= 3:
    import pycolmap
    mdl, imgs = photo_args[:2]; rec = pycolmap.Reconstruction(mdl); byname = {im.name: im for im in rec.images.values()}
    for nmimg in photo_args[2:]:
        im = byname.get(nmimg)
        if im is None: print("not registered:", nmimg); continue
        cam = rec.cameras[im.camera_id]; img = cv2.imread(imgs + "/" + nmimg); Tm = im.cam_from_world.matrix(); th = max(2, img.shape[1] // 500)
        for o in objs:
            if o["cls"] not in ("robot", "operating_table", "nearby_equipment"): continue
            c4 = np.array(o["footprint_corners_m"]) / s; z0, z1 = o["aabb_min_m"][2] / s, o["aabb_max_m"][2] / s
            W = np.array([[x, y, z0] for x, y in c4] + [[x, y, z1] for x, y in c4] + [list(np.array(o["centroid_m"]) / s)]); Pc = (Tm @ np.c_[W, np.ones(9)].T).T
            if (Pc[:, 2] < 0.2).any(): continue
            uv = np.int32(np.asarray(cam.img_from_cam(np.ascontiguousarray(Pc[:, :2] / Pc[:, 2:3]))))
            clr = (0, 0, 255) if o["cls"] == "robot" else (255, 80, 0) if o["cls"] == "operating_table" else (0, 190, 255)
            for i, j in E: cv2.line(img, tuple(uv[i]), tuple(uv[j]), clr, th)
            t = o["name"]; cv2.putText(img, t, tuple(uv[8]), 0, th * 0.9, (255, 255, 255), th * 4); cv2.putText(img, t, tuple(uv[8]), 0, th * 0.9, clr, th * 2)
        f = 1600 / max(img.shape[:2]); cv2.imwrite(out + "/screenshots/photo_" + nmimg.split("/")[-1].replace(".png", ".jpg"), cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("objects: %d (robot %d, table %d, nearby %d) | distances: %d rows" % (len(objs), ROBOT, TABLE, len(near), len(rows)))
for r in rows: print("  %-16s %-26s %.3f m" % (r["object_a"], r["object_b"], r["min_distance_m"]))
