#!/usr/bin/env python
"""Open3D segmentation of the room: voxel downsampling, statistical outlier removal, RANSAC planes (floor, ceiling, walls),
DBSCAN instances (equipment and objects) with upright 3D bounding boxes.

usage: seg_open3d.py <cloud.ply> <room_bounds.json> <out_dir> [label]
<cloud.ply>: 3DGS Gaussian PLY (centres of opaque, small Gaussians are used) or a plain x,y,z[,red,green,blue] point cloud,
             dataset frame (z up, floor z = 0, provisional metres).
Outputs: room_segmented.ply (instance colours; planes in fixed colours), boxes_lineset.ply (box edges, for Blender),
         segments.json (planes + instances: points, centroid, AABB, upright box = footprint rectangle x z-range),
         labels.npz (points, colours, label per point: -1 noise, 0..P-1 planes, 1000+i instances).
"""
import json, os, sys
import numpy as np, open3d as o3d, cv2
o3d.utility.random.seed(0)  # reproducible RANSAC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plyio import read_ply

VOXEL, SOR_NB, SOR_STD = 0.02, 20, 2.0
PLANE_DIST, PLANE_MIN_FRAC = 0.03, 0.02
EPS, MIN_PTS, MIN_CLUSTER = 0.06, 12, 80
src, rb_path, out = sys.argv[1:4]; label = sys.argv[4] if len(sys.argv) > 4 else os.path.basename(src)
os.makedirs(out, exist_ok=True)
v = read_ply(src); n = v.dtype.names
P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
if "opacity" in n:
    op = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
    sc = np.exp(np.stack([v[k] for k in n if k.startswith("scale_")], 1).astype(np.float64)).max(1)
    keep = (op > 0.15) & (sc < 0.2)
    C = np.clip(0.5 + 0.28209479 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1)
else:
    keep = np.ones(len(P), bool)
    C = np.stack([v["red"], v["green"], v["blue"]], 1) / 255.0 if "red" in n else np.full((len(P), 3), 0.6)
B = json.load(open(rb_path))["bounds"]; m = 0.05
keep &= (P[:, 0] > B["x_min"] - m) & (P[:, 0] < B["x_max"] + m) & (P[:, 1] > B["y_min"] - m) & (P[:, 1] < B["y_max"] + m) & (P[:, 2] > -0.15) & (P[:, 2] < B["z_max"] + m)
pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[keep])); pc.colors = o3d.utility.Vector3dVector(C[keep])
n_in = len(pc.points)
pc = pc.voxel_down_sample(VOXEL); n_vox = len(pc.points)
pc, _ = pc.remove_statistical_outlier(nb_neighbors=SOR_NB, std_ratio=SOR_STD); n_sor = len(pc.points)
X = np.asarray(pc.points); col = np.asarray(pc.colors); N = len(X)
lab = np.full(N, -1, int); rest = np.arange(N); planes = []; held = []
# RANSAC: repeatedly take the dominant plane; keep it if it is structural (floor / ceiling / wall), otherwise set it aside
for it in range(14):
    if len(rest) < 1000: break
    sub = pc.select_by_index(rest.tolist())
    (a, b, c, d), inl = sub.segment_plane(distance_threshold=PLANE_DIST, ransac_n=3, num_iterations=3000)
    inl = rest[np.asarray(inl)]; nrm = np.array([a, b, c]) / np.linalg.norm([a, b, c])
    if len(inl) < PLANE_MIN_FRAC * N: break
    zc = X[inl, 2].mean(); kind = None
    if abs(nrm[2]) > 0.97 and abs(zc) < 0.25: kind = "floor"
    elif abs(nrm[2]) > 0.97 and zc > 2.3: kind = "ceiling"
    elif abs(nrm[2]) < 0.15:
        ax = 0 if abs(nrm[0]) > abs(nrm[1]) else 1; pos = X[inl, ax].mean()
        lo, hi = (B["x_min"], B["x_max"]) if ax == 0 else (B["y_min"], B["y_max"])
        if min(abs(pos - lo), abs(pos - hi)) < 0.7 and X[inl, 2].max() - X[inl, 2].min() > 1.5:
            kind = "wall_%s_%s" % ("xy"[ax], "min" if abs(pos - lo) < abs(pos - hi) else "max")
    if kind is None:
        held.append(inl)
    else:
        lab[inl] = len(planes)
        planes.append(dict(id=len(planes), kind=kind, normal=np.round(nrm, 4).tolist(), offset=round(float(d), 4), points=int(len(inl)),
                           centroid=np.round(X[inl].mean(0), 3).tolist(), z_range=[round(float(X[inl, 2].min()), 3), round(float(X[inl, 2].max()), 3)]))
    rest = np.setdiff1d(rest, inl, assume_unique=True)
# Walls: the global RANSAC is dominated by floor/ceiling and cabinet fronts. Per room-bound wall face: take points in the band
# +-0.6 m whose estimated normal faces the wall axis, histogram their position (2 cm bins), pick the OUTERMOST dense layer that
# is at least 1.8 m tall (the wall itself, not furniture in front of it), then fit the wall plane to that layer with RANSAC.
WF = json.load(open(rb_path)).get("wall_faces_m", {})
for p_ in [p for p in planes if p["kind"].startswith("wall")]:  # walls from the global pass are re-derived below for consistency
    lab[lab == p_["id"]] = -1
planes = [p for p in planes if not p["kind"].startswith("wall")]
for i_, p_ in enumerate(planes):
    if p_["id"] != i_: lab[lab == p_["id"]] = i_; p_["id"] = i_
pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=24)); NRM = np.asarray(pc.normals)
for k, face in WF.items():
    kind = "wall_%s_%s" % (k[0], k[2:]); ax = 0 if k[0] == "x" else 1; sgn = -1 if k.endswith("min") else 1
    band = (lab == -1) & (np.abs(X[:, ax] - face) < 0.6) & (np.abs(NRM[:, ax]) > 0.9) & (X[:, 2] > 0.1)
    if band.sum() < 2000: continue
    v = X[band, ax]; e = np.arange(v.min(), v.max() + 0.02, 0.02); h, e = np.histogram(v, bins=e)
    layers = []
    for j in np.where(h >= 0.3 * h.max())[0]:
        q = band & (np.abs(X[:, ax] - (e[j] + 0.01)) < 0.03)
        z2, z98 = np.percentile(X[q, 2], 2), np.percentile(X[q, 2], 98)
        if z98 >= 2.3 and z2 <= 0.6: layers.append(e[j] + 0.01)  # floor-to-ceiling surface (doors in niches end at ~2.0 m)
    rule = "floor-to-ceiling layer"
    if not layers:  # wall hidden behind equipment: relaxed rule, outermost dense layer at least 1.8 m tall
        for j in np.where(h >= 0.3 * h.max())[0]:
            q = band & (np.abs(X[:, ax] - (e[j] + 0.01)) < 0.03)
            if np.percentile(X[q, 2], 98) - np.percentile(X[q, 2], 2) >= 1.8: layers.append(e[j] + 0.01)
        rule = "relaxed: outermost dense layer >= 1.8 m tall (wall largely hidden behind equipment)"
    print("  %s: band %d pts, layers %s (%s)" % (kind, band.sum(), [round(float(x), 2) for x in layers], rule))
    if not layers: continue
    pos = max(layers, key=lambda x: sgn * x)
    sel = np.where((lab == -1) & (np.abs(X[:, ax] - pos) < 0.06))[0]
    sub = pc.select_by_index(sel.tolist())
    (a_, b_, c_, d_), inl = sub.segment_plane(distance_threshold=PLANE_DIST, ransac_n=3, num_iterations=5000)
    nrm = np.array([a_, b_, c_]) / np.linalg.norm([a_, b_, c_]); inl = sel[np.asarray(inl)]
    print("  %s: layer %.3f -> RANSAC normal %s, %d inliers" % (kind, pos, np.round(nrm, 3).tolist(), len(inl)))
    if abs(nrm[ax]) < 0.99 or len(inl) < 800: continue
    lab[inl] = len(planes)
    planes.append(dict(id=len(planes), kind=kind, normal=np.round(nrm, 4).tolist(), offset=round(float(d_), 4), points=int(len(inl)),
                       centroid=np.round(X[inl].mean(0), 3).tolist(), z_range=[round(float(X[inl, 2].min()), 3), round(float(X[inl, 2].max()), 3)],
                       layer_position=round(float(pos), 3), tall_layers=[round(float(x), 2) for x in layers], rule=rule))
# DBSCAN on everything that is not a structural plane; the ceiling-equipment band (lamps, monitor arms, rails) is clustered on its own.
# Points below 4 cm are left out so that floor remnants / reflections (glossy floor reconstructed too deep) cannot bridge objects.
cand = np.where((lab == -1) & (X[:, 2] > 0.04))[0]
z_ceil = np.mean([p["centroid"][2] for p in planes if p["kind"] == "ceiling"]) if any(p["kind"] == "ceiling" for p in planes) else 2.85
zones = {"floor_standing": cand[X[cand, 2] <= z_ceil - 0.6], "ceiling_mounted": cand[X[cand, 2] > z_ceil - 0.6]}
inst = []
for zone, idx in zones.items():
    if len(idx) < MIN_CLUSTER: continue
    cl = np.asarray(pc.select_by_index(idx.tolist()).cluster_dbscan(eps=EPS, min_points=MIN_PTS))
    for k in range(cl.max() + 1):
        g = idx[cl == k]
        if len(g) < MIN_CLUSTER: continue
        Y = X[g]; ext = Y.max(0) - Y.min(0)
        if ext.max() < 0.1: continue
        r = cv2.minAreaRect(Y[:, :2].astype(np.float32)); (cx, cy), (w, h), ang = r
        if w < h: w, h, ang = h, w, ang + 90
        inst.append(dict(zone=zone, idx=g, points=int(len(g)), centroid=np.round(Y.mean(0), 3).tolist(),
                         aabb_min=np.round(Y.min(0), 3).tolist(), aabb_max=np.round(Y.max(0), 3).tolist(),
                         box=dict(centre=[round(float(cx), 3), round(float(cy), 3), round(float((Y[:, 2].min() + Y[:, 2].max()) / 2), 3)],
                                  size=[round(float(w), 3), round(float(h), 3), round(float(ext[2]), 3)], yaw_deg=round(float(ang % 180), 1)),
                         mean_colour=np.round(col[g].mean(0), 3).tolist()))
inst.sort(key=lambda d: -d["points"])
for i, d in enumerate(inst): d["id"] = i; lab[d["idx"]] = 1000 + i
# outputs
rng = np.random.default_rng(7); icol = rng.uniform(0.15, 1.0, (max(1, len(inst)), 3))
pcol = {"floor": (0.55, 0.45, 0.35), "ceiling": (0.85, 0.85, 0.85)}
out_col = np.full((N, 3), 0.25)
for p in planes: out_col[lab == p["id"]] = pcol.get(p["kind"], (0.35, 0.55, 0.9) if "x" in p["kind"] else (0.25, 0.4, 0.8))
for d in inst: out_col[lab == 1000 + d["id"]] = icol[d["id"]]
seg = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)); seg.colors = o3d.utility.Vector3dVector(out_col)
o3d.io.write_point_cloud(out + "/room_segmented.ply", seg, write_ascii=False)
ls = o3d.geometry.LineSet(); pts, lines, lcol = [], [], []
E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
for d in inst[:60]:
    b = d["box"]; c4 = cv2.boxPoints(((b["centre"][0], b["centre"][1]), (b["size"][0], b["size"][1]), b["yaw_deg"]))
    z0, z1 = d["aabb_min"][2], d["aabb_max"][2]; base = len(pts)
    pts += [[x, y, z0] for x, y in c4] + [[x, y, z1] for x, y in c4]; lines += [[base + i, base + j] for i, j in E]; lcol += [icol[d["id"]].tolist()] * 12
ls.points = o3d.utility.Vector3dVector(np.array(pts) if pts else np.zeros((0, 3))); ls.lines = o3d.utility.Vector2iVector(np.array(lines) if lines else np.zeros((0, 2), int))
ls.colors = o3d.utility.Vector3dVector(np.array(lcol) if lcol else np.zeros((0, 3)))
o3d.io.write_line_set(out + "/boxes_lineset.ply", ls)
np.savez_compressed(out + "/labels.npz", points=X.astype(np.float32), colours=col.astype(np.float32), labels=lab)
json.dump(dict(source=os.path.abspath(src), label=label, frame="dataset frame: z up, floor z=0, PROVISIONAL metres (unscaled)",
               counts=dict(input=int(keep.sum()), cropped=n_in, after_voxel=n_vox, after_outlier_removal=n_sor),
               parameters=dict(voxel=VOXEL, sor_neighbors=SOR_NB, sor_std=SOR_STD, plane_distance=PLANE_DIST, dbscan_eps=EPS, dbscan_min_points=MIN_PTS, min_cluster=MIN_CLUSTER),
               planes=planes, instances=[{k: val for k, val in d.items() if k != "idx"} for d in inst]), open(out + "/segments.json", "w"), indent=1)
print("%s: %d -> voxel %d -> SOR %d points | planes %s | %d instances (%d floor-standing)" % (label, n_in, n_vox, n_sor,
      [p["kind"] for p in planes], len(inst), sum(d["zone"] == "floor_standing" for d in inst)))
