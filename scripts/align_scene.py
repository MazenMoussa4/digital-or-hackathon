#!/usr/bin/env python
"""Gravity + Manhattan alignment, provisional metric scale and room bounds for a COLMAP model.

usage: align_scene.py <model_dir> <out_dir> [key=value ...]
  cam_height=1.45      assumed height (m) of the hand-held camera above the floor in the walking clips (provisional scale)
  scale_groups=a,b     clips used for the camera-height scale (default: perimeter walks that exist in the model)
  wall_frac=0.2        a wall is the outermost coverage peak with at least this fraction of the strongest peak beyond the cameras
  override=<json>      optional file with manual bounds {"x_min":..,"x_max":..,"y_min":..,"y_max":..,"z_max":..} (aligned metres)

Writes <out_dir>/sparse/{cameras,images,points3D}.bin (aligned, metric), alignment.json, room_bounds.json, room_bounds.png.
Aligned frame: z up, floor at z=0, x/y parallel to the walls, origin at the centre of the room floor.
"""
import csv, json, os, sys
import numpy as np, pycolmap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import DS

model, out = sys.argv[1], sys.argv[2]
opt = dict(a.split("=", 1) for a in sys.argv[3:])
CAM_H = float(opt.get("cam_height", 1.45)); WALL_FRAC = float(opt.get("wall_frac", 0.35)); RECESS_FRAC, RECESS_M = 0.15, 0.5
os.makedirs(out + "/sparse", exist_ok=True)
rec = pycolmap.Reconstruction(model)
man = {r["image"][len("images/"):]: r for r in csv.DictReader(open(DS + "/manifest.csv"))}
rng = np.random.default_rng(0)

P = np.array([p.xyz for p in rec.points3D.values() if p.track.length() >= 3 and p.error <= 2.0])
ims = [im for im in rec.images.values()]
C = np.array([im.projection_center() for im in ims])
G = np.array([man[im.name]["group"] for im in ims])
UP = np.array([im.cam_from_world.rotation.matrix().T @ np.array([0.0, -1.0, 0.0]) for im in ims])  # images are stored upright
print("points used %d of %d | images %d" % (len(P), len(rec.points3D), len(ims)))
S = P[rng.choice(len(P), min(len(P), 150000), replace=False)]
lo, hi = np.percentile(S, 1, axis=0), np.percentile(S, 99, axis=0)
S = S[np.all((S > lo - 0.5 * (hi - lo)) & (S < hi + 0.5 * (hi - lo)), axis=1)]          # drop far outliers for the search
ext = float(np.linalg.norm(hi - lo))


def entropy(v, bw):
    h = np.bincount(((v - v.min()) / bw).astype(int)).astype(float)
    h = h[h > 0] / h.sum()
    return float(-(h * np.log(h)).sum())


# 1) up direction: prior from the camera up vectors, refined by minimising the entropy of the height histogram
u0 = np.median(UP, axis=0); u0 /= np.linalg.norm(u0)
e1 = np.cross(u0, [1.0, 0, 0] if abs(u0[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(u0, e1)
bw = ext / 500
best = (1e9, 0.0, 0.0)
for span, step in ((12.0, 1.0), (1.0, 0.1), (0.1, 0.01)):
    a0, b0 = best[1], best[2]
    for a in np.arange(a0 - span, a0 + span + 1e-9, step):
        for b in np.arange(b0 - span, b0 + span + 1e-9, step):
            u = u0 + np.tan(np.radians(a)) * e1 + np.tan(np.radians(b)) * e2; u /= np.linalg.norm(u)
            s = entropy(S @ u, bw)
            if s < best[0]: best = (s, a, b)
up = u0 + np.tan(np.radians(best[1])) * e1 + np.tan(np.radians(best[2])) * e2; up /= np.linalg.norm(up)
tilt = np.degrees(np.arccos(np.clip(up @ u0, -1, 1)))
print("up: camera prior refined by %.2f deg (entropy %.3f)" % (tilt, best[0]))

# 2) yaw: minimise the entropy of the two horizontal histograms (walls become axis parallel)
x0 = np.cross(up, e1); x0 /= np.linalg.norm(x0); y0 = np.cross(up, x0)
H = np.stack([S @ x0, S @ y0], 1)
best = (1e9, 0.0)
for span, step in ((45.0, 0.5), (0.5, 0.05), (0.05, 0.005)):
    t0 = best[1]
    for t in np.arange(t0 - span, t0 + span + 1e-9, step):
        c, s_ = np.cos(np.radians(t)), np.sin(np.radians(t))
        sc = entropy(c * H[:, 0] + s_ * H[:, 1], bw) + entropy(-s_ * H[:, 0] + c * H[:, 1], bw)
        if sc < best[0]: best = (sc, t)
c, s_ = np.cos(np.radians(best[1])), np.sin(np.radians(best[1]))
ax = c * x0 + s_ * y0; ay = np.cross(up, ax)
R = np.stack([ax, ay, up])                                                               # world -> aligned (rows)
if np.linalg.det(R) < 0: R[1] *= -1
A, CA = P @ R.T, C @ R.T
print("yaw %.2f deg" % best[1])


def coverage(A, axis, lo, hi, nb, cell, sel=None):
    """Per bin along `axis`: number of occupied cells in the plane of the two other axes (area coverage, not point count)."""
    o = [i for i in range(3) if i != axis]
    m = (A[:, axis] >= lo) & (A[:, axis] < hi)
    if sel is not None: m &= sel
    b = ((A[m, axis] - lo) / (hi - lo) * nb).astype(int)
    q = np.floor(A[m][:, o] / cell).astype(np.int64)
    key = np.unique(np.stack([b, q[:, 0], q[:, 1]], 1), axis=0)
    return np.bincount(key[:, 0], minlength=nb).astype(float)


def smooth(h):
    return np.convolve(h, [0.25, 0.5, 0.25], mode="same")


# 3) floor and ceiling (still in SfM units)
cext = CA.max(0) - CA.min(0)
rlo = np.maximum(np.percentile(A, 0.05, axis=0), CA.min(0) - 1.0 * cext.max())           # histogram range: generous, but not driven by far outliers
rhi = np.minimum(np.percentile(A, 99.95, axis=0), CA.max(0) + 1.0 * cext.max())
unit = float(np.linalg.norm((rhi - rlo)[:2])) / 300                                      # bin width; ~3 cm for a 9 m room diagonal
cell = 8 * unit
zc = float(np.median(CA[:, 2]))
nbz = int((rhi[2] - rlo[2]) / unit) + 1
hz = smooth(coverage(A, 2, rlo[2], rlo[2] + nbz * unit, nbz, cell)); zz = rlo[2] + (np.arange(nbz) + 0.5) * unit
low, high = zz < np.percentile(CA[:, 2], 5), zz > np.percentile(CA[:, 2], 95)
fl = np.where(low & (hz >= 0.3 * hz[low].max()))[0][0]                                    # lowest strong layer below the cameras
fl = fl + int(np.argmax(hz[fl:fl + 6]))                                                   # centre of that layer
ceiling_seen = bool(high.any() and hz[high].max() >= 0.1 * hz.max())
if ceiling_seen:
    ce = np.where(high & (hz >= 0.5 * hz[high].max()))[0][-1]                             # highest strong layer above the cameras
    ce = ce - 5 + int(np.argmax(hz[max(ce - 5, 0):ce + 1])) if ce >= 5 else ce
else:
    ce = nbz - 1; print("WARNING: no ceiling layer above the cameras; using the top of the point cloud")
z_floor, z_ceil = float(zz[fl]), float(zz[ce])

# 4) provisional metric scale from the camera height of the walking clips
walk = [g for g in opt.get("scale_groups", "sam_v_151559,ip18_v_0338,sam_v_113519,ip14_v_8771").split(",") if (G == g).any()]
hts = {g: float(np.median(CA[G == g, 2]) - z_floor) for g in walk}
scale = CAM_H / float(np.median(list(hts.values()))) if hts else 1.0
print("floor z %.3f ceiling z %.3f (SfM units) | camera heights %s | provisional scale %.4f m/unit" % (z_floor, z_ceil, {k: round(v, 3) for k, v in hts.items()}, scale))

# 5) walls: outermost strong coverage peak beyond the camera positions, per horizontal axis and side
inroom = (A[:, 2] > z_floor + 0.05 * (z_ceil - z_floor)) & (A[:, 2] < z_ceil - 0.02 * (z_ceil - z_floor))
walls, hists, faces = {}, {}, {}
for axis, nm in ((0, "x"), (1, "y")):
    nb = int((rhi[axis] - rlo[axis]) / unit) + 1
    h = smooth(coverage(A, axis, rlo[axis], rlo[axis] + nb * unit, nb, cell, inroom)); xx = rlo[axis] + (np.arange(nb) + 0.5) * unit
    cmin, cmax = np.percentile(CA[:, axis], 0.5), np.percentile(CA[:, axis], 99.5)
    hists[nm] = (xx, h, cmin, cmax)
    for side, m in (("min", xx < cmin), ("max", xx > cmax)):
        idx = np.where(m & (h >= WALL_FRAC * h[m].max()))[0]
        i = idx[0] if side == "min" else idx[-1]
        j = np.arange(max(i - 4, 0), min(i + 5, nb)); i = j[np.argmax(h[j])]             # snap to the local maximum: the wall face
        step = -1 if side == "min" else 1; k = i; far = i                                # recess zone: wall behind cabinets, niches, door frames
        while 0 <= k + step < nb and abs(xx[k + step] - xx[i]) * scale <= RECESS_M:
            k += step
            if h[k] >= RECESS_FRAC * h[m].max(): far = k
        walls[nm + "_" + side] = float(xx[far]); faces[nm + "_" + side] = float(xx[i])

# 6) similarity transform to the final frame: metres, floor z=0, origin at the room centre
cx, cy = 0.5 * (walls["x_min"] + walls["x_max"]), 0.5 * (walls["y_min"] + walls["y_max"])
t = -scale * np.array([cx, cy, z_floor])
B = dict(x_min=scale * (walls["x_min"] - cx), x_max=scale * (walls["x_max"] - cx), y_min=scale * (walls["y_min"] - cy),
         y_max=scale * (walls["y_max"] - cy), z_min=0.0, z_max=scale * (z_ceil - z_floor))
if "override" in opt: B.update(json.load(open(opt["override"])))
M = scale * A + t; CM = scale * CA + t
rec.transform(pycolmap.Sim3d(scale, pycolmap.Rotation3d(R), t))
rec.write(out + "/sparse")
chk = np.array([im.projection_center() for im in rec.images.values()])
assert np.allclose(chk, CM, atol=1e-6), "transform check failed"

mg = 0.30
inside = np.all((M > [B["x_min"] - mg, B["y_min"] - mg, -mg]) & (M < [B["x_max"] + mg, B["y_max"] + mg, B["z_max"] + mg]), axis=1)
cam_in = np.all((CM > [B["x_min"] - mg, B["y_min"] - mg, -mg]) & (CM < [B["x_max"] + mg, B["y_max"] + mg, B["z_max"] + mg if ceiling_seen else 1e9]), axis=1)
info = dict(units="metres (PROVISIONAL scale: assumes hand-held camera height %.2f m in %s; expect +-10%%)" % (CAM_H, ",".join(walk)),
            bounds=B, size_xyz=[B["x_max"] - B["x_min"], B["y_max"] - B["y_min"], B["z_max"]], recommended_margin=mg,
            points_total=int(len(M)), points_outside_bounds=int((~inside).sum()), frac_outside=float((~inside).mean()),
            cameras_inside=int(cam_in.sum()), cameras_total=int(len(CM)), wall_frac=WALL_FRAC, ceiling_observed=ceiling_seen,
            wall_faces_m={k: scale * (v - (cx if k[0] == "x" else cy)) for k, v in faces.items()}, manual_override="override" in opt)
json.dump(info, open(out + "/room_bounds.json", "w"), indent=1)
json.dump(dict(source_model=os.path.abspath(model), scale=scale, rotation_world_to_aligned=R.tolist(), translation=t.tolist(),
               note="x_aligned = scale * R @ x_sfm + t", camera_heights_sfm_units=hts, assumed_camera_height_m=CAM_H,
               up_refinement_deg=float(tilt), yaw_deg=float(best[1])), open(out + "/alignment.json", "w"), indent=1)
print("room size %.2f x %.2f x %.2f m (provisional) | points outside bounds(+%.2f m): %.1f%% | cameras inside %d/%d" % (
    *info["size_xyz"], mg, 100 * info["frac_outside"], cam_in.sum(), len(CM)))

# 7) plots for visual verification
fig, axs = plt.subplots(2, 3, figsize=(21, 13))
sub = M[rng.choice(len(M), min(len(M), 250000), replace=False)]
for a, (i, j, ttl) in zip(axs[0], ((0, 1, "top view (x, y)"), (0, 2, "side view (x, z)"), (1, 2, "side view (y, z)"))):
    a.scatter(sub[:, i], sub[:, j], s=0.05, c="k", alpha=0.35, rasterized=True)
    a.scatter(CM[:, i], CM[:, j], s=1.5, c="tab:blue", alpha=0.5, rasterized=True, label="cameras")
    k = "xyz"
    a.add_patch(plt.Rectangle((B[k[i] + "_min"], B[k[j] + "_min"]), B[k[i] + "_max"] - B[k[i] + "_min"], B[k[j] + "_max"] - B[k[j] + "_min"], fill=False, ec="r", lw=1.5))
    a.set_aspect("equal"); a.set_title(ttl); a.set_xlabel(k[i] + " [m]"); a.set_ylabel(k[j] + " [m]")
    a.set_xlim(B[k[i] + "_min"] - 3, B[k[i] + "_max"] + 3); a.set_ylim(B[k[j] + "_min"] - (3 if j < 2 else 1.5), B[k[j] + "_max"] + (3 if j < 2 else 1.5))
for a, nm, axis in zip(axs[1], "xyz", range(3)):
    if nm == "z": xx, h, off = zz, hz, z_floor
    else: xx, h, cmin, cmax = hists[nm]; off = cx if nm == "x" else cy
    a.plot(scale * (xx - off), h, "k", lw=0.8)
    for kk in ("_min", "_max"): a.axvline(B[nm + kk], c="r")
    a.axvspan(np.percentile(CM[:, axis], 0.5), np.percentile(CM[:, axis], 99.5), color="tab:blue", alpha=0.12)
    a.set_title("surface coverage along %s (red: bounds, blue: camera range)" % nm); a.set_xlabel(nm + " [m]")
    a.set_xlim(B[nm + "_min"] - 3, B[nm + "_max"] + 3)
fig.tight_layout(); fig.savefig(out + "/room_bounds.png", dpi=110)
print("wrote", out)
