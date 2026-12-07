#!/usr/bin/env python
"""Presentation image of the sparse SfM reconstruction: RGB sparse points + camera frustums, elevated perspective, white
background, no UI. Software renderer (numpy z-ordering + OpenCV lines), no GPU.
usage: render_colmap_png.py <sparse model dir (aligned: z up, floor z = 0)> <room_bounds.json> <out.png>   (tools env)"""
import json, sys, numpy as np, cv2, pycolmap
model, rb, out = sys.argv[1:4]
W, H, SS = 1920, 1080, 2                                  # final size, supersampling
CEIL_CUT, MARGIN, CAM_STEP, FR = 2.30, 0.12, 6, 0.14      # ceiling removed above CEIL_CUT; every CAM_STEP-th camera; frustum depth [model units]
MIN_TRACK, MAX_ERR = 3, 2.0                               # track length [images], reprojection error [px]
rec = pycolmap.Reconstruction(model)
pts = [p for p in rec.points3D.values() if p.track.length() >= MIN_TRACK and p.error <= MAX_ERR]      # well-constrained points only
P = np.array([p.xyz for p in pts]); C = np.array([p.color for p in pts], np.uint8)
B = json.load(open(rb))["bounds"]
k = (P[:, 0] > B["x_min"] - MARGIN) & (P[:, 0] < B["x_max"] + MARGIN) & (P[:, 1] > B["y_min"] - MARGIN) & (P[:, 1] < B["y_max"] + MARGIN) \
    & (P[:, 2] > -0.15) & (P[:, 2] < CEIL_CUT)
P, C = P[k], C[k]
ims = sorted(rec.images.values(), key=lambda im: im.name)
fr = []                                                   # frustum corner sets in world coordinates
for im in ims[::CAM_STEP]:
    cam = rec.cameras[im.camera_id]; T = im.cam_from_world.matrix(); R, t = T[:3, :3], T[:3, 3]; c = -R.T @ t
    f = cam.focal_length_x if hasattr(cam, "focal_length_x") else cam.params[0]
    hw, hh = FR * cam.width / (2 * f), FR * cam.height / (2 * f)
    corners = np.array([[-hw, -hh, FR], [hw, -hh, FR], [hw, hh, FR], [-hw, hh, FR]]) @ R + c      # (R^T x)^T = x^T R
    fr.append(np.vstack([c, corners]))
fr = np.array(fr)
print("points drawn %d of %d | cameras drawn %d of %d" % (len(P), len(rec.points3D), len(fr), len(ims)))

cen = np.array([(B["x_min"] + B["x_max"]) / 2, (B["y_min"] + B["y_max"]) / 2, 0.7])
eye = cen + np.array([7.4, -8.6, 8.4])
z = cen - eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(z, x); Rv = np.stack([x, y, z], 1)
Q = (P - eye) @ Rv; Fq = (fr.reshape(-1, 3) - eye) @ Rv
allq = np.vstack([Q, Fq]); u0, v0 = allq[:, 0] / allq[:, 2], allq[:, 1] / allq[:, 2]
f = 0.94 * min(W / (np.percentile(u0, 99.95) - np.percentile(u0, 0.05)), H / (np.percentile(v0, 99.95) - np.percentile(v0, 0.05))) * SS
cx = W * SS / 2 - f * (np.percentile(u0, 99.95) + np.percentile(u0, 0.05)) / 2; cy = H * SS / 2 - f * (np.percentile(v0, 99.95) + np.percentile(v0, 0.05)) / 2
img = np.full((H * SS, W * SS, 3), 255, np.uint8)
u = (f * Q[:, 0] / Q[:, 2] + cx).astype(int); v = (f * Q[:, 1] / Q[:, 2] + cy).astype(int)
ok = (u >= 1) & (u < W * SS - 2) & (v >= 1) & (v < H * SS - 2); u, v, d = u[ok], v[ok], Q[ok, 2]
col = (C[ok][:, ::-1].astype(np.float32) * 0.82).astype(np.uint8)          # BGR, slightly darkened so that white walls stay visible on white
o = np.argsort(-d); u, v, d, col = u[o], v[o], d[o], col[o]                 # far -> near
Fq = Fq.reshape(-1, 5, 3); fd = Fq[:, 0, 2]; fo = np.argsort(-fd)
RED, lw = (40, 40, 214), 2
pos = 0
def paint(a, b):
    for du in (0, 1, 2):
        for dv in (0, 1, 2): img[v[a:b] + dv - 1, u[a:b] + du - 1] = col[a:b]
for i in fo:                                              # painter's algorithm: points behind a camera first, then its frustum
    nxt = int(np.searchsorted(-d, -fd[i])); paint(pos, nxt); pos = max(pos, nxt)
    q = Fq[i]
    if (q[:, 2] < 0.2).any(): continue
    p2 = np.stack([f * q[:, 0] / q[:, 2] + cx, f * q[:, 1] / q[:, 2] + cy], 1).astype(np.int32)
    cv2.polylines(img, [p2[1:5].reshape(-1, 1, 2)], True, RED, lw, cv2.LINE_AA)
    for j in range(1, 5): cv2.line(img, tuple(p2[0]), tuple(p2[j]), RED, lw, cv2.LINE_AA)
paint(pos, len(u))
img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
cv2.imwrite(out, img); print("wrote", out, img.shape)
