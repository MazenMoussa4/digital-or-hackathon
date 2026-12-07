#!/usr/bin/env python
"""[demo-geom] Screenshots of the fused RGB point cloud (software z-buffer, no GPU / display needed).
usage: demo_screens.py <room_pointcloud.ply (metric)> <out_dir> [title]     (tools env)
Writes geometry_top.png (orthographic, ceiling removed, 1 m grid ticks + scale bar), geometry_oblique_{a,b}.png (perspective
from two upper corners, ceiling removed) and geometry_section_{x,y}.png (room cut in half, looking at the far wall)."""
import os, sys, numpy as np, open3d as o3d, cv2
src, out = sys.argv[1:3]; title = sys.argv[3] if len(sys.argv) > 3 else ""
os.makedirs(out, exist_ok=True)
pc = o3d.io.read_point_cloud(src); P = np.asarray(pc.points); C = (np.asarray(pc.colors)[:, ::-1] * 255).astype(np.uint8)
BG = 24; lo, hi = P.min(0), P.max(0); cen = (lo + hi) / 2; cut = P[:, 2] < 2.15


def ortho(P, C, au, av, ad, near_is_high, res=0.008):
    u = ((P[:, au] - lo[au]) / res).astype(int); v = ((hi[av] - P[:, av]) / res).astype(int)
    W, H = int((hi[au] - lo[au]) / res) + 1, int((hi[av] - lo[av]) / res) + 1
    o = np.argsort(P[:, ad] if near_is_high else -P[:, ad]); img = np.full((H, W, 3), BG, np.uint8); msk = np.zeros((H, W), np.uint8)
    img[v[o], u[o]] = C[o]; msk[v[o], u[o]] = 255
    k = np.ones((4, 4), np.uint8); d = cv2.dilate(img, k); m2 = cv2.dilate(msk, k); img = np.where(m2[..., None] > 0, d, img)
    return img, res


def annotate(img, res, text):
    H, W = img.shape[:2]; pad = 60; can = np.full((H + 2 * pad, W + 2 * pad, 3), BG, np.uint8); can[pad:pad + H, pad:pad + W] = img
    n = int(1.0 / res); cv2.rectangle(can, (pad, H + pad + 22), (pad + n, H + pad + 30), (255, 255, 255), -1)
    cv2.putText(can, "1 m", (pad + n + 8, H + pad + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(can, text, (pad, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA); return can


def persp(P, C, eye, target, W=1600, H=1100, f=1150):
    z = target - eye; z /= np.linalg.norm(z); x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    Q = (P - eye) @ np.stack([x, y, z], 1); k = Q[:, 2] > 0.3; Q, Cc = Q[k], C[k]
    u = (f * Q[:, 0] / Q[:, 2] + W / 2).astype(int); v = (f * Q[:, 1] / Q[:, 2] + H / 2).astype(int)
    k = (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1); u, v, d, Cc = u[k], v[k], Q[k, 2], Cc[k]
    o = np.argsort(-d); img = np.full((H, W, 3), BG, np.uint8); zb = np.full((H, W), np.inf, np.float32)
    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):                               # 3x3 splat, far to near
            img[v[o] + dv, u[o] + du] = Cc[o]; zb[v[o] + dv, u[o] + du] = d[o]
    return img


top, r = ortho(P[cut], C[cut], 0, 1, 2, True)
cv2.imwrite(out + "/geometry_top.png", annotate(top, r, (title + " | " if title else "") + "top view, ceiling removed (above 2.15 m)"))
for tag, a, keep, far in (("x", 1, P[:, 0] > cen[0], 0), ("y", 0, P[:, 1] > cen[1], 1)):
    img, r = ortho(P[keep], C[keep], a, 2, far, False)
    cv2.imwrite(out + "/geometry_section_%s.png" % tag, annotate(img, r, "section: half of the room, looking towards +%s" % tag))
for tag, sx, sy in (("a", 1, -1), ("b", -1, 1)):
    eye = np.array([cen[0] + sx * 6.0, cen[1] + sy * 7.0, 7.5]); img = persp(P[cut], C[cut], eye, np.array([cen[0], cen[1], 0.6]))
    cv2.putText(img, (title + " | " if title else "") + "oblique view %s, ceiling removed" % tag, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(out + "/geometry_oblique_%s.png" % tag, img)
print("screenshots written to", out)
