#!/usr/bin/env python
"""[demo-geom] Quick orthographic previews of a coloured point cloud: top view (ceiling cut away) and two side sections.
usage: demo_preview.py <room_pointcloud.ply> <out.png> [title]   (tools env)"""
import sys, numpy as np, open3d as o3d, cv2
pc = o3d.io.read_point_cloud(sys.argv[1]); P = np.asarray(pc.points); C = (np.asarray(pc.colors)[:, ::-1] * 255).astype(np.uint8)
res = 0.01
def ortho(P, C, ax_u, ax_v, ax_d, keep, flip_v=False, top=True):
    P, C = P[keep], C[keep]
    u = ((P[:, ax_u] - P[:, ax_u].min()) / res).astype(int); v = ((P[:, ax_v] - P[:, ax_v].min()) / res).astype(int)
    W, H = u.max() + 1, v.max() + 1
    order = np.argsort(P[:, ax_d] if top else -P[:, ax_d])                       # last written wins = nearest to the viewer
    img = np.full((H, W, 3), 30, np.uint8); img[v[order], u[order]] = C[order]
    img = cv2.dilate(img, np.ones((2, 2), np.uint8))
    return img[::-1] if flip_v else img
z = P[:, 2]; zc = np.percentile(z, 99.5)
top = ortho(P, C, 0, 1, 2, z < min(2.2, 0.75 * zc), flip_v=True)
ym = np.median(P[:, 1]); xm = np.median(P[:, 0])
s1 = ortho(P, C, 0, 2, 1, P[:, 1] > ym, flip_v=True, top=False)                 # looking towards +y from the room centre plane
s2 = ortho(P, C, 1, 2, 0, P[:, 0] > xm, flip_v=True, top=False)                 # looking towards +x
w = max(top.shape[1], s1.shape[1], s2.shape[1])
pad = lambda im: np.pad(im, ((0, 8), (0, w - im.shape[1]), (0, 0)), constant_values=30)
out = np.vstack([pad(top), pad(s1), pad(s2)])
if len(sys.argv) > 3: cv2.putText(out, sys.argv[3], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
cv2.imwrite(sys.argv[2], out); print(out.shape)
