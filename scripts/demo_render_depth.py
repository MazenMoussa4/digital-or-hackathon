#!/usr/bin/env python
"""[demo-geom] Render colour + depth maps of a Gaussian PLY from the registered training cameras (gsplat rasteriser).
Run in the gsplat_mcmc environment on a GPU.
usage: demo_render_depth.py <model.ply> <dataset>/train_2mp <out_dir> [every=5] [scale=0.5]
Writes <out_dir>/color/%05d.jpg, depth/%05d.png (uint16, millimetres of the dataset unit, 0 = invalid) and cameras.json
(per frame: name, width, height, fx, fy, cx, cy, w2c 4x4). Pixels with alpha < 0.85 or on a depth edge are invalid.
Cameras are PINHOLE (undistorted dataset). Depth is the alpha-normalised expected depth."""
import json, os, struct, sys
import numpy as np, torch, cv2
import torch.nn.functional as Fn
from gsplat import rasterization
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plyio import read_ply

ply, F, out = sys.argv[1:4]
every = int(sys.argv[4]) if len(sys.argv) > 4 else 5
scale = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
os.makedirs(out + "/color", exist_ok=True); os.makedirs(out + "/depth", exist_ok=True)


def read_cameras(p):
    cams = {}
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            npar = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8}[model]
            par = struct.unpack("<%dd" % npar, f.read(8 * npar))
            if model == 0: par = (par[0], par[0], par[1], par[2])
            assert model in (0, 1), "dataset must be undistorted (SIMPLE_PINHOLE/PINHOLE), got model %d" % model
            cams[cid] = (w, h) + tuple(par[:4])
    return cams


def read_images(p):
    ims = []
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid = struct.unpack("<i", f.read(4))[0]
            q = np.array(struct.unpack("<4d", f.read(32))); t = np.array(struct.unpack("<3d", f.read(24)))
            cid = struct.unpack("<i", f.read(4))[0]
            name = b""
            while True:
                c = f.read(1)
                if c == b"\0": break
                name += c
            n2 = struct.unpack("<Q", f.read(8))[0]; f.seek(24 * n2, 1)
            w, x, y, z = q
            R = np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                          [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                          [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])
            M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t
            ims.append((name.decode(), cid, M))
    return sorted(ims)


cams = read_cameras(F + "/sparse/0/cameras.bin"); ims = read_images(F + "/sparse/0/images.bin")
sel = ims[::every]
print("cameras: %d registered, %d used (every %d), render scale %.2f" % (len(ims), len(sel), every, scale), flush=True)

dev = "cuda"
v = read_ply(ply); N = len(v)
means = torch.tensor(np.stack([v["x"], v["y"], v["z"]], 1), device=dev)
sn = sorted([k for k in v.dtype.names if k.startswith("scale_")], key=lambda k: int(k.split("_")[1]))
scales = torch.exp(torch.tensor(np.stack([v[k] for k in sn], 1), device=dev))
if scales.shape[1] == 2: scales = torch.cat([scales, torch.full((N, 1), 1e-5, device=dev)], 1)
quats = Fn.normalize(torch.tensor(np.stack([v["rot_%d" % i] for i in range(4)], 1), device=dev), dim=1)
opac = torch.sigmoid(torch.tensor(v["opacity"].copy(), device=dev))
dc = torch.tensor(np.stack([v["f_dc_%d" % i] for i in range(3)], 1), device=dev)[:, None, :]
nr = len([k for k in v.dtype.names if k.startswith("f_rest_")])
if nr:
    rest = torch.tensor(np.stack([v["f_rest_%d" % i] for i in range(nr)], 1), device=dev).reshape(N, 3, nr // 3).transpose(1, 2)
    sh = torch.cat([dc, rest], 1)
else: sh = dc
deg = int(round(np.sqrt(sh.shape[1]))) - 1
print("model: %d Gaussians, SH degree %d, %s" % (N, deg, torch.cuda.get_device_name(0)), flush=True)

meta = []
with torch.no_grad():
    for i, (name, cid, M) in enumerate(sel):
        w, h, fx, fy, cx, cy = cams[cid]
        W, H = int(round(w * scale)), int(round(h * scale)); sx, sy = W / w, H / h
        K = torch.tensor([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
        vm = torch.tensor(M, dtype=torch.float32, device=dev)[None]
        img, alpha, _ = rasterization(means, quats, scales, opac, sh, vm, K, W, H, sh_degree=deg, render_mode="RGB+ED", packed=True)
        rgb = img[0, ..., :3].clamp(0, 1); d = img[0, ..., 3]; a = alpha[0, ..., 0]
        # depth edges: relative jump to any 4-neighbour above 4 % -> invalid (expected depth blends foreground and background there)
        dp = Fn.pad(d[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        jump = torch.stack([(dp[1:-1, 2:] - d).abs(), (dp[1:-1, :-2] - d).abs(), (dp[2:, 1:-1] - d).abs(), (dp[:-2, 1:-1] - d).abs()]).max(0).values
        ok = (a > 0.85) & (jump < 0.04 * d) & (d > 0.15) & (d < 60)
        ok = ~(Fn.max_pool2d((~ok)[None, None].float(), 3, 1, 1)[0, 0] > 0)                 # erode by one pixel
        dmm = torch.where(ok, d * 1000.0, torch.zeros_like(d)).clamp(0, 65535).cpu().numpy().astype(np.uint16)
        cv2.imwrite(out + "/depth/%05d.png" % i, dmm)
        cv2.imwrite(out + "/color/%05d.jpg" % i, (rgb.cpu().numpy()[:, :, ::-1] * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        meta.append(dict(name=name, w=W, h=H, fx=fx * sx, fy=fy * sy, cx=cx * sx, cy=cy * sy, w2c=M.tolist(), valid=float(ok.float().mean().item())))
        if i % 50 == 0: print("  %d / %d  %s valid %.2f" % (i, len(sel), name, meta[-1]["valid"]), flush=True)
json.dump(dict(ply=ply, frames=meta), open(out + "/cameras.json", "w"))
print("rendered %d views to %s (mean valid fraction %.2f)" % (len(meta), out, np.mean([m["valid"] for m in meta])))
