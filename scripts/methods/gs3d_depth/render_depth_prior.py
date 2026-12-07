#!/usr/bin/env python
"""[gs3d_depth] Depth prior for 3DGS depth regularisation, rendered from the trained 2DGS model of the same scene.

Run in the gsplat_mcmc env on a GPU:
    render_depth_prior.py <model.ply (2DGS converted to 3DGS layout)> <DS> <data_dir> [--alpha 0.95] [--edge 0.04] [--store 8]

For every registered image of <DS>/sparse/0 (all of them, full resolution of the camera) the PLY is rendered with gsplat
(alpha-normalised expected depth, "RGB+ED"). A pixel gets a prior only where the render is confident: alpha > --alpha, no depth
edge (relative jump to a 4-neighbour < --edge), 0.13 m < depth < 50 m, then eroded by one pixel; every other pixel is 0.

Output (graphdeco 3DGS format, read with -d depths):
  <data_dir>/depths/<group>/<name>.png   uint16 PNG, value = (1/depth) / store * 65536, 0 = no prior
  <data_dir>/sparse/0/depth_params.json  {"<group>/<name>": {"scale": store, "offset": 0}}; 3DGS computes
                                          invdepth = png / 65536 * scale + offset = 1/depth in dataset units (same frame, so no
                                          per-image fit is needed). store > 1 keeps depths below 1 m representable.
                                          scale = 0 disables the prior of an image (coverage < 5 % or failed sanity check).
  <data_dir>/depth_stats.json            per image: coverage, check against the SfM points it observes (median of
                                          z_sfm / z_prior, fraction within 5 %), summary
  <data_dir>/depth_preview/*.jpg         image | prior inverse depth for a few views
"""
import argparse, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, cv2
import torch.nn.functional as Fn
from gsplat import rasterization

sys.path.insert(0, "/scratch/htc/skhawari/medtech_or/scripts")
from plyio import read_ply  # noqa: E402  (shared reader, used read-only)

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("ds"); ap.add_argument("out")
ap.add_argument("--alpha", type=float, default=0.95)
ap.add_argument("--edge", type=float, default=0.04)
ap.add_argument("--store", type=float, default=8.0)
ap.add_argument("--min_cov", type=float, default=0.05)
ap.add_argument("--max_ratio_dev", type=float, default=0.05)
a = ap.parse_args()
t0 = time.time()
sp = os.path.join(a.ds, "sparse/0")
NUM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


cams = {}
with open(sp + "/cameras.bin", "rb") as f:
    for _ in range(rd(f, "Q")[0]):
        cid, model, w, h = rd(f, "iiQQ"); p = rd(f, "d" * NUM_PARAMS[model])
        assert model in (0, 1), "camera %d is not PINHOLE/SIMPLE_PINHOLE" % cid
        cams[cid] = (w, h) + ((p[0], p[0], p[1], p[2]) if model == 0 else tuple(p[:4]))
ims = []
with open(sp + "/images.bin", "rb") as f:
    for _ in range(rd(f, "Q")[0]):
        iid = rd(f, "i")[0]; q = np.array(rd(f, "4d")); t = np.array(rd(f, "3d")); cid = rd(f, "i")[0]
        name = b""
        while True:
            c = f.read(1)
            if c == b"\0": break
            name += c
        n2 = rd(f, "Q")[0]
        p2 = np.frombuffer(f.read(24 * n2), dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")]))
        w_, x, y, z = q / np.linalg.norm(q)
        R = np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w_ * z, 2 * x * z + 2 * w_ * y],
                      [2 * x * y + 2 * w_ * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w_ * x],
                      [2 * x * z - 2 * w_ * y, 2 * y * z + 2 * w_ * x, 1 - 2 * x * x - 2 * y * y]])
        M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t
        ims.append((name.decode(), cid, M, p2[p2["id"] >= 0].copy()))
ims.sort(key=lambda r: r[0])

# SfM points (for the sanity check only)
with open(sp + "/points3D.bin", "rb") as f:
    data = f.read()
n_pts = struct.unpack_from("<Q", data, 0)[0]; off = 8
ids = np.empty(n_pts, np.int64); xyz = np.empty((n_pts, 3), np.float64)
for k in range(n_pts):
    pid, X, Y, Z = struct.unpack_from("<Q3d", data, off); off += 8 + 24 + 3 + 8
    tl = struct.unpack_from("<Q", data, off)[0]; off += 8 + 8 * tl
    ids[k] = pid; xyz[k] = (X, Y, Z)
lut = np.full(ids.max() + 1, -1, np.int64); lut[ids] = np.arange(n_pts)
print("[depth-prior] %d images, %d cameras, %d SfM points (parsed in %.0f s)" % (len(ims), len(cams), n_pts, time.time() - t0), flush=True)

dev = "cuda"
v = read_ply(a.ply); N = len(v)
means = torch.tensor(np.stack([v["x"], v["y"], v["z"]], 1), device=dev)
sn = sorted([k for k in v.dtype.names if k.startswith("scale_")], key=lambda k: int(k.split("_")[1]))
scales = torch.exp(torch.tensor(np.stack([v[k] for k in sn], 1), device=dev))
if scales.shape[1] == 2: scales = torch.cat([scales, torch.full((N, 1), 1e-5, device=dev)], 1)
quats = Fn.normalize(torch.tensor(np.stack([v["rot_%d" % i] for i in range(4)], 1), device=dev), dim=1)
opac = torch.sigmoid(torch.tensor(v["opacity"].copy(), device=dev))
dc = torch.tensor(np.stack([v["f_dc_%d" % i] for i in range(3)], 1), device=dev)[:, None, :]
nr = len([k for k in v.dtype.names if k.startswith("f_rest_")])
sh = torch.cat([dc, torch.tensor(np.stack([v["f_rest_%d" % i] for i in range(nr)], 1), device=dev).reshape(N, 3, nr // 3).transpose(1, 2)], 1) if nr else dc
deg = int(round(np.sqrt(sh.shape[1]))) - 1
print("[depth-prior] model %s: %d Gaussians, SH %d, scales %d; GPU %s" % (a.ply, N, deg, len(sn), torch.cuda.get_device_name(0)), flush=True)

dmin = 1.0 / (a.store * 65535 / 65536)          # smallest depth the uint16 encoding can hold
os.makedirs(os.path.join(a.out, "depths"), exist_ok=True); os.makedirs(os.path.join(a.out, "depth_preview"), exist_ok=True)
pool = ThreadPoolExecutor(8); futs = []
stats, params = {}, {}
preview_idx = set(np.linspace(0, len(ims) - 1, 6).astype(int).tolist())
with torch.no_grad():
    for i, (name, cid, M, p2) in enumerate(ims):
        W, H, fx, fy, cx, cy = cams[cid]
        K = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
        vm = torch.tensor(M, dtype=torch.float32, device=dev)[None]
        img, alpha, _ = rasterization(means, quats, scales, opac, sh, vm, K, W, H, sh_degree=deg, render_mode="RGB+ED", packed=True)
        d = img[0, ..., 3]; al = alpha[0, ..., 0]
        dp = Fn.pad(d[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        jump = torch.stack([(dp[1:-1, 2:] - d).abs(), (dp[1:-1, :-2] - d).abs(), (dp[2:, 1:-1] - d).abs(), (dp[:-2, 1:-1] - d).abs()]).max(0).values
        ok = (al > a.alpha) & (jump < a.edge * d) & (d > max(dmin, 0.13)) & (d < 50.0)
        ok = ~(Fn.max_pool2d((~ok)[None, None].float(), 3, 1, 1)[0, 0] > 0)
        q = torch.where(ok, (1.0 / d.clamp_min(1e-6)) / a.store * 65536.0, torch.zeros_like(d)).round().clamp(0, 65535)
        q = torch.where(ok, q.clamp_min(1), q)
        q16 = q.to(torch.int32).cpu().numpy().astype(np.uint16)
        cov = float(ok.float().mean().item())
        # sanity check against the SfM points this image observes
        okn = ok.cpu().numpy(); dn = d.cpu().numpy()
        rr = np.array([])
        if len(p2):
            j = lut[np.clip(p2["id"], 0, len(lut) - 1)]; good = (p2["id"] < len(lut)) & (j >= 0)
            X = xyz[j[good]]; u = np.floor(p2["x"][good]).astype(int); vv = np.floor(p2["y"][good]).astype(int)
            zc = (X @ M[:3, :3].T + M[:3, 3])[:, 2]
            inb = (u >= 0) & (u < W) & (vv >= 0) & (vv < H) & (zc > 0)
            u, vv, zc = u[inb], vv[inb], zc[inb]
            sel = okn[vv, u]
            rr = zc[sel] / dn[vv[sel], u[sel]]
        med = float(np.median(rr)) if len(rr) else float("nan")
        w5 = float((np.abs(rr - 1) < 0.05).mean()) if len(rr) else float("nan")
        stem = os.path.splitext(name)[0]
        bad = cov < a.min_cov or (len(rr) >= 20 and abs(med - 1) > a.max_ratio_dev)
        params[stem] = {"scale": 0.0 if bad else float(a.store), "offset": 0.0}
        stats[stem] = {"coverage": round(cov, 4), "sfm_checked": int(len(rr)), "sfm_ratio_median": round(med, 4), "sfm_within_5pct": round(w5, 4),
                       "disabled": bool(bad)}
        dst = os.path.join(a.out, "depths", stem + ".png"); os.makedirs(os.path.dirname(dst), exist_ok=True)
        futs.append(pool.submit(cv2.imwrite, dst, q16))
        if i in preview_idx:
            rgb = cv2.imread(os.path.join(a.ds, "images", name))
            inv = np.where(okn, 1.0 / np.maximum(dn, 1e-6), 0); vis = np.clip(inv / max(np.percentile(inv[okn], 98) if okn.any() else 1, 1e-6), 0, 1)
            col = cv2.applyColorMap((vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO); col[~okn] = 0
            pv = np.concatenate([rgb, col], 1); s = 900.0 / pv.shape[0]
            cv2.imwrite(os.path.join(a.out, "depth_preview", "%04d_%s.jpg" % (i, stem.replace("/", "__"))), cv2.resize(pv, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if i % 200 == 0:
            print("[depth-prior] %4d/%d %s coverage %.2f, SfM check n=%d median z_sfm/z_prior %.3f within5%% %.2f%s" % (
                i, len(ims), name, cov, len(rr), med, w5, "  DISABLED" if bad else ""), flush=True)
for fu in futs:
    if not fu.result():
        sys.exit("[depth-prior] FAILED to write a depth PNG")
pool.shutdown()

os.makedirs(os.path.join(a.out, "sparse/0"), exist_ok=True)
json.dump(params, open(os.path.join(a.out, "sparse/0/depth_params.json"), "w"), indent=0)
covs = np.array([s["coverage"] for s in stats.values()])
meds = np.array([s["sfm_ratio_median"] for s in stats.values() if s["sfm_checked"] >= 20])
w5s = np.array([s["sfm_within_5pct"] for s in stats.values() if s["sfm_checked"] >= 20])
summary = {"model": a.ply, "images": len(stats), "alpha_threshold": a.alpha, "edge_threshold": a.edge, "store_factor": a.store,
           "coverage_mean": float(covs.mean()), "coverage_median": float(np.median(covs)), "coverage_p10": float(np.percentile(covs, 10)),
           "disabled_images": int(sum(s["disabled"] for s in stats.values())),
           "sfm_ratio_median_of_images": float(np.median(meds)) if len(meds) else None,
           "sfm_ratio_p5_p95": [float(np.percentile(meds, 5)), float(np.percentile(meds, 95))] if len(meds) else None,
           "sfm_within_5pct_mean": float(w5s.mean()) if len(w5s) else None, "seconds": round(time.time() - t0, 1)}
json.dump({"summary": summary, "per_image": stats}, open(os.path.join(a.out, "depth_stats.json"), "w"), indent=1)
print("[depth-prior] SUMMARY " + json.dumps(summary), flush=True)
