#!/usr/bin/env python
"""Uniform evaluation of a Gaussian PLY (standard 3DGS layout) with the gsplat rasteriser: the same code, cameras and
images for every method. Run in the gsplat_mcmc environment on a GPU.
usage: render_eval.py <ply> <dataset_root>/train_2mp <out_dir> [label]
Outputs <out_dir>/metrics.json (PSNR, SSIM, LPIPS on the validation images with masks applied, depth agreement with the
sparse SfM points, rendering speed, model size) and the fixed comparison views as PNG."""
import json, os, sys, time
import numpy as np, torch, cv2
import torch.nn.functional as Fn
from gsplat import rasterization
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plyio import read_ply

ply, F, out = sys.argv[1:4]; label = sys.argv[4] if len(sys.argv) > 4 else os.path.basename(ply)
os.makedirs(out + "/views", exist_ok=True)
dev = "cuda"
v = read_ply(ply); N = len(v)
means = torch.tensor(np.stack([v["x"], v["y"], v["z"]], 1), device=dev)
sn = sorted([k for k in v.dtype.names if k.startswith("scale_")], key=lambda k: int(k.split("_")[1]))
scales = torch.exp(torch.tensor(np.stack([v[k] for k in sn], 1), device=dev))
if scales.shape[1] == 2: scales = torch.cat([scales, torch.full((N, 1), 1e-5, device=dev)], 1)       # surfels
quats = Fn.normalize(torch.tensor(np.stack([v["rot_%d" % i] for i in range(4)], 1), device=dev), dim=1)
opac = torch.sigmoid(torch.tensor(v["opacity"].copy(), device=dev))
dc = torch.tensor(np.stack([v["f_dc_%d" % i] for i in range(3)], 1), device=dev)[:, None, :]
nr = len([k for k in v.dtype.names if k.startswith("f_rest_")])
if nr:
    rest = torch.tensor(np.stack([v["f_rest_%d" % i] for i in range(nr)], 1), device=dev).reshape(N, 3, nr // 3).transpose(1, 2)
    sh = torch.cat([dc, rest], 1)
else: sh = dc
deg = int(round(np.sqrt(sh.shape[1]))) - 1
E = np.load(F + "/eval_pack.npz")
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
lp = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(dev)


def ssim(a, b):
    g = torch.tensor(cv2.getGaussianKernel(11, 1.5), dtype=torch.float32, device=dev); w = (g @ g.T)[None, None].repeat(3, 1, 1, 1)
    mu1, mu2 = Fn.conv2d(a, w, groups=3), Fn.conv2d(b, w, groups=3)
    s1, s2, s12 = Fn.conv2d(a * a, w, groups=3) - mu1 ** 2, Fn.conv2d(b * b, w, groups=3) - mu2 ** 2, Fn.conv2d(a * b, w, groups=3) - mu1 * mu2
    return (((2 * mu1 * mu2 + 1e-4) * (2 * s12 + 9e-4)) / ((mu1 ** 2 + mu2 ** 2 + 1e-4) * (s1 + s2 + 9e-4))).mean().item()


rows, dre, times = [], [], []
with torch.no_grad():
    for i, n in enumerate(E["names"]):
        n = str(n); W, H = int(E["wh"][i][0]), int(E["wh"][i][1]); fx, fy, cx, cy = E["K"][i]
        Km = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
        vm = torch.tensor(E["w2c"][i], dtype=torch.float32, device=dev)[None]
        torch.cuda.synchronize(); t0 = time.time()
        img, alpha, _ = rasterization(means, quats, scales, opac, sh, vm, Km, W, H, sh_degree=deg, render_mode="RGB+ED", packed=True)
        torch.cuda.synchronize(); times.append(time.time() - t0)
        rgb = img[0, ..., :3].clamp(0, 1); depth = img[0, ..., 3]
        gt = torch.tensor(cv2.imread(F + "/images/" + n)[:, :, ::-1].copy(), device=dev).float() / 255.0
        mp = F + "/masks/" + os.path.splitext(n)[0] + ".png"
        m = torch.tensor(cv2.imread(mp, 0), device=dev).float()[..., None] / 255.0 if os.path.exists(mp) else torch.ones(H, W, 1, device=dev)
        a, b = (rgb * m).permute(2, 0, 1)[None], (gt * m).permute(2, 0, 1)[None]
        mse = (((a - b) ** 2).sum() / (m.sum() * 3)).item()
        rows.append(dict(image=n, psnr=float(-10 * np.log10(max(mse, 1e-10))), ssim=ssim(a, b), lpips=lp(a, b).item(), alpha=float(alpha.mean().item())))
        uvd = E["uvd"][E["ptr"][i]:E["ptr"][i + 1]]
        if len(uvd):
            d = depth[torch.tensor(uvd[:, 1].astype(int).clip(0, H - 1), device=dev), torch.tensor(uvd[:, 0].astype(int).clip(0, W - 1), device=dev)].cpu().numpy()
            dre.append(np.abs(d - uvd[:, 2]) / uvd[:, 2])
        if i in set(E["views"].tolist()):
            tag = "%02d_%s" % (list(E["views"]).index(i), n.replace("/", "__")[:-4])
            cv2.imwrite(out + "/views/" + tag + ".png", (rgb.cpu().numpy()[:, :, ::-1] * 255 + 0.5).astype(np.uint8))
            dn = depth.cpu().numpy(); dn = np.clip(dn / max(np.percentile(dn, 98), 1e-6), 0, 1)
            cv2.imwrite(out + "/views/" + tag + "_depth.png", cv2.applyColorMap((255 - dn * 255).astype(np.uint8), cv2.COLORMAP_TURBO))
dre = np.concatenate(dre) if dre else np.zeros(1)
res = dict(label=label, ply=ply, gaussians=int(N), size_mb=round(os.path.getsize(ply) / 2 ** 20, 1), sh_degree=deg, images=len(rows),
           psnr=float(np.mean([r["psnr"] for r in rows])), ssim=float(np.mean([r["ssim"] for r in rows])), lpips=float(np.mean([r["lpips"] for r in rows])),
           depth_rel_err_median=float(np.median(dre)), depth_within_2pct=float((dre < 0.02).mean()), depth_within_5pct=float((dre < 0.05).mean()),
           fps=float(1.0 / np.median(times[3:] or times)), gpu=torch.cuda.get_device_name(0), per_image=rows)
by = {}
for r in rows: by.setdefault(r["image"].split("/")[0], []).append(r["psnr"])
res["psnr_by_group"] = {g: float(np.mean(x)) for g, x in sorted(by.items())}
json.dump(res, open(out + "/metrics.json", "w"), indent=1)
print("%s: %d Gaussians | PSNR %.2f SSIM %.4f LPIPS %.4f | depth median rel. err %.2f%%, within 2%%: %.1f%% | %.0f fps" % (
    label, N, res["psnr"], res["ssim"], res["lpips"], 100 * res["depth_rel_err_median"], 100 * res["depth_within_2pct"], res["fps"]))
