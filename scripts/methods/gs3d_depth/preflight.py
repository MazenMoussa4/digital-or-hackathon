#!/usr/bin/env python
"""[gs3d_depth] GPU preflight for the graphdeco 3DGS stack (run with CUDA_LAUNCH_BLOCKING=1 in the gs3d env):
diff-gaussian-rasterization forward + backward (colour AND inverse-depth output), fused-ssim forward + backward against a
PyTorch reference, simple-knn distCUDA2. Prints PREFLIGHT OK / PREFLIGHT FAILED and exits 1 on any failure."""
import math, sys, torch, torch.nn.functional as F

dev = torch.device("cuda")
name = torch.cuda.get_device_name(); cc = torch.cuda.get_device_capability()
print("GPU %s, compute capability %d.%d, torch %s (CUDA %s), arch list %s" % (name, cc[0], cc[1], torch.__version__, torch.version.cuda,
      " ".join(torch.cuda.get_arch_list())), flush=True)
ok = True


def ssim_torch(a, b):
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(a.shape[1], 1, 11, 11).contiguous()
    f = lambda x: F.conv2d(x, w, padding=5, groups=a.shape[1])
    mu1, mu2 = f(a), f(b); s11, s22, s12 = f(a * a) - mu1 ** 2, f(b * b) - mu2 ** 2, f(a * b) - mu1 * mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2))).mean()


try:
    from fused_ssim import fused_ssim
    torch.manual_seed(0)
    a = torch.rand(1, 3, 256, 256, device=dev, requires_grad=True); b = (a.detach() * 0.8 + 0.1 * torch.rand_like(a)).clamp(0, 1)
    s = fused_ssim(a, b, padding="same"); s.backward(); torch.cuda.synchronize()
    r = ssim_torch(a.detach(), b).item(); g = a.grad.abs().sum().item()
    print("fused_ssim forward %.5f (PyTorch reference %.5f), backward grad sum %.4g" % (s.item(), r, g), flush=True)
    if not (abs(s.item() - r) < 2e-3 and g > 0 and math.isfinite(g)):
        print("FAIL: fused_ssim disagrees with the reference or has no gradient"); ok = False
except Exception as e:
    print("FAIL fused_ssim:", repr(e)); ok = False

try:
    from simple_knn._C import distCUDA2
    pts = torch.rand(5000, 3, device=dev)
    d = distCUDA2(pts); torch.cuda.synchronize()
    print("simple_knn distCUDA2: mean squared NN distance %.3g" % d.mean().item(), flush=True)
    if not (torch.isfinite(d).all() and d.mean().item() > 0):
        print("FAIL: simple_knn returned invalid distances"); ok = False
except Exception as e:
    print("FAIL simple_knn:", repr(e)); ok = False

try:
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    torch.manual_seed(0)
    N, W, H = 3000, 320, 240
    fx = fy = 300.0
    tanx, tany = W / (2 * fx), H / (2 * fy)
    znear, zfar = 0.01, 100.0
    view = torch.eye(4, device=dev)                                     # world = camera, transposed (glm) convention
    P = torch.zeros(4, 4, device=dev)
    P[0, 0] = 1 / tanx; P[1, 1] = 1 / tany; P[3, 2] = 1.0; P[2, 2] = zfar / (zfar - znear); P[2, 3] = -(zfar * znear) / (zfar - znear)
    proj = P.T
    full = view @ proj
    settings = GaussianRasterizationSettings(image_height=H, image_width=W, tanfovx=tanx, tanfovy=tany,
                                             bg=torch.zeros(3, device=dev), scale_modifier=1.0, viewmatrix=view, projmatrix=full,
                                             sh_degree=0, campos=torch.zeros(3, device=dev), prefiltered=False, debug=False,
                                             antialiasing=False)
    rast = GaussianRasterizer(raster_settings=settings)
    means3D = (torch.randn(N, 3, device=dev) * 0.5 + torch.tensor([0, 0, 3.0], device=dev)).requires_grad_()
    means2D = torch.zeros_like(means3D, requires_grad=True)
    opac = torch.full((N, 1), 0.8, device=dev, requires_grad=True)
    scales = torch.full((N, 3), 0.03, device=dev, requires_grad=True)
    rots = torch.tensor([1.0, 0, 0, 0], device=dev).repeat(N, 1).requires_grad_()
    cols = torch.rand(N, 3, device=dev, requires_grad=True)
    img, radii, invd = rast(means3D=means3D, means2D=means2D, shs=None, colors_precomp=cols, opacities=opac,
                            scales=scales, rotations=rots, cov3D_precomp=None)
    from fused_ssim import fused_ssim as fs
    tgt = torch.rand_like(img)
    loss = (img - tgt).abs().mean() + (1 - fs(img[None], tgt[None])) + invd.mean()
    loss.backward(); torch.cuda.synchronize()
    g = means3D.grad.abs().sum().item(); g2 = means2D.grad.abs().sum().item()
    print("diff-gaussian-rasterization: image mean %.4f, inverse depth max %.3f (expect ~1/3 m^-1 at alpha 1), visible %d / %d, "
          "grad |d mean3D| %.4g, |d mean2D| %.4g" % (img.mean().item(), invd.max().item(), int((radii > 0).sum()), N, g, g2), flush=True)
    if not ((radii > 0).sum() > 0 and g > 0 and math.isfinite(g) and math.isfinite(g2) and invd.max().item() > 0):
        print("FAIL: rasteriser produced no visible Gaussians, no inverse depth or no gradient"); ok = False
except Exception as e:
    print("FAIL diff-gaussian-rasterization:", repr(e)); ok = False

print("PREFLIGHT", "OK" if ok else "FAILED", flush=True)
sys.exit(0 if ok else 1)
