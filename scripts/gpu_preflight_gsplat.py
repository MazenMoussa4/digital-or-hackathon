#!/usr/bin/env python
"""Preflight on the allocated GPU (run with CUDA_LAUNCH_BLOCKING=1): fused_ssim and gsplat rasterisation, forward and backward.
fused_ssim is compared with a plain PyTorch SSIM (11x11 Gaussian window, same constants). Exit 1 on any failure."""
import sys, time, torch, torch.nn.functional as F
dev = torch.device("cuda"); name = torch.cuda.get_device_name(); cc = torch.cuda.get_device_capability()
print("GPU %s, compute capability %d.%d, torch %s" % (name, cc[0], cc[1], torch.__version__))
def ssim_torch(a, b):
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = (g / g.sum()); w = (g[:, None] * g[None, :]).expand(a.shape[1], 1, 11, 11).contiguous()
    f = lambda x: F.conv2d(x, w, padding=5, groups=a.shape[1])
    mu1, mu2 = f(a), f(b); s11, s22, s12 = f(a * a) - mu1 ** 2, f(b * b) - mu2 ** 2, f(a * b) - mu1 * mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2))).mean()
ok = True
try:
    from fused_ssim import fused_ssim
    torch.manual_seed(0); a = torch.rand(1, 3, 256, 256, device=dev, requires_grad=True); b = (a.detach() * 0.8 + 0.1 * torch.rand_like(a)).clamp(0, 1)
    s = fused_ssim(a, b, padding="same"); s.backward(); torch.cuda.synchronize()
    r = ssim_torch(a.detach(), b).item(); g = a.grad.abs().sum().item()
    print("fused_ssim forward %.5f (PyTorch reference %.5f), backward grad sum %.4g" % (s.item(), r, g))
    if not (abs(s.item() - r) < 2e-3 and g > 0 and g == g): print("FAIL: fused_ssim disagrees with the reference"); ok = False
except Exception as e:
    print("FAIL fused_ssim:", repr(e)); ok = False
try:
    from gsplat import rasterization
    N = 2000; means = (torch.randn(N, 3, device=dev) * 0.5 + torch.tensor([0, 0, 3.0], device=dev)).requires_grad_()
    quats = torch.randn(N, 4, device=dev); scales = torch.full((N, 3), -3.0, device=dev).exp(); op = torch.full((N,), 0.8, device=dev); col = torch.rand(N, 3, device=dev)
    K = torch.tensor([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]], device=dev)[None]; V = torch.eye(4, device=dev)[None]
    img, alpha, _ = rasterization(means, quats, scales, op, col, V, K, 320, 240); img.mean().backward(); torch.cuda.synchronize()
    print("gsplat rasterization forward mean %.4f, backward grad sum %.4g" % (img.mean().item(), means.grad.abs().sum().item()))
    if not means.grad.abs().sum().item() > 0: print("FAIL: no gradient from gsplat"); ok = False
except Exception as e:
    print("FAIL gsplat:", repr(e)); ok = False
print("PREFLIGHT", "OK" if ok else "FAILED"); sys.exit(0 if ok else 1)
