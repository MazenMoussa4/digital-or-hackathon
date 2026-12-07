#!/usr/bin/env python
"""GPU preflight for nerfstudio splatfacto (gsplat 1.4.0 CUDA kernels) - run with CUDA_LAUNCH_BLOCKING=1.

Forward + backward of gsplat.rasterization with exactly the arguments splatfacto uses (SH degree 3, absgrad, classic,
packed=False, RGB and RGB+ED), one DefaultStrategy refinement step (duplicate/split/prune), SSIM (pytorch_msssim) and
LPIPS (torchmetrics, AlexNet) on the GPU. Prints PASS/FAIL lines; exit code 0 only if everything passed.
"""
import sys, time, traceback


def main():
    import torch
    print("torch %s (CUDA %s), arch list %s" % (torch.__version__, torch.version.cuda, torch.cuda.get_arch_list()))
    assert torch.cuda.is_available(), "no CUDA device visible"
    dev = torch.device("cuda")
    cap = torch.cuda.get_device_capability()
    print("device %s, capability sm_%d%d" % (torch.cuda.get_device_name(), cap[0], cap[1]))
    import gsplat
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    print("gsplat %s from %s" % (gsplat.__version__, gsplat.__file__))
    torch.manual_seed(0)
    N, H, W = 20000, 360, 480
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.randn(N, 3, device=dev) * 0.5 + torch.tensor([0, 0, 3.0], device=dev)),
        "scales": torch.nn.Parameter(torch.log(torch.rand(N, 3, device=dev) * 0.03 + 0.005)),
        "quats": torch.nn.Parameter(torch.randn(N, 4, device=dev)),
        "features_dc": torch.nn.Parameter(torch.rand(N, 3, device=dev)),
        "features_rest": torch.nn.Parameter(torch.zeros(N, 15, 3, device=dev)),
        "opacities": torch.nn.Parameter(torch.logit(0.3 * torch.ones(N, 1, device=dev))),
    })
    opt = {k: torch.optim.Adam([v], lr=1e-3) for k, v in params.items()}
    strat = DefaultStrategy(prune_opa=0.05, grow_grad2d=1e-9, grow_scale3d=0.01, prune_scale3d=0.3, refine_start_iter=0,
                            refine_every=1, reset_every=1000, pause_refine_after_reset=0, absgrad=True, verbose=True)
    state = strat.initialize_state(scene_scale=1.0)
    viewmat = torch.eye(4, device=dev)[None]
    K = torch.tensor([[400.0, 0, W / 2], [0, 400.0, H / 2], [0, 0, 1]], device=dev)[None]
    t0 = time.time()
    for mode in ("RGB", "RGB+ED"):
        colors = torch.cat([params["features_dc"][:, None, :], params["features_rest"]], 1)
        render, alpha, info = rasterization(means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
                                            opacities=torch.sigmoid(params["opacities"]).squeeze(-1), colors=colors,
                                            viewmats=viewmat, Ks=K, width=W, height=H, packed=False, near_plane=0.01,
                                            far_plane=1e10, render_mode=mode, sh_degree=3, sparse_grad=False, absgrad=True,
                                            rasterize_mode="classic")
        strat.step_pre_backward(params, opt, state, 1, info)
        rgb = render[..., :3] + (1 - alpha) * 0.5
        loss = (rgb - 0.3).abs().mean()
        loss.backward()
        torch.cuda.synchronize()
        g = params["means"].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, "means gradient missing or not finite"
        assert info["means2d"].absgrad is not None, "absgrad missing"
        print("PASS rasterization %s forward+backward: alpha mean %.4f, |grad means| %.4e, visible %d"
              % (mode, alpha.mean().item(), g.abs().sum().item(), int((info["radii"] > 0).sum())))
        n0 = len(params["means"])
        strat.step_post_backward(params, opt, state, 2, info, packed=False)
        torch.cuda.synchronize()
        print("PASS DefaultStrategy refinement: %d -> %d Gaussians" % (n0, len(params["means"])))
        for o in opt.values():
            o.step(); o.zero_grad()
    from pytorch_msssim import SSIM
    a = torch.rand(1, 3, 256, 256, device=dev, requires_grad=True); b = torch.rand(1, 3, 256, 256, device=dev)
    s = SSIM(data_range=1.0, size_average=True, channel=3)(a, b); (1 - s).backward(); torch.cuda.synchronize()
    print("PASS SSIM forward+backward on GPU: %.5f" % s.item())
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    lp = LearnedPerceptualImagePatchSimilarity(normalize=True).to(dev)
    v = lp(a.detach().clamp(0, 1), b); torch.cuda.synchronize()
    print("PASS LPIPS (alex) on GPU: %.4f" % v.item())
    print("PREFLIGHT PASSED in %.1f s on %s" % (time.time() - t0, torch.cuda.get_device_name()))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        print("PREFLIGHT FAILED: %s: %s" % (type(e).__name__, str(e).splitlines()[0] if str(e) else ""))
        sys.exit(1)
