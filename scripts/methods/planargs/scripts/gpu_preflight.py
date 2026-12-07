"""GPU preflight for PlanarGS, run at the start of the training job with CUDA_LAUNCH_BLOCKING=1 (cwd = PlanarGS checkout).

Checks, on the GPU the job got: every compiled extension has kernels for this GPU, the plane rasteriser forward AND backward
through PlanarGS' render() with every training loss (L1, SSIM, scale, prior depth, co-planar, prior normal, depth-normal),
simple-knn, DUSt3R inference (patched shape-batched path, mixed portrait/landscape images) + a short global alignment,
GroundingDINO (custom deformable-attention CUDA op) + SAM ViT-H on a real image. Exit code 0 = all passed.
usage: gpu_preflight.py <prepared data dir with images/>
"""
import os, sys, time, math, glob, subprocess, traceback
import numpy as np
import torch

DATA = sys.argv[1]
sys.path.insert(0, os.getcwd())
t0 = time.time()


def step(name):
    print("[preflight] %-55s (%.0f s)" % (name, time.time() - t0), flush=True)


def fail(msg):
    print("[preflight] FAIL: " + msg, flush=True)
    sys.exit(1)


try:
    assert torch.cuda.is_available(), "no CUDA device visible"
    cap = torch.cuda.get_device_capability(0)
    sm = "sm_%d%d" % cap
    print("[preflight] torch %s cuda %s | GPU %s %s | torch archs %s | CUDA_LAUNCH_BLOCKING=%s" % (
        torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), sm, torch.cuda.get_arch_list(),
        os.environ.get("CUDA_LAUNCH_BLOCKING")), flush=True)
    if sm not in torch.cuda.get_arch_list():
        fail("torch has no kernels for %s" % sm)

    # 1. every compiled extension must contain SASS for this GPU (the 'no kernel image is available' failure)
    import importlib
    mods = ["diff_plane_rasterization._C", "simple_knn._C", "pytorch3d._C", "groundingdino._C"]
    cuobjdump = os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "cuobjdump")
    sos = [(m, importlib.import_module(m).__file__) for m in mods]
    sos += [("curope (DUSt3R RoPE)", f) for f in glob.glob(os.path.join(os.getcwd(), "submodules/dust3r/croco/models/curope/curope*.so"))]
    for m, so in sos:
        out = subprocess.run([cuobjdump, "--list-elf", so], capture_output=True, text=True).stdout
        archs = sorted(set(a for a in __import__("re").findall(r"sm_\d+", out)))
        print("[preflight] %-32s %s" % (m, " ".join(archs)))
        if sm not in archs:
            fail("%s has no kernels for %s (%s); rebuild with TORCH_CUDA_ARCH_LIST='8.0;8.6;9.0'" % (m, sm, so))
    step("extensions contain %s" % sm)

    # 2. rasteriser + all training losses, forward and backward
    from simple_knn._C import distCUDA2
    d = distCUDA2(torch.rand(1000, 3).cuda()); torch.cuda.synchronize()
    assert torch.isfinite(d).all()
    from argparse import Namespace
    from scene.gaussian_model import GaussianModel, BasicPointCloud
    from gaussian_renderer import render
    from scene.cameras import MiniCam
    from common_utils.graphics_utils import getProjectionMatrix, get_k
    from common_utils.loss_utils import l1_loss, l2_loss, ssim
    from planar.co_planar import co_planar
    from arguments import OptimizationParams
    from argparse import ArgumentParser
    opt = Namespace(**{k.lstrip("_"): v for k, v in vars(OptimizationParams(ArgumentParser())).items()})
    g = GaussianModel(3)
    n = 20000
    pts = (np.random.rand(n, 3) - 0.5) * 2
    g.create_from_pcd(BasicPointCloud(points=pts, colors=np.random.rand(n, 3), normals=np.zeros((n, 3))), 1.0)
    g.training_setup(opt)
    W, H, fov = 320, 240, math.radians(60)
    fovy = 2 * math.atan(math.tan(fov / 2) * H / W)
    w2c = torch.eye(4).cuda(); w2c[3, 2] = 3.0
    proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fov, fovY=fovy).transpose(0, 1).cuda()
    cam = MiniCam(W, H, fovy, fov, 0.01, 100.0, w2c, w2c @ proj)
    cam.K, cam.inv_K = get_k(fov, fovy, H, W)
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    out = render(cam, g, pipe, torch.zeros(3).cuda(), return_plane=True, return_depth_normal=True)
    image, depth, rnormal, dnormal = out["render"], out["plane_depth"], out["rendered_normal"], out["depth_normal"]
    gt = torch.rand_like(image)
    prior_depth = depth.detach() * 1.05 + 0.01
    prior_normal = torch.nn.functional.normalize(torch.rand_like(dnormal) - 0.5, dim=0)
    canny = torch.ones(H, W, device="cuda"); conf = torch.ones(H, W, device="cuda", dtype=torch.int64)
    planes = torch.zeros(H, W, device="cuda", dtype=torch.int64); planes[70:170, 100:155] = 1; planes[70:170, 165:220] = 2
    loss = 0.8 * l1_loss(image, gt) + 0.2 * (1.0 - ssim(image, gt))
    vis = out["visibility_filter"]
    if vis.sum() > 0:
        loss = loss + 100.0 * torch.sort(g.get_scaling[vis], dim=-1)[0][..., 0].mean()
    loss = loss + 0.05 * l2_loss(prior_depth, depth * (prior_depth > 0), canny * conf)
    pd = co_planar(depth, planes.clone(), cam.inv_K)
    pm = (planes > 0).int()
    loss = loss + 0.5 * l1_loss(depth, pd, pm)
    loss = loss + 0.2 * (l1_loss(prior_normal, dnormal, pm * canny * conf) + torch.mean((1 - (prior_normal * dnormal).sum(0)) * pm * canny * conf))
    loss = loss + 0.05 * l1_loss(rnormal, dnormal, (1 - pm) * canny)
    loss.backward()
    torch.cuda.synchronize()
    gsum = float(g._xyz.grad.abs().sum())
    if not math.isfinite(float(loss)) or not math.isfinite(gsum):   # random test scene: a warning, not a kernel failure
        print("[preflight] WARNING: non-finite loss/gradient on the random test scene: loss %s grad %s" % (float(loss), gsum))
    g.optimizer.step()
    print("[preflight] render %s visible %d loss %.5f |grad xyz| %.4g" % (tuple(image.shape), int(vis.sum()), float(loss), gsum))
    step("rasteriser forward+backward with all PlanarGS losses")
    del g, out, loss
    torch.cuda.empty_cache()

    # 2b. Camera loading with the patched compact / half-resolution prior storage (synthetic prior files, as the prior stages write them)
    import tempfile, json as _json
    from PIL import Image as _Image
    from scene.cameras import Camera
    tmp = tempfile.mkdtemp(prefix="pgs_preflight_", dir=os.environ.get("PREFLIGHT_TMP", None))
    Hc, Wc = 215, 383
    for sub in ["images", "masks", "geomprior/aligned_depth", "geomprior/prior_normal", "geomprior/resized_confs", "planarprior/mask"]:
        os.makedirs(os.path.join(tmp, sub), exist_ok=True)
    _Image.fromarray((np.random.rand(Hc, Wc, 3) * 255).astype(np.uint8)).save(os.path.join(tmp, "images/x.png"))
    lm = np.full((Hc, Wc), 255, np.uint8); lm[:, :50] = 0
    _Image.fromarray(lm).save(os.path.join(tmp, "masks/x.png"))
    hd = np.random.rand((Hc + 1) // 2, (Wc + 1) // 2).astype(np.float32) + 1
    np.save(os.path.join(tmp, "geomprior/aligned_depth/x.npy"), hd)
    np.save(os.path.join(tmp, "geomprior/prior_normal/x.npy"), np.random.rand(hd.shape[0], hd.shape[1], 3).astype(np.float16))
    np.save(os.path.join(tmp, "geomprior/resized_confs/x.npy"), (np.random.rand(*hd.shape) * 10).astype(np.float16))
    _json.dump({"x": 0.7}, open(os.path.join(tmp, "geomprior/depth_weights.json"), "w"))
    _json.dump({"conf_max": 10.0}, open(os.path.join(tmp, "geomprior/conf_max.json"), "w"))
    pmask = np.zeros((1, Hc, Wc), np.int16); pmask[0, 20:120, 60:200] = 1; pmask[0, 130:200, 210:380] = 2
    np.save(os.path.join(tmp, "planarprior/mask/x.npy"), pmask)
    prm = Namespace(canny_thresh=[50, 150], conf_thresh=0.1, use_weights=True)
    c = Camera(colmap_id=1, R=np.eye(3), T=np.array([0.0, 0.0, 3.0]), FoVx=1.0, FoVy=0.6, resolution=(Wc, Hc), path=tmp,
               params=prm, image_name=("x", ".png"), uid=0, data_device="cpu")
    pdp, pn, pc, pp = c.priordepth.cuda(), c.priornormal.cuda(), c.depth_conf.cuda(), c.planarmask.cuda()
    assert pdp.shape == (Hc, Wc) and pn.shape == (3, Hc, Wc) and pc.shape == (Hc, Wc) and pp.shape == (Hc, Wc), (pdp.shape, pn.shape, pc.shape, pp.shape)
    assert torch.allclose(pdp[::2, ::2].cpu(), torch.from_numpy(hd)), "prior depth round trip"
    assert int(pp[:, :50].max()) == 0 and int(pp.max()) == 2, "plane mask / loss mask"
    assert c.gt_image.shape == (3, Hc, Wc) and c.loss_mask is not None and c.canny_mask.shape == (Hc, Wc)
    print("[preflight] Camera: depth %s normal %s conf %s (%.2f valid) planes %s, weight %.2f" % (tuple(pdp.shape), tuple(pn.shape),
          tuple(pc.shape), float(pc.float().mean()), tuple(pp.shape), float(c.depth_weight)))
    step("Camera loading with compact half-resolution priors")

    # 3. DUSt3R (shape-batched inference + global alignment) on four real images with mixed shapes
    from PIL import Image
    files = sorted(glob.glob(os.path.join(DATA, "images", "*")))
    by_shape = {}
    for f in files[:: max(1, len(files) // 60)]:
        s = Image.open(f).size
        by_shape.setdefault(s[0] > s[1], []).append(f)
    pick = (by_shape.get(True, [])[:2] + by_shape.get(False, [])[:2]) or files[:4]
    print("[preflight] DUSt3R test images:", [os.path.basename(p) for p in pick])
    from geomprior import run_dust3r as RD
    from submodules.dust3r.dust3r.utils.image import load_images
    from submodules.dust3r.dust3r.image_pairs import make_pairs
    from submodules.dust3r.dust3r.cloud_opt import global_aligner, GlobalAlignerMode
    from submodules.dust3r.dust3r.model import AsymmetricCroCo3DStereo
    from models.pos_embed import RoPE2D
    print("[preflight] DUSt3R RoPE implementation:", RoPE2D.__name__)
    model = AsymmetricCroCo3DStereo.from_pretrained(os.environ["CKPT_MV"]).to("cuda").eval()
    imgs = load_images(pick, size=512, verbose=False)
    pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
    o_bs = RD._inference_by_shape(pairs, model, "cuda", 8, False)
    o_1 = RD.inference(pairs, model, "cuda", batch_size=1, verbose=False)
    if list(o_bs["view1"]["idx"]) != list(o_1["view1"]["idx"]) or list(o_bs["view2"]["idx"]) != list(o_1["view2"]["idx"]):
        fail("shape-batched DUSt3R inference returned the pairs in a different order")
    dev = max(float((a - b).abs().max() / b.abs().max().clamp_min(1e-6)) for a, b in zip(o_bs["pred1"]["pts3d"], o_1["pred1"]["pts3d"]))
    print("[preflight] DUSt3R %d pairs, pair order identical; batched vs batch-size-1 max rel. diff pts3d = %.2e" % (len(pairs), dev))
    if dev > 5e-2:
        print("[preflight] WARNING: batched and batch-size-1 DUSt3R results differ more than expected (TF32?)")
    scene = global_aligner(o_bs, device="cuda", mode=GlobalAlignerMode.PointCloudOptimizer, verbose=False)
    l = scene.compute_global_alignment(init="mst", niter=20, schedule="linear", lr=0.01)
    dm = scene.get_depthmaps()
    torch.cuda.synchronize()
    if not all(torch.isfinite(x).all() for x in dm):
        fail("DUSt3R global alignment produced non-finite depth")
    print("[preflight] DUSt3R global alignment loss %.4f, depth %s" % (float(l), tuple(dm[0].shape)))
    step("DUSt3R inference + global alignment")
    del model, scene, o_bs, o_1
    torch.cuda.empty_cache()

    # 4. GroundingDINO (custom CUDA op) + SAM ViT-H on one real image
    from lp3.run_groundedsam import GroundingDINO, SAM
    det = GroundingDINO("cuda"); det.load_model(os.environ["CKPT_DET"])
    det.load_image(pick[0])
    boxes, phrases = det.get_detection_output("wall. floor. door. screen. window. ceiling. table", with_logits=False)
    Wi, Hi = Image.open(pick[0]).size
    for i in range(boxes.size(0)):
        boxes[i] = boxes[i] * torch.Tensor([Wi, Hi, Wi, Hi]); boxes[i][:2] -= boxes[i][2:] / 2; boxes[i][2:] += boxes[i][:2]
    print("[preflight] GroundingDINO: %d boxes %s" % (boxes.size(0), phrases[:8]))
    seg = SAM("cuda"); seg.load_model(os.environ["CKPT_SEG"])
    seg.load_image(pick[0])
    if boxes.size(0) == 0:
        boxes = torch.tensor([[0.0, 0.0, Wi / 2.0, Hi / 2.0]])
    masks = seg.get_segmentation_mask(boxes)
    torch.cuda.synchronize()
    print("[preflight] SAM masks %s, mean coverage %.3f" % (tuple(masks.shape), float(masks.float().mean())))
    step("GroundingDINO + SAM")
    print("[preflight] peak GPU memory %.1f GiB" % (torch.cuda.max_memory_allocated() / 2**30))
    print("PREFLIGHT OK", flush=True)
except SystemExit:
    raise
except Exception as e:
    traceback.print_exc()
    fail("%s: %s" % (type(e).__name__, str(e)[:300]))
