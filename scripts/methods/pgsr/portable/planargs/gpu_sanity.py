"""GPU sanity check for the PlanarGS env: torch/CUDA, compiled extensions, one rasteriser call, model weights loadable offline."""
import os, sys, time, importlib
import torch

print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version())
assert torch.cuda.is_available(), "no CUDA device"
print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "| arch list", torch.cuda.get_arch_list())
for m in ["diff_plane_rasterization", "simple_knn._C", "pytorch3d.transforms", "groundingdino", "segment_anything", "open3d", "lpips"]:
    importlib.import_module(m); print("import ok:", m)

# simple-knn on GPU
from simple_knn._C import distCUDA2
print("distCUDA2:", distCUDA2(torch.rand(1000, 3).cuda()).mean().item())

# plane rasteriser forward/backward through the PlanarGS render() with a random Gaussian model
sys.path.insert(0, os.getcwd())
from argparse import Namespace
from scene.gaussian_model import GaussianModel, BasicPointCloud
from gaussian_renderer import render
from scene.cameras import MiniCam
from common_utils.graphics_utils import getProjectionMatrix, get_k
import numpy as np, math
g = GaussianModel(3)
n = 20000
pts = (np.random.rand(n, 3) - 0.5) * 2
g.create_from_pcd(BasicPointCloud(points=pts, colors=np.random.rand(n, 3), normals=np.zeros((n, 3))), 1.0)
W, H, fov = 640, 360, math.radians(60)
fovy = 2 * math.atan(math.tan(fov / 2) * H / W)
w2c = torch.eye(4).cuda(); w2c[3, 2] = 3.0   # row-vector convention: camera 3 units in front of the cloud
proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fov, fovY=fovy).transpose(0, 1).cuda()
cam = MiniCam(W, H, fovy, fov, 0.01, 100.0, w2c, w2c @ proj)
cam.K, cam.inv_K = get_k(fov, fovy, H, W)
pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
t = time.time()
out = render(cam, g, pipe, torch.zeros(3).cuda())
loss = out["render"].mean() + out["plane_depth"].mean() + out["depth_normal"].abs().mean()
loss.backward()
torch.cuda.synchronize()
print("render ok: image", tuple(out["render"].shape), "visible", int(out["visibility_filter"].sum()), "grad", float(g._xyz.grad.abs().sum()), "%.2fs" % (time.time() - t))

# foundation-model weights readable + BERT available offline
for k in ["CKPT_MV", "CKPT_DET", "CKPT_SEG"]:
    p = os.environ[k]; print(k, os.path.getsize(p) // 2**20, "MiB", p)
from transformers import AutoTokenizer, BertModel
AutoTokenizer.from_pretrained("bert-base-uncased"); BertModel.from_pretrained("bert-base-uncased"); print("bert-base-uncased available offline")
print("SANITY OK")
