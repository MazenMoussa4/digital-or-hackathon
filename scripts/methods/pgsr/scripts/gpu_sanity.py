"""GPU sanity check for the PGSR env."""
import sys, importlib, torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version())
assert torch.cuda.is_available(), "no CUDA device"
print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "| arch list", torch.cuda.get_arch_list())
for m in ["diff_plane_rasterization", "simple_knn._C", "pytorch3d.transforms", "open3d", "lpips", "cv2", "plyfile"]:
    mod = importlib.import_module(m); print("import ok:", m, getattr(mod, "__version__", ""))
from simple_knn._C import distCUDA2
print("distCUDA2:", float(distCUDA2(torch.rand(1000, 3).cuda()).mean()))
print("SANITY OK")
