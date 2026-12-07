#!/usr/bin/env python
"""Bounded TSDF mesh from a trained 2DGS PLY, using an evenly spaced subset of the training cameras.

render.py of 2DGS loads every image and fuses every training view (hours and >100 GB for ~2,400 views at 2 MP);
this script loads only the cameras it fuses. Masked pixels (mask 0) are not fused. Coordinates = dataset coordinates.

usage: REPO_DIR=<patched 2DGS checkout> mesh_subset.py <DS> <point_cloud.ply> <out_dir> [--views 300] [--res_div 2] [--voxel 0.02] [--depth_trunc 8]
writes <out_dir>/mesh.ply (raw) and <out_dir>/mesh_post.ply (50 largest connected clusters)
"""
import argparse, os, sys, time
t0 = time.time()
sys.path.insert(0, os.environ.get("REPO_DIR", "./2d-gaussian-splatting"))  # patched 2DGS checkout
import numpy as np, torch, open3d as o3d
from scene.dataset_readers import readColmapSceneInfo
from scene.gaussian_model import GaussianModel
from utils.camera_utils import cameraList_from_camInfos
from utils.mesh_utils import GaussianExtractor, post_process_mesh
from gaussian_renderer import render

ap = argparse.ArgumentParser()
ap.add_argument("ds"); ap.add_argument("ply"); ap.add_argument("out")
ap.add_argument("--views", type=int, default=300)
ap.add_argument("--res_div", type=int, default=2, choices=[1, 2, 4, 8])
ap.add_argument("--voxel", type=float, default=0.02)
ap.add_argument("--depth_trunc", type=float, default=8.0)
ap.add_argument("--images", default="images")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
si = readColmapSceneInfo(a.ds, a.images, True, model_path=a.out)
cams = si.train_cameras
if len(cams) > a.views:
    cams = [cams[i] for i in np.unique(np.linspace(0, len(cams) - 1, a.views).round().astype(int))]
views = cameraList_from_camInfos(cams, 1.0, argparse.Namespace(resolution=a.res_div, data_device="cpu"))
g = GaussianModel(3); g.load_ply(a.ply)
pipe = argparse.Namespace(convert_SHs_python=False, compute_cov3D_python=False, depth_ratio=0.0, debug=False)
ex = GaussianExtractor(g, render, pipe, bg_color=[0, 0, 0])
ex.gaussians.active_sh_degree = 0  # diffuse colour only, as render.py does
ex.reconstruction(views)
mesh = ex.extract_mesh_bounded(voxel_size=a.voxel, sdf_trunc=4.0 * a.voxel, depth_trunc=a.depth_trunc)
o3d.io.write_triangle_mesh(os.path.join(a.out, "mesh.ply"), mesh)
post = post_process_mesh(mesh, cluster_to_keep=50)
o3d.io.write_triangle_mesh(os.path.join(a.out, "mesh_post.ply"), post)
if os.path.exists(os.path.join(a.out, "points3D_init.ply")):
    os.remove(os.path.join(a.out, "points3D_init.ply"))
print("mesh: %d views (1/%d resolution), voxel %.3f, %d vertices raw, %d after clustering, %.0f s incl. imports" % (
    len(views), a.res_div, a.voxel, len(mesh.vertices), len(post.vertices), time.time() - t0))
