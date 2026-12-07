#!/usr/bin/env python
"""PGSR mesh export (TSDF fusion of rendered depth) for a trained model, on a subset of the training views.

Same procedure as PGSR's render.py (its render_set / clean_mesh are reused), but
  * the cameras are built without preloading the images (render.py reloads the whole dataset first),
  * at most --max_views evenly spaced training views are fused (bounded runtime on datasets with thousands of images),
  * pixels excluded by a loss mask are not fused (render.py does this through view.mask).
usage: mesh_export.py -m <model_dir> --iteration N [--max_views 600] [--voxel_size 0.02] [--max_depth 10] [--use_depth_filter]
"""
import os, sys
SRC = os.environ["PGSR_SRC"]   # PGSR source tree (set by run_full.sh / train.sh)
os.chdir(SRC); sys.path.insert(0, SRC)
import numpy as np, torch, open3d as o3d
from argparse import ArgumentParser
import render as R
from arguments import ModelParams, PipelineParams, get_combined_args
from scene import Scene
from gaussian_renderer import GaussianModel

parser = ArgumentParser()
model = ModelParams(parser, sentinel=True)
pipeline = PipelineParams(parser)
parser.add_argument("--iteration", default=-1, type=int)
parser.add_argument("--max_views", default=600, type=int)
parser.add_argument("--voxel_size", default=0.02, type=float)
parser.add_argument("--max_depth", default=10.0, type=float)
parser.add_argument("--use_depth_filter", action="store_true")
args = get_combined_args(parser)
dataset = model.extract(args)
dataset.preload_img = False
with torch.no_grad():
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    views = scene.getTrainCameras()
    if 0 < args.max_views < len(views):
        views = [views[i] for i in np.unique(np.linspace(0, len(views) - 1, args.max_views).round().astype(int))]
    for v in views:
        if v.mask is not None: v.mask = v.mask.cuda()
    print("TSDF fusion of %d views, voxel %.3f m, max depth %.1f m" % (len(views), args.voxel_size, args.max_depth), flush=True)
    bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    volume = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=args.voxel_size, sdf_trunc=4.0 * args.voxel_size,
                                                          color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    R.render_set(dataset.model_path, "train", scene.loaded_iter, views, scene, gaussians, pipeline.extract(args), bg,
                 max_depth=args.max_depth, volume=volume, use_depth_filter=args.use_depth_filter)
    mesh = volume.extract_triangle_mesh()
    path = os.path.join(dataset.model_path, "mesh"); os.makedirs(path, exist_ok=True)
    o3d.io.write_triangle_mesh(os.path.join(path, "tsdf_fusion.ply"), mesh, write_triangle_uvs=True, write_vertex_colors=True, write_vertex_normals=True)
    post = R.clean_mesh(mesh); post.remove_unreferenced_vertices(); post.remove_degenerate_triangles()   # drops components below 1000 triangles
    o3d.io.write_triangle_mesh(os.path.join(path, "tsdf_fusion_post.ply"), post, write_triangle_uvs=True, write_vertex_colors=True, write_vertex_normals=True)
    print("mesh: %d vertices raw, %d after cleaning -> %s" % (len(mesh.vertices), len(post.vertices), path))
