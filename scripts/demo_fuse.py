#!/usr/bin/env python
"""[demo-geom] Fuse rendered depth maps into a coloured surface point cloud and a surface mesh (Open3D TSDF, CPU).
Run in the tools environment (open3d, trimesh).
usage: demo_fuse.py <render_dir> <room_bounds.json> <out_dir> [voxel=0.02] [scale=1.0] [label]
<render_dir>: output of demo_render_depth.py (color/, depth/, cameras.json), dataset frame (z up, floor z = 0).
Outputs in <out_dir> (coordinates multiplied by <scale>; 1.0 = dataset frame with PROVISIONAL scale):
  room_pointcloud.ply        fused RGB surface points with normals, cropped to the room box, outliers removed
  room_pointcloud_down.ply   voxel-downsampled (2.5 x voxel)
  room_mesh_full.ply         TSDF mesh, cropped, small fragments removed, vertex colours
  room_mesh.glb / .ply       decimated ("optimised") mesh with vertex colours; GLB is y-up as the glTF standard requires
  geometry_info.json         counts, bounds, parameters, scale and frame notes
"""
import json, os, sys, time
import numpy as np, open3d as o3d, trimesh

rd, rb_path, out = sys.argv[1:4]
voxel = float(sys.argv[4]) if len(sys.argv) > 4 else 0.02
scale = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
label = sys.argv[6] if len(sys.argv) > 6 else os.path.basename(rd.rstrip("/"))
os.makedirs(out, exist_ok=True)
t0 = time.time()
C = json.load(open(rd + "/cameras.json")); frames = C["frames"]
B = json.load(open(rb_path))["bounds"]; MARGIN = 0.10
FLOOR_MARGIN = 0.35                                # glossy floor is reconstructed too deep in early checkpoints: keep it
lo = np.array([B["x_min"] - MARGIN, B["y_min"] - MARGIN, B["z_min"] - FLOOR_MARGIN]); hi = np.array([B["x_max"] + MARGIN, B["y_max"] + MARGIN, B["z_max"] + MARGIN])
DEPTH_TRUNC = 6.0
WMIN = float(os.environ.get("WMIN", 3))          # a surface voxel must be observed by at least WMIN views (removes single-view spikes)
import open3d.core as o3c
dev = o3c.Device("CPU:0")
vbg = o3d.t.geometry.VoxelBlockGrid(attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
                                    attr_channels=((1), (1), (3)), voxel_size=voxel, block_resolution=16, block_count=120000, device=dev)
skipped = 0
for i, f in enumerate(frames):
    col = o3d.t.io.read_image(rd + "/color/%05d.jpg" % i); dep = o3d.t.io.read_image(rd + "/depth/%05d.png" % i)
    K = o3c.Tensor(np.array([[f["fx"], 0, f["cx"]], [0, f["fy"], f["cy"]], [0, 0, 1]]), o3c.float64); E = o3c.Tensor(np.array(f["w2c"]), o3c.float64)
    try:
        bc = vbg.compute_unique_block_coordinates(dep, K, E, 1000.0, DEPTH_TRUNC, 4.0)
        vbg.integrate(bc, dep, col, K, K, E, 1000.0, DEPTH_TRUNC, 4.0)
    except RuntimeError as ex:                         # a view without any valid depth pixel
        skipped += 1; print("  view %d (%s) skipped: %s" % (i, f["name"], str(ex).splitlines()[0][-90:]), flush=True)
    if i % 50 == 0: print("  integrated %d / %d (%.0f s)" % (i, len(frames), time.time() - t0), flush=True)
print("TSDF integration of %d views done in %.0f s" % (len(frames), time.time() - t0), flush=True)


def fixcol(g, attr):
    c = np.asarray(getattr(g, attr))
    if len(c) and c.max() > 1.5: setattr(g, attr, o3d.utility.Vector3dVector(np.clip(c / 255.0, 0, 1)))
    return g


class _Vol:
    def extract_point_cloud(self): return fixcol(vbg.extract_point_cloud(weight_threshold=WMIN).to_legacy(), "colors")
    def extract_triangle_mesh(self): return fixcol(vbg.extract_triangle_mesh(weight_threshold=WMIN).to_legacy(), "vertex_colors")


vol = _Vol()

box = o3d.geometry.AxisAlignedBoundingBox(lo, hi)
# ---- point cloud: surface points of the TSDF, room crop, statistical outlier removal ----
pc = vol.extract_point_cloud(); n_raw = len(pc.points)
pc = pc.crop(box); n_crop = len(pc.points)
pc, _ = pc.remove_statistical_outlier(nb_neighbors=24, std_ratio=2.5); n_sor = len(pc.points)
pc_down = pc.voxel_down_sample(2.5 * voxel)
print("point cloud: raw %d -> room crop %d -> outlier removal %d -> downsampled %d" % (n_raw, n_crop, n_sor, len(pc_down.points)), flush=True)

# ---- mesh: TSDF surface, room crop, drop small fragments, decimate ----
mesh = vol.extract_triangle_mesh(); n_tri_raw = len(mesh.triangles)
mesh = mesh.crop(box)
cl, cn, _ = mesh.cluster_connected_triangles(); cl = np.asarray(cl); cn = np.asarray(cn)
MIN_TRI = 400                                                       # fragments below ~0.08 m2 at 2 cm voxels are floaters
mesh.remove_triangles_by_mask(cn[cl] < MIN_TRI); mesh.remove_unreferenced_vertices()
mesh.remove_degenerate_triangles(); mesh.remove_duplicated_vertices(); n_tri_full = len(mesh.triangles)
TARGET = min(n_tri_full, 600000)
dec = mesh.simplify_quadric_decimation(TARGET)
dec.remove_degenerate_triangles(); dec.remove_unreferenced_vertices(); dec.compute_vertex_normals(); mesh.compute_vertex_normals()
print("mesh: raw %d triangles -> cleaned %d (%d fragments removed) -> decimated %d" % (n_tri_raw, n_tri_full, int((cn < MIN_TRI).sum()), len(dec.triangles)), flush=True)

# ---- export: dataset frame (unscaled, for segmentation) and scaled deliverables ----
os.makedirs(out + "/dataset_frame", exist_ok=True)
o3d.io.write_point_cloud(out + "/dataset_frame/room_pointcloud.ply", pc)
o3d.io.write_point_cloud(out + "/dataset_frame/room_pointcloud_down.ply", pc_down)
o3d.io.write_triangle_mesh(out + "/dataset_frame/room_mesh.ply", dec)
for g in (pc, pc_down, mesh, dec): g.scale(scale, center=np.zeros(3))
o3d.io.write_point_cloud(out + "/room_pointcloud.ply", pc)
o3d.io.write_point_cloud(out + "/room_pointcloud_down.ply", pc_down)
o3d.io.write_triangle_mesh(out + "/room_mesh_full.ply", mesh)
o3d.io.write_triangle_mesh(out + "/room_mesh.ply", dec)
V = np.asarray(dec.vertices); Fc = np.asarray(dec.triangles); col = (np.asarray(dec.vertex_colors) * 255 + 0.5).astype(np.uint8)
tm = trimesh.Trimesh(vertices=V, faces=Fc, vertex_colors=np.concatenate([col, np.full((len(col), 1), 255, np.uint8)], 1), process=False)
tm.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float))        # z-up -> glTF y-up
tm.export(out + "/room_mesh.glb")
P = np.asarray(pc.points)
info = dict(label=label, source_ply=C.get("ply"), views=len(frames), min_views_per_voxel=WMIN, floor_margin_m=FLOOR_MARGIN, voxel_m=voxel, sdf_trunc_m=4 * voxel, depth_trunc_m=DEPTH_TRUNC,
            scale_applied=scale, frame="dataset frame x scale: z up, floor z = 0; GLB is y-up (x, z, -y)",
            scale_note="metric = dataset frame x scale_applied; scale from the measured operating-table length 2.525 m (work/table_scale/metric_scale.json, +-0.8 %, single reference -> PROVISIONAL); scale 1.0 would mean the unscaled dataset frame (also saved in dataset_frame/)",
            room_box_min=(lo * scale).tolist(), room_box_max=(hi * scale).tolist(),
            points_raw=n_raw, points_room=n_crop, points_clean=n_sor, points_down=len(pc_down.points), down_voxel_m=2.5 * voxel,
            mesh_triangles_raw=n_tri_raw, mesh_triangles_full=n_tri_full, mesh_triangles=len(dec.triangles), mesh_vertices=len(V),
            cloud_min=P.min(0).tolist(), cloud_max=P.max(0).tolist(), seconds=round(time.time() - t0, 1),
            files={k: os.path.getsize(out + "/" + k) for k in ("room_pointcloud.ply", "room_pointcloud_down.ply", "room_mesh_full.ply", "room_mesh.ply", "room_mesh.glb")})
json.dump(info, open(out + "/geometry_info.json", "w"), indent=1)
print("written to %s in %.0f s: cloud %d pts, down %d pts, mesh %d tris" % (out, time.time() - t0, n_sor, len(pc_down.points), len(dec.triangles)))
