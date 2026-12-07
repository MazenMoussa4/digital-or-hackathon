#!/usr/bin/env python
"""Write Exports/demo/REPORT_DEMO.md (concise results report + SCP commands) from the published demo files.
usage: make_demo_report.py <demo_dir>"""
import csv, json, os, sys, glob, datetime
D = sys.argv[1]; W = "/scratch/htc/skhawari/medtech_or"
O = json.load(open(D + "/objects.json")); SC = json.load(open(D + "/metric_scale.json"))
G = json.load(open(D + "/geometry_info.json")) if os.path.exists(D + "/geometry_info.json") else {}
rows = list(csv.DictReader(open(D + "/distances.csv")))
def size(f):
    b = os.path.getsize(f); return "%.0f MB" % (b / 1e6) if b > 1e6 else "%.0f kB" % (b / 1e3)
named = [o for o in O["objects"] if o["cls"] != "other_segment"]
rob = named[0]; tab = named[1]
# training summary (validation PSNR at the end of training, from the run logs/metrics)
def last_psnr(m):
    for f in (W + "/runs/%s/export/eval.json" % m, W + "/runs/%s/eval.json" % m):
        if os.path.exists(f):
            try:
                j = json.load(open(f)); return j.get("psnr") or j.get("PSNR")
            except Exception: pass
    return None
H = "skhawari@htc-login03.zib.de"; R = "/scratch/htc/skhawari/medtech_or/Exports/demo"
L = []
L.append("# Operating-room digital twin: demo results\n")
L.append("_Generated %s. Every measurement below is **PROVISIONAL**: the metric scale rests on one reference dimension._\n" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
L.append("## What was done\n")
L.append("1. **Reconstruction.** The validated GLOMAP camera model gave the poses: 3,399 of 3,441 images registered, mean reprojection error 1.23 px. COLMAP was not rerun.")
L.append("   - Gaussian model (`room_gaussians.ply`): 3DGUT, 30k iterations. Outside-room Gaussians and floaters were removed conservatively, leaving 1.25 M Gaussians. It is a standard 3DGS PLY and opens in Brush.")
if G:
    L.append("   - Surface geometry (`room_pointcloud.ply`, `room_mesh.glb`) comes from the **%s** model (2D Gaussian splatting, chosen for its clean surfaces). The fusion steps were:" % (G.get("label", "?")))
    L.append("     - rasterise depth from %s registered cameras, every 5th view at half resolution, keeping alpha > 0.85 and filtering depth edges;" % G.get("views", "?"))
    L.append("     - integrate into an Open3D TSDF with 2 cm voxels, keeping voxels seen from at least 3 views;")
    L.append("     - crop to the room and remove statistical outliers;")
    L.append("     - write a 5 cm downsampled copy of the cloud and decimate the mesh to 600k triangles.")
    L.append("   - `scene.blend` combines the mesh, the point cloud, the boxes, the labels and the distance lines for Blender.")
    L.append("   - Known limitation: the glossy floor next to the table is partly missing or reconstructed too deep. `scene.blend` therefore adds an idealised z = 0 reference plane, marked as not measured.")
L.append("2. **Metric scale.** The measured operating-table length is 2.525 m. The tabletop in the model is %.3f units long (mean of two fused clouds), so the scale factor is **%.4f**, with about ±0.8 %% end-localisation uncertainty." % (SC["table_length_model_units"]["used_mean"], SC["scale_factor"]))
L.append("   - Both tabletop ends were checked by projecting them into reference photos (`screenshots/04_scale_reference_*`).")
L.append("   - Only this one reference dimension was available, so no independent validation was possible. Every distance is therefore marked PROVISIONAL.")
L.append("   - Plausibility checks after scaling: tabletop height %.2f m; main ceiling about 2.76–2.81 m." % (SC["implied"]["tabletop_height_m"]))
L.append("3. **Segmentation (Open3D)** of the fused cloud. Steps, in order:")
L.append("   - 2 cm voxel downsampling and statistical outlier removal.")
L.append("   - RANSAC planes for the floor and ceiling.")
L.append("   - Per-wall RANSAC, keeping the outermost tall vertical plane.")
L.append("   - DBSCAN instances, with upright 3D bounding boxes.")
L.append("   - Result: %d instances, saved as `room_segmented.ply` and `boxes_lineset.ply`." % len(O["objects"]))
L.append("4. **Robot and table identification.** Both were identified from geometric segments and confirmed manually by projecting their boxes into the reference photos IMG_0353, IMG_0346 and IMG_0367 (`screenshots/photo_*`).")
L.append("   - Nearby equipment was labelled the same way. Uncertain items are marked *probable* in `objects.json`.\n")
L.append("## Robot and operating table (metric, z up, floor z = 0)\n")
L.append("| Object | Centroid x, y, z [m] | Box length × width × height [m] | Yaw | Identification |")
L.append("|---|---|---|---|---|")
for o in named:
    b = o["upright_box_m"]
    L.append("| %s | %.2f, %.2f, %.2f | %.2f × %.2f × %.2f | %.0f° | %s |" % (o["name"], *o["centroid_m"], *b["size"], b["yaw_deg"], (o.get("note") or o["identification"]).split(";")[0]))
L.append("\n## Minimum surface-to-surface distances (PROVISIONAL)\n")
L.append("| From | To | Min. distance [m] | Method |")
L.append("|---|---|---|---|")
for r in rows:
    L.append("| %s | %s | **%.2f** | %s |" % (r["object_a"], r["object_b"], float(r["min_distance_m"]), r["method"].split(";")[0]))
L.append("\nThe closest point pairs are listed in `distances.csv` and drawn in `screenshots/03_distances.png`.\n")
L.append("**How the walls were found** (metric plane offsets):\n")
for k, w in sorted(O["walls"].items()):
    src = w["source"]
    if "room-bounds" in src:
        src = "not reconstructed up to the ceiling: it is hidden behind cabinets and the C-arm. The wall face comes from the SfM room bounds, so distances to this wall have **lower confidence (about ±0.3 m)**"
    L.append("- `%s` at %.2f m: %s" % (k, w["offset_m"] * (w["normal"][0] + w["normal"][1]), src))
L.append("")
L.append("**Accuracy.** Each distance carries several uncertainties:")
L.append("- the scale uncertainty, about ±0.8 %;")
L.append("- the 2 cm voxel size;")
L.append("- reconstruction noise, a few cm on well-observed surfaces and more on thin, glossy or rarely seen parts;")
L.append("- wall-plane ambiguity, up to about 0.1–0.2 m where cabinets stand in front of a wall.\n")
L.append("**Sessions.** The data come from several recording sessions. The operating table did not move between them, but the C-arm did, so the C-arm cluster is only approximate.\n")
L.append("## Files (`Exports/demo/`)\n")
L.append("| File | Size | Content |")
L.append("|---|---|---|")
desc = {"room_gaussians.ply": "3D Gaussian splatting model (3DGUT, cleaned, metric): open in **Brush**",
        "room_pointcloud.ply": "fused RGB surface point cloud (metric, with normals)",
        "room_pointcloud_down.ply": "downsampled point cloud (5 cm)",
        "room_mesh.glb": "optimised surface mesh (glTF, y-up)",
        "room_mesh.ply": "the same mesh as PLY (z-up)",
        "room_segmented.ply": "segmented point cloud: robot red, table blue, other instances in random colours, planes in fixed colours",
        "boxes_lineset.ply": "3D bounding boxes as line set (Blender/Open3D)",
        "scene.blend": "Blender scene: mesh, point cloud, boxes, labels, distance lines",
        "objects.json": "objects: centroids, AABBs, upright boxes, identification notes, walls, distances",
        "distances.csv": "minimum distances with closest points (PROVISIONAL)",
        "metric_scale.json": "scale factor and its derivation",
        "geometry_info.json": "provenance of the fused geometry"}
for f in sorted(os.listdir(D)):
    if os.path.isfile(D + "/" + f) and f in desc: L.append("| `%s` | %s | %s |" % (f, size(D + "/" + f), desc[f]))
L.append("| `screenshots/` | | %s |" % ", ".join(sorted(os.listdir(D + "/screenshots"))))
L.append("\n## Download (SCP)\n")
L.append("```bash\n# whole demo folder (~%d MB)\nscp -r %s:%s ./or_demo\n" % (sum(os.path.getsize(p) for p in glob.glob(D + "/**", recursive=True) if os.path.isfile(p)) / 1e6, H, R))
L.append("# individual files")
for f in ("room_gaussians.ply", "room_pointcloud.ply", "room_mesh.glb", "room_segmented.ply", "scene.blend", "objects.json", "distances.csv", "REPORT_DEMO.md"):
    L.append("scp %s:%s/%s ." % (H, R, f))
L.append("scp -r %s:%s/screenshots ." % (H, R))
L.append("```\n")
L.append("## How to view\n")
L.append("- **Brush:** open `room_gaussians.ply`.")
L.append("- **Blender:** open `scene.blend`. It contains the mesh, the point cloud, the bounding boxes, the labels and the distance lines.")
L.append("- `room_segmented.ply` and `boxes_lineset.ply` can also be imported into Blender directly (File → Import → PLY).")
open(D + "/REPORT_DEMO.md", "w").write("\n".join(L) + "\n"); print("wrote", D + "/REPORT_DEMO.md")
