"""Check the outputs of run_full.sh: PLY layout, coordinates (against the COLMAP points of the dataset), metrics file, native files."""
import json, os, struct, sys
import numpy as np
from plyfile import PlyData
ds, out = sys.argv[1], sys.argv[2]
ply = PlyData.read(out + "/export/model.ply"); v = ply["vertex"]
names = [p.name for p in v.properties]
std = ["x", "y", "z", "nx", "ny", "nz"] + ["f_dc_%d" % i for i in range(3)] + ["f_rest_%d" % i for i in range(45)] + ["opacity"] + ["scale_%d" % i for i in range(3)] + ["rot_%d" % i for i in range(4)]
print("PLY: %d gaussians, %d properties, standard 3DGS layout: %s, all float32: %s" % (v.count, len(names), names == std, all(p.val_dtype == "f4" for p in v.properties)))
xyz = np.stack([v["x"], v["y"], v["z"]], 1)
print("PLY xyz percentiles 1/50/99:", np.round(np.percentile(xyz, [1, 50, 99], axis=0), 2).tolist(), "finite:", bool(np.isfinite(xyz).all()))
pts = []
with open(ds + "/sparse/0/points3D.bin", "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    for _ in range(n):
        d = struct.unpack("<QdddBBBd", f.read(43)); t = struct.unpack("<Q", f.read(8))[0]; f.seek(8 * t, 1); pts.append(d[1:4])
pts = np.array(pts)
print("COLMAP points percentiles 1/50/99:", np.round(np.percentile(pts, [1, 50, 99], axis=0), 2).tolist())
m = json.load(open(out + "/train_metrics.json")); print("train_metrics.json:", json.dumps(m))
print("best iteration:", open(out + "/export/native/best_iteration.txt").read().strip())
for r, d, fs in os.walk(out + "/export"):
    for fn in sorted(fs): print("  %-60s %10.1f MB" % (os.path.relpath(os.path.join(r, fn), out), os.path.getsize(os.path.join(r, fn)) / 2**20))
print("model dir:", " ".join(sorted(os.listdir(out + "/model"))))
print("train.log lines:", sum(1 for _ in open(out + "/train.log")))
