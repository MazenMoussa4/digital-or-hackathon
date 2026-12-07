import json, sys, numpy as np
sys.path.insert(0, "/scratch/htc/skhawari/medtech_or/scripts")
from plyio import read_ply, write_ply
src, bj, out = sys.argv[1:4]
v = read_ply(src); J = json.load(open(bj)); B = J["bounds"]; mg = float(J.get("recommended_margin", 0.3))
xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64); op = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
zmax = B["z_max"] + mg
walls = (xyz[:, 0] < B["x_min"] - mg) | (xyz[:, 0] > B["x_max"] + mg) | (xyz[:, 1] < B["y_min"] - mg) | (xyz[:, 1] > B["y_max"] + mg) | (xyz[:, 2] > zmax)
below = xyz[:, 2] < -mg
inv = op < 0.005
for name, rm in {"no_below_floor_rule": walls | inv, "only_outside": walls | below, "only_invisible": inv, "only_below_floor": below}.items():
    write_ply("%s/%s.ply" % (out, name), v[~rm]); print(name, int(rm.sum()), "removed; opacity mass %.4f" % (op[rm].sum() / op.sum()))
