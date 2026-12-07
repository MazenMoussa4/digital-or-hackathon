"""Self-check: mock room in a known raw frame -> align -> must land back in the world frame.
    py scripts/tools/test_align.py
"""
import numpy as np

from align import apply, find_table, points_ply, read_ply, solve, transform_objects, write_ply, xyz_of
from make_mock import S_RAW, to_raw, world_scene

world = world_scene(np.random.default_rng(0))
raw, objs = to_raw(world)
R, t, s, info = solve(raw, find_table(objs), table_length=2.0)
out = apply(raw, R, t, s)
print(info)

assert abs(s * S_RAW - 1) < 0.03, f"scale off: {s * S_RAW}"
w, a = xyz_of(world), xyz_of(out)
# table long axis has a 180 deg ambiguity, so accept x,y both flipped
err = min(np.median(np.linalg.norm(a - w * f, axis=1)) for f in ([1, 1, 1], [-1, -1, 1]))
assert err < 0.03, f"positions off by {err:.3f} m"
q = np.stack([out[f"rot_{i}"] for i in range(4)], 1)
assert np.abs(q[:, 1:3]).max() < 0.01, "gaussian rotations not back to a pure yaw"
assert np.allclose(out["scale_0"], np.log(0.02), atol=0.03), "log-scales off"
assert (out["f_rest_0"] == 0).all()

o = transform_objects(objs, R, t, s, info)
assert np.allclose(o[0]["center"], [0, 0, 0.45], atol=0.05) and np.allclose(o[0]["size"], [2, 0.6, 0.9], atol=0.05), o[0]
assert np.allclose(np.abs(o[1]["center"][:2]), [0.3, 0.5], atol=0.05) and abs(o[1]["center"][2] - 2.1) < 0.05, o[1]

# camera-height scale: fake cameras circling at 1.57 m in the world, seen in the raw frame
from make_mock import R_RAW, T_RAW
ang = np.linspace(0, 2 * np.pi, 20, endpoint=False)
cw = np.c_[2.5 * np.cos(ang), 2.5 * np.sin(ang), np.full(20, 1.57)]
cams = (S_RAW * cw @ R_RAW.T + T_RAW, np.tile(R_RAW @ [0, 0, 1], (20, 1)))
_, _, s2, info2 = solve(raw, cams=cams, camera_height=1.57)
assert abs(s2 * S_RAW - 1) < 0.03, f"camera-height scale off: {s2 * S_RAW} {info2}"

pts = points_ply(out)
assert len(pts) == len(out) - 300, "transparent floaters should be dropped from points.ply"

import tempfile, os
with tempfile.TemporaryDirectory() as d:
    write_ply(os.path.join(d, "p.ply"), out)
    assert (read_ply(os.path.join(d, "p.ply")) == out).all(), "PLY round-trip failed"
print("ok")
