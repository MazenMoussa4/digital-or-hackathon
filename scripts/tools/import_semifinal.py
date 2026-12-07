"""Turn the expert delivery (data/raw/or_demo_semifinal: metric, z up, floor z = 0) into an I5 release in the I0 frame.

    py scripts/tools/import_semifinal.py data/raw/or_demo_semifinal release/v_semi2 --robot assets/kuka_cart         --ref operating_table wall_x_max 3.10

--ref A B METRES rescales the whole delivery so that its delivered min distance A-B becomes METRES (a ground-truth
measurement on site). Without it the delivery's own scale (table length 2.525 m) is kept.

I0 frame: origin on the floor under the tabletop centre, X along the table towards the head end (poster stand).
A rigid move, plus an optional uniform rescale about the floor origin (--ref); floor stays z = 0.

Writes the usual release files plus:
  points.ply        fused 2DGS surface cloud (clean, metric): drives the Nav2 map, the simulated lidar, /scene_points
  mesh.ply          fused surface mesh (vertex colours), for RViz
  objects.json      the 135 segmented objects (labelled ones have names): centre, size, yaw, footprint
  measurements.json walls + the delivered minimum distances (PROVISIONAL)
The real robot is cut out of the splat, cloud and mesh: our URDF cart stands in its place and can drive away
without leaving a ghost behind.
"""
import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import apply, read_ply, rot_z, write_ply, xyz_of  # noqa: E402

CUT_MARGIN = 0.06  # m around the real robot's box (xy) when removing its ghost


def read_mesh(path):
    """Binary PLY with a vertex element and an all-triangle face element (uchar count + 3 uint)."""
    from align import PLY_TYPES
    with open(path, "rb") as f:
        assert f.readline().strip() == b"ply"
        elems, cur = [], None
        while (line := f.readline().decode("ascii").strip()) != "end_header":
            w = line.split()
            if w[0] == "element":
                cur = [w[1], int(w[2]), []]
                elems.append(cur)
            elif w[0] == "property" and w[1] != "list":
                cur[2].append((w[2], "<" + PLY_TYPES[w[1]]))
        (_, nv, vprops), (_, nf, _) = elems
        v = np.fromfile(f, np.dtype(vprops), nv)
        faces = np.fromfile(f, np.dtype([("n", "u1"), ("i", "<u4", 3)]), nf)
    assert (faces["n"] == 3).all(), "only triangle meshes"
    return v, faces["i"]


def write_mesh(path, xyz, rgb, tri):
    head = ("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            f"element face {len(tri)}\nproperty list uchar uint vertex_indices\nend_header\n")
    vert = np.zeros(len(xyz), [("p", "<f4", 3), ("c", "u1", 3)])
    vert["p"], vert["c"] = xyz, rgb
    face = np.zeros(len(tri), [("n", "u1"), ("i", "<u4", 3)])
    face["n"], face["i"] = 3, tri
    with open(path, "wb") as f:
        f.write(head.encode())
        vert.tofile(f)
        face.tofile(f)


def in_box(p, box, margin=0.0):
    """Points inside an upright box {centre, size, yaw_deg} (xy grown by margin)."""
    c, s = np.asarray(box["centre"]), np.asarray(box["size"])
    yaw = np.radians(box["yaw_deg"])
    d = p[:, :2] - c[:2]
    lx = d[:, 0] * np.cos(yaw) + d[:, 1] * np.sin(yaw)
    ly = -d[:, 0] * np.sin(yaw) + d[:, 1] * np.cos(yaw)
    return ((np.abs(lx) < s[0] / 2 + margin) & (np.abs(ly) < s[1] / 2 + margin)
            & (p[:, 2] > 0.03) & (p[:, 2] < c[2] + s[2] / 2 + 0.03))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="or_demo_semifinal folder")
    ap.add_argument("out", type=Path, help="release/vN (must not exist)")
    ap.add_argument("--robot", type=Path, required=True, help="folder with robot.urdf (+ meshes/)")
    ap.add_argument("--ref", nargs=3, metavar=("A", "B", "METRES"), help="measured A-B distance: rescale to match")
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit(f"{a.out} exists: releases are never overwritten, pick a new name")

    scale = json.loads((a.src / "metric_scale.json").read_text())
    delivered = json.loads((a.src / "objects.json").read_text())
    objs = delivered["objects"]
    k, status = 1.0, delivered["status"]
    if a.ref:
        d = next(d for d in delivered["distances"] if {d["object_a"], d["object_b"]} == set(a.ref[:2]))
        k = float(a.ref[2]) / d["min_distance_m"]
        status = (f"rescaled x{k:.4f} so that {a.ref[0]}-{a.ref[1]} = {a.ref[2]} m (measured on site; delivered "
                  f"{d['min_distance_m']} m from the 2.525 m table-length scale)")
        print(status)

    # I0 from the measured tabletop ends (given in model units, x scale -> metres)
    ends = np.array([scale["tabletop_axis"]["end0_xy"], scale["tabletop_axis"]["end1_xy"]]) * scale["scale_factor"]
    c0 = np.r_[ends.mean(0), 0.0]
    theta = np.arctan2(*(ends[1] - ends[0])[::-1])
    R = rot_z(-theta)
    t = -R @ c0
    to_world = lambda p: (np.asarray(p, float) @ R.T + t) * k  # noqa: E731
    yaw_world = lambda deg: (deg - np.degrees(theta) + 180) % 360 - 180  # noqa: E731

    robot = next(o for o in objs if o["cls"] == "robot")
    box = robot["upright_box_m"]

    a.out.mkdir(parents=True)
    # splat: cut the real robot, move to I0 (f_rest zeroed by apply: SH rotation not implemented)
    g = read_ply(a.src / "room_gaussians.ply")
    keep = ~in_box(xyz_of(g), box, CUT_MARGIN)
    g = apply(g[keep], R, t, k)
    write_ply(a.out / "scene.ply", g)
    shutil.copy(a.out / "scene.ply", a.out / "scene_web.ply")

    # surface cloud -> points.ply (float32 xyz + rgb, the format points_pub/make_map/cart_sim read)
    c = read_ply(a.src / "room_pointcloud.ply")
    p = xyz_of(c)
    keep = ~in_box(p, box, CUT_MARGIN)
    pts = np.zeros(keep.sum(), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    pts["x"], pts["y"], pts["z"] = to_world(p[keep]).T
    for ch in ("red", "green", "blue"):
        pts[ch] = c[ch][keep]
    write_ply(a.out / "points.ply", pts)

    # mesh: drop triangles touching the robot box
    mv, tri = read_mesh(a.src / "room_mesh.ply")
    mp = xyz_of(mv)
    gone = in_box(mp, box, CUT_MARGIN)
    tri = tri[~gone[tri].any(1)]
    write_mesh(a.out / "mesh.ply", to_world(mp), np.c_[mv["red"], mv["green"], mv["blue"]], tri)

    # objects in I0
    out_objs = []
    for o in objs:
        b = o["upright_box_m"]
        out_objs.append({
            "id": o["id"], "label": o["name"], "cls": o["cls"], "zone": o["zone"],
            "center": to_world(b["centre"]).round(3).tolist(), "size": (np.asarray(b["size"]) * k).round(3).tolist(),
            "yaw_deg": round(float(yaw_world(b["yaw_deg"])), 1),
            "footprint": to_world(np.c_[o["footprint_corners_m"], np.zeros(4)])[:, :2].round(3).tolist(),
            "points": o["points"], "identification": o["identification"], "note": o.get("note", ""),
        })
    (a.out / "objects.json").write_text(json.dumps(out_objs, indent=1))

    walls = {}
    for name, w in delivered["walls"].items():
        n = np.asarray(w["normal"], float)
        walls[name] = {"normal": (R @ n).round(4).tolist(), "offset_m": round(float(w["offset_m"] - n @ c0) * k, 3),
                    "source": w["source"]}
    dists = [{**{f: d[f] for f in ("object_a", "object_b", "method")}, "min_distance_m": round(d["min_distance_m"] * k, 3),
              "point_a": to_world(d["point_a_m"]).round(3).tolist(), "point_b": to_world(d["point_b_m"]).round(3).tolist()}
             for d in delivered["distances"]]
    (a.out / "measurements.json").write_text(json.dumps(
        {"status": status, "scale": delivered["scale"], "rescale": k, "walls": walls, "distances": dists}, indent=1))

    # robot: our cart where the real one stands. Its box yaw has a 180 deg ambiguity; the point mass (arm)
    # sits off-centre towards the front, and our arm is mounted forward too, so face that way.
    yaw = np.radians(box["yaw_deg"])
    fwd = np.array([np.cos(yaw), np.sin(yaw)])
    if (np.asarray(robot["centroid_m"][:2]) - box["centre"][:2]) @ fwd < 0:
        yaw += np.pi
    shutil.copytree(a.robot, a.out / "robot", ignore=shutil.ignore_patterns("*.md"))
    urdf = ET.parse(a.out / "robot" / "robot.urdf").getroot()
    joints = {j.get("name"): 0.0 for j in urdf.iter("joint") if j.get("type") in ("revolute", "continuous", "prismatic")}

    w = xyz_of(read_ply(a.out / "points.ply"))
    scene = {
        "version": 1, "units": "meters", "up_axis": "z",
        "splat": "scene_web.ply", "points": "points.ply", "points_kind": "surface", "mesh": "mesh.ply",
        "objects": "objects.json", "measurements": "measurements.json", "floor_z": 0.0,
        "bounds": {"min": np.percentile(w, 0.5, 0).round(2).tolist(), "max": np.percentile(w, 99.5, 0).round(2).tolist()},
        "robot": {"urdf": "robot/robot.urdf", "position": to_world(np.r_[box["centre"][:2], 0.0]).round(3).tolist(),
                  "yaw_deg": round(float(yaw_world(np.degrees(yaw))), 1), "joints": joints},
        "align": {"source": "or_demo_semifinal (expert delivery, " + scale["date"] + ")",
                  "frame": "I0: origin on the floor under the tabletop centre, X along the table towards the head end",
                  "R": R.round(6).tolist(), "t": t.round(4).tolist(), "scale": round(scale["scale_factor"] * k, 5),
                  "scale_status": status,
                  "removed": "real robot (its splat/cloud/mesh points) - the URDF cart replaces it"},
    }
    (a.out / "scene.json").write_text(json.dumps(scene, indent=2))
    print(f"wrote {a.out}: {len(g):,} gaussians, {len(pts):,} surface points, {len(tri):,} triangles, "
          f"{len(out_objs)} objects; robot at {scene['robot']['position'][:2]} yaw {scene['robot']['yaw_deg']}")


if __name__ == "__main__":
    main()
