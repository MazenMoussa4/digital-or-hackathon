"""Publish the static release content (all latched, frame world):
  /scene_points        colored PointCloud2 (the surface cloud for surface-cloud releases)
  /scene_mesh          the release's surface mesh (Marker MESH_RESOURCE), if it has one
  /scene_voxels        solid voxel surface (Marker CUBE_LIST), only for releases without a mesh
  /scene_objects       segmented objects: labelled ones as colored boxes + names, the rest as grey wireframes
  /scene_measurements  delivered minimum distances (lines + values), PROVISIONAL like the delivery
    python3 scripts/ros/points_pub.py release/vN [--min-opacity 0.2] [--crop 4] [--voxel 0.05]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import Point
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from align import release_points  # noqa: E402

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
PALETTE = [(0.95, 0.25, 0.55), (0.25, 0.55, 0.95), (0.95, 0.65, 0.15), (0.3, 0.8, 0.45),
           (0.65, 0.4, 0.9), (0.15, 0.8, 0.85), (0.9, 0.85, 0.2), (0.6, 0.6, 0.6)]


def marker(header, ns, mid, mtype, rgba=(1, 1, 1, 1)):
    m = Marker(ns=ns, id=mid, type=mtype, action=Marker.ADD)
    m.header = header
    m.pose.orientation.w = 1.0
    m.color = ColorRGBA(r=float(rgba[0]), g=float(rgba[1]), b=float(rgba[2]), a=float(rgba[3]))
    return m


def box_edges(c, size, yaw_deg):
    """12 edges (24 points) of an upright box."""
    hx, hy, hz = np.asarray(size) / 2
    yaw = math.radians(yaw_deg)
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    xy = (np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]]) @ R.T) + c[:2]
    lo, hi = c[2] - hz, c[2] + hz
    pts = []
    for i in range(4):
        j = (i + 1) % 4
        pts += [(*xy[i], lo), (*xy[j], lo), (*xy[i], hi), (*xy[j], hi), (*xy[i], lo), (*xy[i], hi)]
    return [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in pts]


def objects_markers(objs, header):
    arr, wire = MarkerArray(), marker(header, "segments", 0, Marker.LINE_LIST, (0.7, 0.7, 0.7, 0.35))
    wire.scale.x = 0.01
    named = [o for o in objs if o["cls"] not in ("other_segment", "robot")]
    for k, o in enumerate(named):
        rgb = PALETTE[k % len(PALETTE)]
        b = marker(header, "objects", 2 * k, Marker.CUBE, (*rgb, 0.25))
        b.pose.position.x, b.pose.position.y, b.pose.position.z = o["center"]
        b.pose.orientation.z, b.pose.orientation.w = math.sin(math.radians(o["yaw_deg"]) / 2), math.cos(math.radians(o["yaw_deg"]) / 2)
        b.scale.x, b.scale.y, b.scale.z = o["size"]
        t = marker(header, "objects", 2 * k + 1, Marker.TEXT_VIEW_FACING, (*rgb, 1.0))
        t.pose.position.x, t.pose.position.y = o["center"][:2]
        t.pose.position.z = o["center"][2] + o["size"][2] / 2 + 0.15
        t.scale.z, t.text = 0.18, o["label"].replace("_", " ")
        arr.markers += [b, t]
    for o in objs:
        if o["cls"] == "other_segment":
            wire.points += box_edges(np.asarray(o["center"]), o["size"], o["yaw_deg"])
    arr.markers.append(wire)
    return arr


def measurement_markers(meas, header):
    arr = MarkerArray()
    lines = marker(header, "measured", 0, Marker.LINE_LIST, (1.0, 0.85, 0.1, 1.0))
    lines.scale.x = 0.015
    for k, d in enumerate(meas["distances"]):
        a, b = d["point_a"], d["point_b"]
        lines.points += [Point(x=a[0], y=a[1], z=a[2]), Point(x=b[0], y=b[1], z=b[2])]
        t = marker(header, "measured", k + 1, Marker.TEXT_VIEW_FACING, (1.0, 0.85, 0.1, 1.0))
        t.pose.position.x, t.pose.position.y, t.pose.position.z = ((np.asarray(a) + b) / 2 + [0, 0, 0.08]).tolist()
        t.scale.z = 0.1
        t.text = f"{d['object_a']} - {d['object_b']}: {d['min_distance_m']:.2f} m".replace("_", " ")
        arr.markers.append(t)
    arr.markers.append(lines)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("release", type=Path)
    ap.add_argument("--min-opacity", type=float, default=0.5)
    ap.add_argument("--crop", type=float, default=0, help="keep points within this radius (m) of origin; 0 = all")
    ap.add_argument("--voxel", type=float, default=0.05, help="cube size (m) for /scene_voxels")
    a, _ = ap.parse_known_args()  # ros2 launch appends --ros-args
    release = a.release.resolve()
    scene = json.loads((release / "scene.json").read_text())

    v = release_points(release, a.min_opacity)
    if a.crop and scene.get("points_kind") != "surface":  # surface clouds are already cropped to the room
        v = v[np.hypot(v["x"], v["y"]) < a.crop]
    rgb = (v["red"].astype(np.uint32) << 16) | (v["green"].astype(np.uint32) << 8) | v["blue"]
    cloud = np.zeros(len(v), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    cloud["x"], cloud["y"], cloud["z"], cloud["rgb"] = v["x"], v["y"], v["z"], rgb

    rclpy.init()
    node = rclpy.create_node("scene_points")
    log = node.get_logger()
    msg = PointCloud2(height=1, width=len(cloud), is_dense=True, is_bigendian=False, point_step=16,
                      row_step=16 * len(cloud), data=cloud.tobytes(),
                      # rgb packed into a FLOAT32 field: the PCL/RViz convention for RGB8 coloring
                      fields=[PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                              for i, n in enumerate(("x", "y", "z", "rgb"))])
    msg.header.frame_id = "world"
    msg.header.stamp = node.get_clock().now().to_msg()
    pubs = {}
    pub = lambda topic, typ, m: pubs.setdefault(topic, node.create_publisher(typ, topic, LATCHED)).publish(m)  # noqa: E731
    pub("/scene_points", PointCloud2, msg)
    log.info(f"/scene_points: {len(cloud)} points")

    if scene.get("mesh"):
        mk = marker(msg.header, "scene", 0, Marker.MESH_RESOURCE, (0, 0, 0, 0))  # colour 0 + embedded = vertex colours
        mk.scale.x = mk.scale.y = mk.scale.z = 1.0
        mk.mesh_resource = f"file://{release / scene['mesh']}"
        mk.mesh_use_embedded_materials = True
        pub("/scene_mesh", Marker, mk)
        log.info(f"/scene_mesh: {mk.mesh_resource}")
    else:
        # Solid look: one colored cube per occupied voxel (needs >= 2 points, drops lone floaters).
        xyz = np.c_[v["x"], v["y"], v["z"]]
        keys, inv, cnt = np.unique(np.floor(xyz / a.voxel).astype(np.int32), axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        col = np.zeros((len(keys), 3))
        np.add.at(col, inv, np.c_[v["red"], v["green"], v["blue"]] / 255.0)
        col /= cnt[:, None]
        keep = cnt >= 2
        mk = marker(msg.header, "scene", 0, Marker.CUBE_LIST)
        mk.scale.x = mk.scale.y = mk.scale.z = a.voxel
        mk.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in (keys[keep] + 0.5) * a.voxel]
        mk.colors = [ColorRGBA(r=float(r), g=float(g), b=float(b), a=1.0) for r, g, b in col[keep]]
        pub("/scene_voxels", Marker, mk)
        log.info(f"/scene_voxels: {keep.sum()} voxels of {a.voxel} m")

    objs = json.loads((release / scene["objects"]).read_text()) if scene.get("objects") else []
    if objs and "cls" in objs[0]:
        pub("/scene_objects", MarkerArray, objects_markers(objs, msg.header))
        log.info(f"/scene_objects: {len(objs)} objects")
    if scene.get("measurements"):
        pub("/scene_measurements", MarkerArray, measurement_markers(json.loads((release / scene["measurements"]).read_text()), msg.header))
        log.info("/scene_measurements published (PROVISIONAL distances from the delivery)")
    rclpy.spin(node)


if __name__ == "__main__":
    main()
