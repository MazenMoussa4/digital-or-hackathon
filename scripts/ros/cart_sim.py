"""Simulated cart for the ROS2 lane: drives from /cmd_vel and senses the splat like a 2D lidar.

    python3 scripts/ros/cart_sim.py release/vN [--base-frame base_link] [--scan-frame scan_link] [--scan-z 0.4]

Publishes (frame names follow Nav2 conventions; world = map frame, I0/I6):
  TF world->odom (identity, stands in for localization), odom->base (integrated /cmd_vel)
  /odom, /robot_pose (PoseStamped in world, for the web viewer)
  /scan: LaserScan from splat points in a +-5 cm slice at scan height (cart mid-height)
  /closest_surface: arrows (+ distance text) to the nearest surface along the cart's X and Y axes
  /object_distances: live 2D distance from the cart outline to the surface points of the operating table and of
                     the nearest other labelled object (releases with segmented objects, e.g. the expert delivery)
Subscribes /cmd_vel_teleop (keyboard/web, wins for 0.6 s after each message), /cmd_vel (Nav2 controller +
recovery behaviors) and /initialpose (RViz "2D Pose Estimate" teleports the cart).
Scan and markers carry the stamp of the TF they were computed from, so RViz never has to extrapolate.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped, TransformStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from align import release_points  # noqa: E402

N_BEAMS = 360
CMD_TIMEOUT = 0.6  # s without a command -> stop (teleop sends only while a key is held)
FOOTPRINT = (0.42, 0.32)  # half length/width (m): points inside are the cart itself, ignored by the scan


def yaw_quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def scan_ranges(slice_xy, x, y, yaw, max_range=10.0):
    """Min distance per 1-degree beam from (x, y, yaw) to slice points; inf where nothing is hit."""
    d = slice_xy - (x, y)
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    keep = ~((np.abs(lx) < FOOTPRINT[0]) & (np.abs(ly) < FOOTPRINT[1]))
    lx, ly = lx[keep], ly[keep]
    r = np.hypot(lx, ly)
    near = r < max_range
    beam = ((np.arctan2(ly[near], lx[near]) + math.pi) / (2 * math.pi) * N_BEAMS).astype(int) % N_BEAMS
    ranges = np.full(N_BEAMS, np.inf)
    np.minimum.at(ranges, beam, r[near])
    return ranges  # beam i points at angle -pi + i * 2pi/N


def closest_along_axes(ranges, cone_deg=3):
    """(signed distance along X, signed distance along Y) to the nearest hit within +-cone of each axis."""
    def nearest(angle_deg):
        i = int(round((math.radians(angle_deg) + math.pi) / (2 * math.pi) * N_BEAMS))
        return min(ranges[(i + k) % N_BEAMS] for k in range(-cone_deg, cone_deg + 1))
    fx, bx, ly, ry = nearest(0), nearest(180), nearest(90), nearest(-90)
    return (fx if fx <= bx else -bx), (ly if ly <= ry else -ry)


def outline_points(corners, step=0.02):
    """Points every `step` m along a closed polygon."""
    out = []
    for a, b in zip(corners, np.roll(corners, -1, 0)):
        k = max(2, int(np.linalg.norm(b - a) / step))
        out.append(a + (b - a) * np.linspace(0, 1, k, endpoint=False)[:, None])
    return np.vstack(out)


def cart_outline(x, y, yaw):
    hx, hy = FOOTPRINT
    c, s = math.cos(yaw), math.sin(yaw)
    corners = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]]) @ np.array([[c, s], [-s, c]]) + (x, y)
    return outline_points(corners)


def outline_distance(a, b):
    """(min distance, closest point on a, closest point on b) between two sampled outlines.
    ponytail: outline sampling, 0 only when outlines cross; a cart fully inside a box would read > 0."""
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return float(d[i, j]), a[i], b[j]


def labelled_objects(release, scene, pts, overhead=1.2):
    """[(label, xy points)] of labelled floor objects (not the robot): the release cloud's points inside each
    object's upright box, z 0.05 m up to its top, on a 2 cm grid. Objects starting above `overhead` m are skipped
    (surgical lights: the cart passes under them)."""
    if not scene.get("objects") or not (release / scene["objects"]).exists():
        return []
    xyz = np.c_[pts["x"], pts["y"], pts["z"]].astype(np.float64)
    out = []
    for o in json.loads((release / scene["objects"]).read_text()):
        if o.get("cls") in (None, "other_segment", "robot") or "yaw_deg" not in o:
            continue
        c, size = np.asarray(o["center"]), np.asarray(o["size"])
        if c[2] - size[2] / 2 > overhead:
            continue
        yaw = math.radians(o["yaw_deg"])
        d = xyz[:, :2] - c[:2]
        lx, ly = d[:, 0] * math.cos(yaw) + d[:, 1] * math.sin(yaw), -d[:, 0] * math.sin(yaw) + d[:, 1] * math.cos(yaw)
        inside = (np.abs(lx) < size[0] / 2) & (np.abs(ly) < size[1] / 2) & (xyz[:, 2] > 0.05) & (xyz[:, 2] < c[2] + size[2] / 2)
        if inside.sum() >= 20:
            out.append((o["label"], np.unique(np.round(xyz[inside, :2] / 0.02), axis=0) * 0.02))
    return out


class CartSim:
    def __init__(self, a):
        release = a.release
        scene = json.loads((release / "scene.json").read_text())
        self.x, self.y, _ = scene["robot"]["position"]
        self.yaw = math.radians(scene["robot"]["yaw_deg"])
        self.base, self.scan_frame = a.base_frame, a.scan_frame

        pts = release_points(release, a.min_opacity)
        band = np.abs(pts["z"] - a.scan_z) < 0.05
        self.slice = np.c_[pts["x"][band], pts["y"][band]].astype(np.float64)

        self.node = n = rclpy.create_node("cart_sim")
        n.get_logger().info(f"scan slice at z={a.scan_z} m: {len(self.slice)} splat points")
        self.tf = TransformBroadcaster(n)
        self.stamp = n.get_clock().now().to_msg()
        StaticTransformBroadcaster(n).sendTransform(self.tf_msg("world", "odom", 0.0, 0.0, 0.0))
        self.odom_pub = n.create_publisher(Odometry, "/odom", 10)
        self.pose_pub = n.create_publisher(PoseStamped, "/robot_pose", 10)
        self.scan_pub = n.create_publisher(LaserScan, "/scan", 10)
        self.mk_pub = n.create_publisher(MarkerArray, "/closest_surface", 10)
        self.objects = labelled_objects(release, scene, pts)
        self.od_pub = n.create_publisher(MarkerArray, "/object_distances", 10)
        if self.objects:
            n.get_logger().info(f"live distances to: {', '.join(lb for lb, _ in self.objects)}")
        self.cmds = {}  # topic -> (Twist, receive time); first fresh one wins, so teleop overrides Nav2
        for topic in ("/cmd_vel_teleop", "/cmd_vel"):
            self.cmds[topic] = (Twist(), -math.inf)
            n.create_subscription(Twist, topic, lambda m, t=topic: self.cmds.__setitem__(t, (m, time.monotonic())), 10)
        n.create_subscription(PoseWithCovarianceStamped, "/initialpose", self.on_initialpose, 10)
        self.last = time.monotonic()
        n.create_timer(0.05, self.step)
        n.create_timer(0.1, self.sense)

    def tf_msg(self, parent, child, x, y, yaw):
        t = TransformStamped()
        t.header.stamp = self.stamp
        t.header.frame_id, t.child_frame_id = parent, child
        t.transform.translation.x, t.transform.translation.y = float(x), float(y)
        q = yaw_quat(yaw)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q
        return t

    def on_initialpose(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.x, self.y = p.x, p.y
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def step(self):
        now = time.monotonic()
        dt, self.last = now - self.last, now
        c = next((m for m, t in self.cmds.values() if now - t < CMD_TIMEOUT), Twist())
        vx, vy, wz = c.linear.x, c.linear.y, c.angular.z
        # ponytail: perfect odometry, no collision physics; Nav2's costmaps keep it off obstacles
        self.x += (vx * math.cos(self.yaw) - vy * math.sin(self.yaw)) * dt
        self.y += (vx * math.sin(self.yaw) + vy * math.cos(self.yaw)) * dt
        self.yaw = math.atan2(math.sin(self.yaw + wz * dt), math.cos(self.yaw + wz * dt))

        self.stamp = stamp = self.node.get_clock().now().to_msg()  # one stamp for TF, odom, scan, markers
        self.tf.sendTransform(self.tf_msg("odom", self.base, self.x, self.y, self.yaw))
        q = yaw_quat(self.yaw)
        od = Odometry()
        od.header.stamp, od.header.frame_id, od.child_frame_id = stamp, "odom", self.base
        od.pose.pose.position.x, od.pose.pose.position.y = self.x, self.y
        o = od.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.angular.z = vx, vy, wz
        self.odom_pub.publish(od)
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id, ps.pose = stamp, "world", od.pose.pose
        self.pose_pub.publish(ps)

    def sense(self):
        ranges = scan_ranges(self.slice, self.x, self.y, self.yaw)
        stamp = self.stamp  # pose (x, y, yaw) is exactly the one step() sent as TF with this stamp
        s = LaserScan()
        s.header.stamp, s.header.frame_id = stamp, self.scan_frame
        s.angle_min, s.angle_increment = -math.pi, 2 * math.pi / N_BEAMS
        s.angle_max = s.angle_min + (N_BEAMS - 1) * s.angle_increment
        s.scan_time, s.range_min, s.range_max = 0.1, 0.05, 10.0
        s.ranges = [float(r) for r in ranges]
        self.scan_pub.publish(s)

        arr = MarkerArray()
        for i, (d, axis, rgb) in enumerate(zip(closest_along_axes(ranges), "XY", ((1.0, 0.2, 0.2), (0.2, 1.0, 0.2)))):
            arrow = Marker(ns="closest", id=2 * i, type=Marker.ARROW)
            text = Marker(ns="closest", id=2 * i + 1, type=Marker.TEXT_VIEW_FACING)
            for m in (arrow, text):
                m.header.stamp, m.header.frame_id = stamp, self.scan_frame
                m.action = Marker.DELETE if math.isinf(d) else Marker.ADD
                m.color = ColorRGBA(r=rgb[0], g=rgb[1], b=rgb[2], a=1.0)
                m.pose.orientation.w = 1.0
            if not math.isinf(d):
                end = Point(x=d if axis == "X" else 0.0, y=d if axis == "Y" else 0.0)
                arrow.points = [Point(), end]
                arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.03, 0.08, 0.12
                text.pose.position.x, text.pose.position.y, text.pose.position.z = end.x / 2, end.y / 2, 0.15
                text.scale.z = 0.15
                text.text = f"{axis} {abs(d):.2f} m"
            arr.markers += [arrow, text]
        self.mk_pub.publish(arr)
        if self.objects:
            self.od_pub.publish(self.distance_markers(stamp))

    def distance_markers(self, stamp):
        cart = cart_outline(self.x, self.y, self.yaw)
        c, s_ = math.cos(self.yaw), math.sin(self.yaw)
        found = []
        for lb, pts in self.objects:
            d = pts - (self.x, self.y)
            inside = (np.abs(d[:, 0] * c + d[:, 1] * s_) < FOOTPRINT[0]) & (np.abs(-d[:, 0] * s_ + d[:, 1] * c) < FOOTPRINT[1])
            found.append((lb, 0.0, pts[inside][0], pts[inside][0]) if inside.any() else (lb,) + outline_distance(cart, pts))
        table = [f for f in found if "table" in f[0]]
        rest = sorted((f for f in found if "table" not in f[0]), key=lambda f: f[1])
        arr = MarkerArray()
        for i, ((lb, d, pa, pb), rgb) in enumerate(zip(table[:1] + rest[:1], ((0.2, 0.85, 1.0), (1.0, 0.55, 0.15)))):
            line = Marker(ns="object_distance", id=2 * i, type=Marker.LINE_LIST, action=Marker.ADD)
            text = Marker(ns="object_distance", id=2 * i + 1, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            for m in (line, text):
                m.header.stamp, m.header.frame_id = stamp, "world"
                m.color = ColorRGBA(r=rgb[0], g=rgb[1], b=rgb[2], a=1.0)
                m.pose.orientation.w = 1.0
            line.scale.x = 0.025
            line.points = [Point(x=float(pa[0]), y=float(pa[1]), z=0.4), Point(x=float(pb[0]), y=float(pb[1]), z=0.4)]
            text.pose.position.x, text.pose.position.y, text.pose.position.z = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, 0.6
            text.scale.z = 0.14
            text.text = f"{lb.replace('_', ' ')} {d:.2f} m"
            arr.markers += [line, text]
        return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("release", type=Path)
    ap.add_argument("--base-frame", default="base_link")
    ap.add_argument("--scan-frame", default="scan_link")
    ap.add_argument("--scan-z", type=float, default=0.4, help="scan height above floor (m): cart mid-height")
    ap.add_argument("--min-opacity", type=float, default=0.15)
    a, _ = ap.parse_known_args()
    rclpy.init()
    sim = CartSim(a)
    rclpy.spin(sim.node)


if __name__ == "__main__":
    main()
