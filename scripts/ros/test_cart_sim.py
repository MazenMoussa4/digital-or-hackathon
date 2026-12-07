"""Self-check for the simulated lidar + closest-surface arrows (run in WSL with ROS sourced):
    python3 scripts/ros/test_cart_sim.py
"""
import math

import numpy as np

from cart_sim import cart_outline, closest_along_axes, outline_distance, outline_points, scan_ranges

# 4 x 4 m box room centered on the origin, wall points every 1 cm
t = np.arange(-2, 2, 0.01)
room = np.r_[np.c_[t, np.full_like(t, 2)], np.c_[t, np.full_like(t, -2)],
             np.c_[np.full_like(t, 2), t], np.c_[np.full_like(t, -2), t]]

# cart at (1, 0) facing +x: wall ahead at 1 m, side walls at 2 m
x, y = closest_along_axes(scan_ranges(room, 1.0, 0.0, 0.0))
assert abs(x - 1.0) < 0.02 and abs(abs(y) - 2.0) < 0.02, (x, y)

# same spot facing +y: cart X points at the y=2 wall (2 m); cart -Y points at world +x wall (1 m)
x, y = closest_along_axes(scan_ranges(room, 1.0, 0.0, math.pi / 2))
assert abs(x - 2.0) < 0.02 and abs(y + 1.0) < 0.02, (x, y)

# points inside the cart footprint are ignored (no self-hits)
r = scan_ranges(np.array([[0.1, 0.1], [3.0, 0.0]]), 0.0, 0.0, 0.0)
assert abs(np.nanmin(r) - 3.0) < 1e-6, np.nanmin(r)
# live object distance: cart (0.84 x 0.64 footprint) at origin, 1 x 1 box whose near face is at x = 1.42 -> 1.0 m
box = outline_points(np.array([[1.42, -0.5], [2.42, -0.5], [2.42, 0.5], [1.42, 0.5]]))
d, pa, pb = outline_distance(cart_outline(0.0, 0.0, 0.0), box)
assert abs(d - 1.0) < 0.02 and pa[0] > 0.4 and pb[0] < 1.43, (d, pa, pb)
print("ok")
