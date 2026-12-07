"""Self-check: floor + table box -> table cells occupied, floor free, PGM orientation right.
    py scripts/tools/test_make_map.py
"""
import tempfile
from pathlib import Path

import numpy as np

from make_map import FREE, OCCUPIED, UNKNOWN, occupancy, write_map

x, y = np.meshgrid(np.arange(-2, 2, 0.02), np.arange(-1, 3, 0.02))  # floor, y from -1 to 3
floor = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
table = np.random.default_rng(0).uniform([0.5, 1.5, 0.2], [1.0, 2.0, 0.9], (2000, 3))  # box at +x,+y
g, origin = occupancy(np.r_[floor, table], res=0.05)


def cell(px, py):
    return g[int((py - origin[1]) / 0.05), int((px - origin[0]) / 0.05)]


assert cell(0.75, 1.75) == OCCUPIED, "table not occupied"
assert cell(-1.0, 0.0) == FREE, "floor not free"
assert cell(-1.0, 2.0) == FREE
assert (g == UNKNOWN).sum() == 0, "fully seen floor should leave nothing unknown"

with tempfile.TemporaryDirectory() as d:
    write_map(Path(d), g, origin, 0.05)
    raw = Path(d, "map.pgm").read_bytes()
    w, h = map(int, raw.split(b"\n")[1].split())
    img = np.frombuffer(raw[-w * h:], np.uint8).reshape(h, w)
    # table is at high y, so it must be in the TOP half of the image (map_server convention)
    rows = np.where((img == OCCUPIED).any(1))[0]
    assert rows.max() < h / 2, "PGM is upside down"
    assert "origin: [" in Path(d, "map.yaml").read_text()
print("ok")
