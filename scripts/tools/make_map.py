"""release/vN/points.ply -> ros_out/map.pgm + map.yaml (I6, standard Nav2 map_server format).

Map frame = world frame (I0). Cells with enough points in the obstacle height slice are occupied,
cells where floor was seen are free, everything else is unknown.

    py scripts/tools/make_map.py release/v1 ros_out --crop 4
"""
import argparse
import json
from pathlib import Path

import numpy as np

from align import release_points, points_ply, read_ply, xyz_of

FREE, UNKNOWN, OCCUPIED = 254, 205, 0  # map_server trinary values


def occupancy(p, res=0.05, zmin=0.1, zmax=1.8, floor_tol=0.05, min_pts=2):
    """Returns (grid uint8 [rows, cols], origin_xy). Row 0 = lowest y (flip before writing PGM)."""
    lo = np.floor(p[:, :2].min(0) / res) * res
    ij = np.floor((p[:, :2] - lo) / res).astype(int)
    shape = tuple(ij.max(0)[::-1] + 1)  # rows = y, cols = x

    def count(mask):
        c = np.zeros(shape, int)
        np.add.at(c, (ij[mask, 1], ij[mask, 0]), 1)
        return c

    occ = count((p[:, 2] > zmin) & (p[:, 2] < zmax)) >= min_pts  # ponytail: tune min_pts if floaters show up
    seen = count(np.abs(p[:, 2]) < floor_tol) > 0
    # sparse splat floors leave 1-cell holes; grow seen floor by one cell
    free = seen.copy()
    free[1:] |= seen[:-1]; free[:-1] |= seen[1:]; free[:, 1:] |= seen[:, :-1]; free[:, :-1] |= seen[:, 1:]
    g = np.full(shape, UNKNOWN, np.uint8)
    g[free] = FREE
    g[occ] = OCCUPIED
    return g, lo


def write_map(out, g, origin, res):
    out.mkdir(parents=True, exist_ok=True)
    rows, cols = g.shape
    with open(out / "map.pgm", "wb") as f:
        f.write(f"P5\n{cols} {rows}\n255\n".encode("ascii"))
        f.write(np.flipud(g).tobytes())  # PGM row 0 is the top = max y
    (out / "map.yaml").write_text(
        "image: map.pgm\nmode: trinary\n"
        f"resolution: {res}\norigin: [{origin[0]:.3f}, {origin[1]:.3f}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release", type=Path)
    ap.add_argument("out", type=Path, nargs="?", default=Path("ros_out"))
    ap.add_argument("--res", type=float, default=0.05, help="meters per cell")
    ap.add_argument("--zmin", type=float, default=0.1, help="obstacle slice bottom (m above floor)")
    ap.add_argument("--zmax", type=float, default=1.8, help="obstacle slice top; above this the robot fits under")
    ap.add_argument("--crop", type=float, help="keep only points within this radius (m) of the origin")
    ap.add_argument("--min-pts", type=int, default=2, help="points per cell to call it occupied")
    ap.add_argument("--min-opacity", type=float, default=0.5,
                    help="below 0.5 reads scene.ply for more points (faint white walls show up)")
    ap.add_argument("--assume-free", action="store_true",
                    help="unknown cells become free (splat floors are often too faint to be 'seen')")
    a = ap.parse_args(argv)

    p = xyz_of(release_points(a.release, a.min_opacity))
    if a.crop:
        p = p[np.linalg.norm(p[:, :2], axis=1) < a.crop]
    g, origin = occupancy(p, a.res, a.zmin, a.zmax, min_pts=a.min_pts)
    if a.assume_free:
        g[g == UNKNOWN] = FREE
    write_map(a.out, g, origin, a.res)
    n = g.size
    print(f"wrote {a.out}/map.pgm {g.shape[1]}x{g.shape[0]} @ {a.res} m, origin {origin.round(2).tolist()}: "
          f"{(g == OCCUPIED).sum() / n:.0%} occupied, {(g == FREE).sum() / n:.0%} free, "
          f"{(g == UNKNOWN).sum() / n:.0%} unknown")


if __name__ == "__main__":
    main()
