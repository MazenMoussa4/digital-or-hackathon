#!/usr/bin/env python
"""Correct the focal-length priors in the COLMAP database before mapping (the features and matches are not touched).
- Samsung 1080p video: the pilot model (540 frames, 0.74 px) refined f to 1642 px; the first guess of 1350 px was 22 % off.
- iPhone video cameras and the EXIF-less ultra-wide JPGs: mark the focal length as "no prior" so the mappers estimate it.
- Photo cameras keep their EXIF-based priors."""
import sqlite3, sys
import numpy as np
db = sqlite3.connect(sys.argv[1], timeout=600)
names = {cid: db.execute("select name from images where camera_id=? limit 1", (cid,)).fetchone()[0].split("/")[0] for (cid,) in db.execute("select camera_id from cameras")}
for cid, g in sorted(names.items()):
    params, prior = db.execute("select params, prior_focal_length from cameras where camera_id=?", (cid,)).fetchone()
    p = np.frombuffer(params, np.float64).copy(); old = p.copy()
    if g.startswith("sam_v_"): p[0] = p[1] = 1642.0; prior = 1
    elif g.startswith(("ip14_v_", "ip18_v_")) or g == "unk_p_uw": prior = 0
    db.execute("update cameras set params=?, prior_focal_length=? where camera_id=?", (p.tobytes(), prior, cid))
    print("%-14s camera %2d f %7.1f -> %7.1f prior_focal_length=%d" % (g, cid, old[0], p[0], prior))
db.commit(); db.close()
