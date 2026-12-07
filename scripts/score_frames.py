#!/usr/bin/env python
"""Score EVERY frame of one video (sharpness, re-blur ratio, brightness; optical flow at ~6 Hz).
Frame index n = decode order with -fps_mode passthrough, identical to the index used at extraction."""
import csv, json, subprocess, sys
import cv2, numpy as np
from common import SRC, W, FF, VIDEOS
g = sys.argv[1]
path = SRC + "/" + VIDEOS[g][0]
s = json.loads(subprocess.check_output([FF + "/ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
    "stream=width,height,avg_frame_rate,nb_frames:stream_side_data=rotation", "-of", "json", path]))["streams"][0]
rot = next((int(sd["rotation"]) for sd in s.get("side_data_list", []) if "rotation" in sd), 0)
w, h = int(s["width"]), int(s["height"])
if abs(rot) in (90, 270): w, h = h, w
a, b = s["avg_frame_rate"].split("/"); fps = float(a) / float(b)
f = 0.5 if max(w, h) > 1920 else 1.0
aw, ah = int(w * f), int(h * f)
k = max(1, int(round(fps / 6.0)))
proc = subprocess.Popen([FF + "/ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-vf", "scale=%d:%d:flags=area" % (aw, ah),
                         "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE, bufsize=aw * ah)
rows, prev, n = [], None, 0
bh, bw = ah // 8, aw // 8
while True:
    buf = proc.stdout.read(aw * ah)
    if len(buf) < aw * ah: break
    gray = np.frombuffer(buf, np.uint8).reshape(ah, aw)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    blocks = [lap[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw].var() for r in range(8) for c in range(8)]
    reb = cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.5), cv2.CV_32F)
    # edge-weighted re-blur ratio: computed on the 10 most textured blocks only (ignores blank walls / sensor noise)
    top = np.argsort(blocks)[-10:]
    rb = [reb[(i // 8) * bh:(i // 8 + 1) * bh, (i % 8) * bw:(i % 8 + 1) * bw].var() for i in top]
    ratio = float(np.sum([blocks[i] for i in top]) / max(np.sum(rb), 1e-6))
    fl50 = fl90 = ""
    if n % k == 0:
        small = cv2.resize(gray, (aw // 4, ah // 4), interpolation=cv2.INTER_AREA)
        if prev is not None:
            mag = np.linalg.norm(cv2.calcOpticalFlowFarneback(prev, small, None, 0.5, 4, 21, 3, 5, 1.1, 0), axis=2)
            sc = 4.0 / f * fps / k                                   # -> native px per second
            fl50, fl90 = round(float(np.median(mag)) * sc, 1), round(float(np.percentile(mag, 90)) * sc, 1)
        prev = small
    rows.append((n, round(float(lap.var()), 2), round(float(np.percentile(blocks, 90)), 2), round(ratio, 3),
                 round(float(np.mean(np.array(blocks) < 4.0)), 3), round(float(gray.mean()), 1), fl50, fl90))
    n += 1
proc.wait()
with open("%s/work/scores/%s.csv" % (W, g), "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["n", "lapvar", "blk_p90", "reblur", "low_tex", "luma", "flow_med", "flow_p90"]); wr.writerows(rows)
json.dump(dict(group=g, path=path, w=w, h=h, rot=rot, fps=fps, nb_frames=int(s["nb_frames"]), decoded=n, flow_stride=k),
          open("%s/work/scores/%s.json" % (W, g), "w"))
print(g, "decoded", n, "container says", s["nb_frames"], flush=True)
