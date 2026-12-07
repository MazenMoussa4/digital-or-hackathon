#!/usr/bin/env python
"""Extract the selected keyframes of one clip at native resolution as upright 8-bit sRGB PNG.
iPhone clips: BT.709 SDR -> RGB. Samsung clips: 10-bit HLG / BT.2020 -> sRGB (HLG inverse OETF, OOTF, gamut matrix, sRGB OETF)."""
import csv, json, os, subprocess, sys
import cv2, numpy as np
from common import SRC, W, DS, FF, VIDEOS
g = sys.argv[1]
src, session, device, lens, colour, fprior, model = VIDEOS[g]
meta = json.load(open("%s/work/scores/%s.json" % (W, g)))
sel = sorted(int(r["n"]) for r in csv.DictReader(open(W + "/work/keyframes.csv")) if r["group"] == g)
w, h = meta["w"], meta["h"]
def bal(t):                                   # balanced expression tree: ffmpeg rejects deeply nested sums
    if len(t) == 1: return "eq(n\\,%d)" % t[0]
    m = len(t) // 2
    return "(" + bal(t[:m]) + "+" + bal(t[m:]) + ")"
expr = bal(sel)
if colour == "hlg":
    vf = "select='%s',scale=in_color_matrix=bt2020nc:in_range=tv:out_range=pc:flags=bicubic+accurate_rnd+full_chroma_int,format=rgb48le" % expr
    bpp, dt = 6, np.uint16
else:
    vf = "select='%s',scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bicubic+accurate_rnd+full_chroma_int,format=rgb24" % expr
    bpp, dt = 3, np.uint8
proc = subprocess.Popen([FF + "/ffmpeg", "-v", "error", "-threads", "4", "-i", SRC + "/" + src, "-vf", vf, "-fps_mode", "passthrough",
                         "-f", "rawvideo", "-"], stdout=subprocess.PIPE, bufsize=w * h * bpp)
M = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]], np.float32)
A, B, C = 0.17883277, 0.28466892, 0.55991073
def hlg_to_srgb(raw):
    e = raw.astype(np.float32) / 65535.0
    lin = np.where(e <= 0.5, e * e / 3.0, (np.exp((e - C) / A) + B) / 12.0)            # scene linear
    ys = lin @ np.array([0.2627, 0.6780, 0.0593], np.float32)
    sdr = (1000.0 / 203.0) * np.power(np.maximum(ys, 1e-6), 0.2)[..., None] * lin    # OOTF (Lw 1000 nits), reference white -> 1.0
    sdr = np.clip(sdr @ M.T, 0, None)                                                 # BT.2020 -> BT.709 primaries
    sdr = np.where(sdr > 0.8, 0.8 + 0.2 * np.tanh((sdr - 0.8) / 0.2), sdr)            # soft highlight roll-off
    out = np.where(sdr <= 0.0031308, 12.92 * sdr, 1.055 * np.power(np.maximum(sdr, 1e-9), 1 / 2.4) - 0.055)
    return (np.clip(out, 0, 1) * 255.0 + 0.5).astype(np.uint8)
os.makedirs("%s/images/%s" % (DS, g), exist_ok=True)
k = 0
while True:
    buf = proc.stdout.read(w * h * bpp)
    if len(buf) < w * h * bpp: break
    img = np.frombuffer(buf, dt).reshape(h, w, 3)
    rgb = hlg_to_srgb(img) if colour == "hlg" else img
    cv2.imwrite("%s/images/%s/%s_f%06d.png" % (DS, g, g, sel[k]), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    k += 1
proc.wait()
assert k == len(sel), "%s: expected %d frames, got %d" % (g, len(sel), k)
print(g, "extracted", k, flush=True)
