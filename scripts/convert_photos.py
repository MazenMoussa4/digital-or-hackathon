#!/usr/bin/env python
"""Convert all still photos to upright, native-resolution sRGB PNG (EXIF + sRGB ICC embedded). Sources are read-only."""
import csv, glob, hashlib, io, os, sys
from multiprocessing import Pool
from common import SRC, DS, HEIF
sys.path.insert(0, HEIF)
import cv2, numpy as np, pillow_heif
from PIL import Image, ImageCms, ImageOps, ExifTags
pillow_heif.register_heif_opener()
SRGB = ImageCms.createProfile("sRGB"); SRGB_BYTES = ImageCms.ImageCmsProfile(SRGB).tobytes()

def sources():
    out = []
    for f in sorted(glob.glob(SRC + "/Dataset 2/*.jpg")):
        out.append((f, "sam_p", os.path.basename(f)[:-4], "S4"))
    out.append((SRC + "/Dataset 1/IMG_8772.png", "ip14_p", "IMG_8772", "S3"))
    for f in sorted(glob.glob(SRC + "/Dataset 1/2026-12-04 *.jpg")):
        out.append((f, "unk_p_uw", "ov_" + os.path.basename(f)[11:19].replace(".", ""), "S2"))
    for f in sorted(glob.glob(SRC + "/Dataset_3/*.HEIC")):      # HEIC originals replace all PNG placeholders/twins
        out.append((f, None, os.path.basename(f)[:-5], "S5"))
    return out

def work(a):
    f, group, stem, session = a
    im = Image.open(f); im.load()
    ex = im.getexif(); d = {ExifTags.TAGS.get(k, k): v for k, v in ex.items()}
    d.update({ExifTags.TAGS.get(k, k): v for k, v in ex.get_ifd(0x8769).items()})
    orient = im.info.get("original_orientation", d.get("Orientation", 1))
    icc = im.info.get("icc_profile")
    icc_name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip() if icc else "none (assumed sRGB)"
    im = ImageOps.exif_transpose(im).convert("RGB")
    if icc:
        im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), SRGB, outputMode="RGB")
    if group is None:
        group = "ip18_p_uw" if float(d.get("FocalLength", 0)) < 4 else "ip18_p_main"
    ex[0x0112] = 1                                              # pixels are upright now
    rel = "images/%s/%s.png" % (group, stem)
    os.makedirs(os.path.dirname(DS + "/" + rel), exist_ok=True)
    im.save(DS + "/" + rel, compress_level=3, icc_profile=SRGB_BYTES, exif=ex.tobytes())
    chk = Image.open(DS + "/" + rel); chk.load()
    assert chk.size == im.size
    W_, H_ = im.size; s = 1920.0 / max(W_, H_)
    gray = cv2.cvtColor(np.asarray(im.resize((int(W_ * s), int(H_ * s)), Image.LANCZOS)), cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F); bh, bw = gray.shape[0] // 8, gray.shape[1] // 8
    blocks = [lap[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw].var() for r in range(8) for c in range(8)]
    return dict(image=rel, group=group, role="photo", session=session, source=os.path.relpath(f, SRC), frame="", time_s="",
                capture_time=d.get("DateTimeOriginal", ""), device=d.get("Model", "unknown"), lens=d.get("LensModel", ""),
                focal_mm=float(d.get("FocalLength", 0) or 0), f35=d.get("FocalLengthIn35mmFilm", ""),
                exposure_s=float(d.get("ExposureTime", 0) or 0), iso=d.get("ISOSpeedRatings", ""), fnumber=float(d.get("FNumber", 0) or 0),
                width=W_, height=H_, src_orientation=orient, src_colour=icc_name, sharp_blk_p90=round(float(np.percentile(blocks, 90)), 1),
                luma=round(float(gray.mean()), 1), src_md5=hashlib.md5(open(f, "rb").read()).hexdigest())

if __name__ == "__main__":
    with Pool(12) as p:
        rows = p.map(work, sources(), chunksize=2)
    os.makedirs(DS + "/meta", exist_ok=True)
    with open(DS + "/meta/manifest_photos.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(len(rows), "photos converted:", dict(Counter(r["group"] for r in rows)))
    print("sizes:", dict(Counter((r["group"], r["width"], r["height"]) for r in rows)))
