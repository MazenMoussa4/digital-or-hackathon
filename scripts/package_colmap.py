#!/usr/bin/env python
"""Stage the small parts of the pre-reconstruction package (metadata, camera priors, masks, scripts, README).
usage: package_colmap.py meta <stage_root>      (stage_root = .../or_colmap; the database must already be at colmap/database.db)"""
import csv, json, os, shutil, sqlite3, sys, time
import numpy as np, cv2
W = "/scratch/htc/skhawari/medtech_or"; DS = W + "/or_dataset_v1"; S = W + "/scripts"
R = sys.argv[2]
for d in ("meta", "masks", "masks_2mp", "colmap", "scripts/dataset_build", "methods"): os.makedirs(R + "/" + d, exist_ok=True)
man = list(csv.DictReader(open(DS + "/manifest.csv")))
shutil.copy(DS + "/manifest.csv", R + "/manifest.csv")
shutil.copy(DS + "/meta/manifest_photos.csv", R + "/meta/manifest_photos.csv")
# --- manual masks (255 = use, 0 = ignore), full resolution and 2 MP
mm = json.load(open(DS + "/meta/manual_masks.json")); mm2 = {}
for name, polys in mm.items():
    im = cv2.imread(DS + "/images/" + name); h, w = im.shape[:2]; k = max(1, int(round(max(h, w) / 1920.0)))
    mm2[name] = [[[int(round(x / k)), int(round(y / k))] for x, y in p] for p in polys]
    for root, pp, size in ((R + "/masks", polys, (h, w)), (R + "/masks_2mp", mm2[name], (int(round(h / k)), int(round(w / k))))):
        m = np.full(size, 255, np.uint8)
        for p in pp: cv2.fillPoly(m, [np.array(p, np.int32)], 0)
        os.makedirs(os.path.dirname(root + "/" + name), exist_ok=True); cv2.imwrite(root + "/" + name, m, [cv2.IMWRITE_PNG_BILEVEL, 1])
json.dump(mm, open(R + "/meta/manual_masks.json", "w"), indent=1); json.dump(mm2, open(R + "/meta/manual_masks_2mp.json", "w"), indent=1)
# --- COLMAP inputs
C = DS + "/colmap"
shutil.copy(C + "/groups.tsv", R + "/colmap/groups_first_guess.tsv")
with open(R + "/colmap/groups.tsv", "w") as fh:                       # Samsung video: focal length measured in the pilot model
    for l in open(C + "/groups.tsv"):
        g, model, params = l.rstrip("\n").split("\t")
        if g.startswith("sam_v_"): params = "1642,1642," + ",".join(params.split(",")[2:])
        fh.write("%s\t%s\t%s\n" % (g, model, params))
shutil.copytree(C + "/lists", R + "/colmap/lists", dirs_exist_ok=True)
for f in ("photo_pairs.txt", "subset_pairs.txt", "subset_images.txt"): shutil.copy(C + "/" + f, R + "/colmap/" + f)
for f in os.listdir(S + "/portable/colmap"): shutil.copy(S + "/portable/colmap/" + f, R + "/colmap/" + f)
db = sqlite3.connect("file:" + R + "/colmap/database.db?mode=ro", uri=True)
MODEL = {0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL", 4: "OPENCV"}
cams = []
for cid, model, w, h, params, prior in db.execute("select camera_id, model, width, height, params, prior_focal_length from cameras order by camera_id"):
    g, n = db.execute("select min(name), count(*) from images where camera_id=?", (cid,)).fetchone()
    cams.append(dict(camera_id=cid, group=g.split("/")[0], images=n, model=MODEL[model], width=w, height=h,
                     params=[round(float(x), 4) for x in np.frombuffer(params, np.float64)], prior_focal_length=int(prior)))
info = {r["group"]: r for r in man}
for c in cams:
    r = info[c["group"]]; c.update(role=r["role"], session=r["session"], device=r["device"], lens=r["lens"])
json.dump(dict(note="initial intrinsics stored in colmap/database.db (pixels, full resolution). prior_focal_length=1: trusted prior (EXIF or pilot model); 0: rough guess, the mapper estimates it. params order follows the COLMAP camera model.",
               cameras=cams), open(R + "/colmap/camera_priors.json", "w"), indent=1)
with open(R + "/colmap/image_cameras.csv", "w", newline="") as fh:
    w_ = csv.writer(fh); w_.writerow(["image_id", "name", "camera_id", "features"])
    w_.writerows(db.execute("select i.image_id, i.name, i.camera_id, k.rows from images i join keypoints k on k.image_id=i.image_id order by i.image_id"))
photos = [r for r in man if r["role"] == "photo"]
summ = dict(colmap_version="3.11.1", images=db.execute("select count(*) from images").fetchone()[0], cameras=len(cams),
            features=db.execute("select sum(rows) from keypoints").fetchone()[0], min_features_per_image=db.execute("select min(rows) from keypoints").fetchone()[0],
            matched_pairs=db.execute("select count(*) from matches").fetchone()[0],
            verified_pairs=db.execute("select count(*) from two_view_geometries where rows>=15").fetchone()[0],
            photos=len(photos), photos_from_heic=sum(r["source"].lower().endswith(".heic") for r in photos), video_keyframes=len(man) - len(photos),
            blurred_keyframes=sum(r["blurred"] == "1" for r in man), packaged=time.strftime("%Y-%m-%d %H:%M"))
json.dump(summ, open(R + "/colmap/database_summary.json", "w"), indent=1)
db.close()
# --- scripts
head = open(S + "/portable/common_portable.py").read()
body = open(S + "/common.py").read(); body = body[body.index("# group ->"):]
open(R + "/scripts/common.py", "w").write(head + body)
for f in ("validate_sfm.py", "align_scene.py", "find_openings.py", "make_masks.py", "make_splits.py", "export_dataset.py", "colour_stats.py", "export_eval_pack.py",
          "gate.py", "plyio.py", "clean_ply.py", "render_eval.py", "fix_priors.py"):
    s = open(S + "/" + f).read()
    if f == "colour_stats.py":
        assert 'DS + "/images/"' in s and "from common import DS" in s
        s = s.replace('DS + "/images/"', 'IMG + "/"').replace("from common import DS", "from common import DS, IMG")
    open(R + "/scripts/" + f, "w").write(s)
for f in ("make_2mp.py", "rescale_model.py", "finalize_dataset.sh"): shutil.copy(S + "/portable/" + f, R + "/scripts/" + f)
for f in ("extract_frames.py", "score_frames.py", "select_keyframes.py", "flag_blur.py", "convert_photos.py", "build_manifest.py"):
    shutil.copy(S + "/" + f, R + "/scripts/dataset_build/" + f)
open(R + "/scripts/dataset_build/NOTE.md", "w").write("How the 3,441 images were produced from the original recordings (frame extraction with tone mapping, sharpness scoring, "
    "keyframe selection, HEIC/JPG/PNG conversion to upright sRGB PNG, manifest). Reference only: the images are already in the package. "
    "To rerun, set OR_SRC (folder with the original datasets), OR_FFMPEG_BIN and OR_HEIF, and run with PYTHONPATH=scripts.\n")
for m in ("gsplat_mcmc", "3dgut", "2dgs", "pgsr"):
    p = W + "/methods/" + m + "/portable"
    if os.path.isdir(p): shutil.copytree(p, R + "/methods/" + m, dirs_exist_ok=True, symlinks=False)
# --- README
t = open(S + "/portable/README_colmap.md").read()
for k, v in summ.items(): t = t.replace("{" + k + "}", "{:,}".format(v) if isinstance(v, int) else str(v))
rows = "".join("| `%s` | %d | %s | %s | %s | %s | %dx%d | %s | %s |\n" % (c["group"], c["images"], c["role"], c["session"], c["device"], c["lens"], c["width"], c["height"], c["model"],
               ("%.0f px (%s)" % (c["params"][0], "prior" if c["prior_focal_length"] else "guess"))) for c in cams)
open(R + "/README.md", "w").write(t.replace("{camera_table}", rows))
print(json.dumps(summ))
