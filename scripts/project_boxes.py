#!/usr/bin/env python
"""Draw the upright boxes of segmented instances into registered photos (for manual confirmation of robot / table).
usage: project_boxes.py <segments.json> <aligned_model_dir> <images_dir> <out_dir> <image name> [...]   (min points via MINPTS env)"""
import json, os, sys
import numpy as np, cv2, pycolmap
seg, mdl, imgs, out = sys.argv[1:5]; names = sys.argv[5:]; os.makedirs(out, exist_ok=True)
S = json.load(open(seg)); rec = pycolmap.Reconstruction(mdl); byname = {im.name: im for im in rec.images.values()}
E = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
rng = np.random.default_rng(3); minpts = int(os.environ.get("MINPTS", 250))
for nm in names:
    im = byname.get(nm)
    if im is None: print("not registered:", nm); continue
    cam = rec.cameras[im.camera_id]; img = cv2.imread(imgs + "/" + nm); T = im.cam_from_world.matrix()
    th = max(2, img.shape[1] // 600)
    for d in S["instances"]:
        if d["points"] < minpts: continue
        b = d["box"]; c4 = cv2.boxPoints(((b["centre"][0], b["centre"][1]), (b["size"][0], b["size"][1]), b["yaw_deg"]))
        z0, z1 = d["aabb_min"][2], d["aabb_max"][2]
        W = np.array([[x, y, z0] for x, y in c4] + [[x, y, z1] for x, y in c4]); Pc = (T @ np.c_[W, np.ones(8)].T).T
        if (Pc[:, 2] < 0.3).any(): continue
        uv = np.asarray(cam.img_from_cam(np.ascontiguousarray(Pc[:, :2] / Pc[:, 2:3])))
        if (uv[:, 0] < -img.shape[1]) .any() or (uv[:, 0] > 2 * img.shape[1]).any(): continue
        colr = tuple(int(c) for c in rng.integers(80, 255, 3)) if False else tuple(int(255 * c) for c in d["mean_colour"][::-1])
        colr = (0, 0, 255) if d["zone"] == "floor_standing" else (0, 200, 255)
        for i, j in E: cv2.line(img, tuple(np.int32(uv[i])), tuple(np.int32(uv[j])), colr, th)
        cc = np.asarray(cam.img_from_cam(np.ascontiguousarray([(T[:3, :3] @ np.array(d["centroid"]) + T[:3, 3])[:2] / (T[:3, :3] @ np.array(d["centroid"]) + T[:3, 3])[2]])))[0]
        cv2.putText(img, str(d["id"]), tuple(np.int32(cc)), 0, th * 0.9, (255, 255, 255), th * 3); cv2.putText(img, str(d["id"]), tuple(np.int32(cc)), 0, th * 0.9, (0, 0, 255), th)
    s = 1400 / max(img.shape[:2]); cv2.imwrite(out + "/" + nm.replace("/", "__").replace(".png", ".jpg"), cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", nm)
