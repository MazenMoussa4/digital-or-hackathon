#!/usr/bin/env python
"""Export the validated, aligned model into the dataset in the layouts the training methods read.

usage: export_dataset.py <aligned_dir> <stage>
  stage=model   : DS/sparse/0 (all registered images, original distortion models), DS/sparse_train/0 (train+val images only,
                  with test.txt), DS/transforms.json (nerfstudio, per-frame intrinsics, split lists, mask paths)
  stage=post    : after `colmap image_undistorter` wrote DS/undistorted: move sparse to sparse/0, write test.txt, undistort
                  the masks, write transforms.json for the undistorted set
  stage=scale   : images_2 / images_4 (+ masks_2 / masks_4) for the undistorted set; argument 3 = group
  stage=fit     : DS/train_2mp = the undistorted set with every image reduced to a long edge of about 1920 px (integer factor
                  per camera: 1 for 1080p video, 2 for 4K video and 12 MP photos, 3 for 24 MP photos), cameras rescaled to match.
                  `fit model` writes the sparse model, `fit images <group>` the images and masks of one group.
"""
import csv, json, os, shutil, sys
import numpy as np, pycolmap, cv2
from common import DS as SRC_DS
DS = os.environ.get("OR_OUT", SRC_DS)          # output root (default: the dataset itself); images are always read from the dataset

d, stage = sys.argv[1], sys.argv[2]
split = {r["image"]: r["split"] for r in csv.DictReader(open(DS + "/splits/splits.csv"))}
keep = {n for n, s in split.items() if s in ("train", "val")}
val = sorted(n for n, s in split.items() if s == "val")


def frames(rec, root, mask_dir):
    fr = []
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        if im.name not in keep: continue
        cam = rec.cameras[im.camera_id]; p = cam.params; m = cam.model.name
        c2w = np.eye(4); c2w[:3] = im.cam_from_world.inverse().matrix(); c2w[:3, 1:3] *= -1          # OpenCV -> OpenGL camera axes
        f = dict(file_path="images/" + im.name, w=cam.width, h=cam.height, transform_matrix=c2w.tolist(), colmap_im_id=im.image_id)
        if m == "PINHOLE": f.update(fl_x=p[0], fl_y=p[1], cx=p[2], cy=p[3], k1=0.0, k2=0.0, p1=0.0, p2=0.0)
        elif m == "OPENCV": f.update(fl_x=p[0], fl_y=p[1], cx=p[2], cy=p[3], k1=p[4], k2=p[5], p1=p[6], p2=p[7])
        elif m == "RADIAL": f.update(fl_x=p[0], fl_y=p[0], cx=p[1], cy=p[2], k1=p[3], k2=p[4], p1=0.0, p2=0.0)
        elif m == "SIMPLE_RADIAL": f.update(fl_x=p[0], fl_y=p[0], cx=p[1], cy=p[2], k1=p[3], k2=0.0, p1=0.0, p2=0.0)
        else: raise SystemExit("unsupported camera model " + m)
        mp = mask_dir + "/" + os.path.splitext(im.name)[0] + ".png"
        if os.path.exists(root + "/" + mp): f["mask_path"] = mp
        fr.append(f)
    tr = ["images/" + f_["file_path"][7:] for f_ in fr if split[f_["file_path"][7:]] == "train"]
    va = ["images/" + n for n in val]
    return dict(camera_model="OPENCV", orientation_override="none", frames=fr, train_filenames=tr, val_filenames=va, test_filenames=va,
                ply_file_path="sparse_points.ply", note="poses are metric (provisional scale), z up, floor at z=0; do not auto-orient or auto-scale")


def reduced(rec):
    for iid in [i for i, im in rec.images.items() if im.name not in keep]: rec.deregister_image(iid)
    return rec


if stage == "model":
    rec = pycolmap.Reconstruction(d + "/sparse")
    for sub in ("sparse/0", "sparse_train/0"): os.makedirs(DS + "/" + sub, exist_ok=True)
    os.makedirs(DS + "/meta", exist_ok=True)
    rec.write(DS + "/sparse/0"); rec.export_PLY(DS + "/sparse_points.ply")
    json.dump(frames(rec, DS, "masks"), open(DS + "/transforms.json", "w"), indent=1)
    n_all, p_all = rec.num_reg_images(), rec.num_points3D()
    rec = reduced(rec); rec.write(DS + "/sparse_train/0")
    open(DS + "/sparse_train/0/test.txt", "w").write("".join(n + "\n" for n in val))
    for f in ("room_bounds.json", "alignment.json", "openings.json", "room_bounds.png", "openings.png"):
        if os.path.exists(d + "/" + f): shutil.copy(d + "/" + f, DS + "/meta/" + f)
    print("sparse/0: %d images, %d points | sparse_train/0: %d images, %d points | val %d" % (n_all, p_all, rec.num_reg_images(), rec.num_points3D(), len(val)))
elif stage == "post":
    U = DS + "/undistorted"
    if os.path.exists(U + "/sparse/cameras.bin"):
        os.makedirs(U + "/sparse/0", exist_ok=True)
        for f in ("cameras.bin", "images.bin", "points3D.bin"): shutil.move(U + "/sparse/" + f, U + "/sparse/0/" + f)
    und = pycolmap.Reconstruction(U + "/sparse/0"); src = pycolmap.Reconstruction(DS + "/sparse_train/0")
    open(U + "/sparse/0/test.txt", "w").write("".join(n + "\n" for n in val))
    sid = {im.name: im for im in src.images.values()}
    n = 0
    for im in und.images.values():                                   # undistort the masks with the same pixel mapping as the images
        mp = DS + "/masks/" + os.path.splitext(im.name)[0] + ".png"
        if not os.path.exists(mp): continue
        cu = und.cameras[im.camera_id]; cs = src.cameras[sid[im.name].camera_id]
        u, v = np.meshgrid(np.arange(cu.width) + 0.5, np.arange(cu.height) + 0.5)
        xy = cs.img_from_cam(cu.cam_from_img(np.stack([u.ravel(), v.ravel()], 1))) - 0.5
        mk = cv2.remap(cv2.imread(mp, 0), xy[:, 0].reshape(cu.height, cu.width).astype(np.float32), xy[:, 1].reshape(cu.height, cu.width).astype(np.float32),
                       cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        op = U + "/masks/" + os.path.splitext(im.name)[0] + ".png"; os.makedirs(os.path.dirname(op), exist_ok=True)
        cv2.imwrite(op, mk, [cv2.IMWRITE_PNG_BILEVEL, 1]); n += 1
    json.dump(frames(und, U, "masks"), open(U + "/transforms.json", "w"), indent=1)
    und.export_PLY(U + "/sparse_points.ply")
    print("undistorted: %d images, %d cameras, %d masks" % (und.num_reg_images(), und.num_cameras(), n))
    for c in und.cameras.values(): print("  camera %d %s %dx%d %s" % (c.camera_id, c.model.name, c.width, c.height, np.round(c.params, 1).tolist()))
elif stage == "scale":
    U = DS + "/undistorted"; g = sys.argv[3]
    for fn in sorted(os.listdir(U + "/images/" + g)):
        im = cv2.imread(U + "/images/" + g + "/" + fn); mp = U + "/masks/" + g + "/" + fn
        mk = cv2.imread(mp, 0) if os.path.exists(mp) else None
        for k in (2, 4):
            sz = (int(round(im.shape[1] / k)), int(round(im.shape[0] / k)))
            os.makedirs(U + "/images_%d/%s" % (k, g), exist_ok=True)
            cv2.imwrite(U + "/images_%d/%s/%s" % (k, g, fn), cv2.resize(im, sz, interpolation=cv2.INTER_AREA))
            if mk is not None:
                os.makedirs(U + "/masks_%d/%s" % (k, g), exist_ok=True)
                cv2.imwrite(U + "/masks_%d/%s/%s" % (k, g, fn), (cv2.resize(mk, sz, interpolation=cv2.INTER_AREA) > 254).astype(np.uint8) * 255, [cv2.IMWRITE_PNG_BILEVEL, 1])
    print(g, "scaled")
elif stage == "fit":
    U = DS + "/undistorted"; F = DS + "/train_2mp"
    und = pycolmap.Reconstruction(U + "/sparse/0")
    fac = {cid: max(1, int(round(max(c.width, c.height) / 1920.0))) for cid, c in und.cameras.items()}
    size = {cid: (int(round(c.width / fac[cid])), int(round(c.height / fac[cid]))) for cid, c in und.cameras.items()}
    if sys.argv[3] == "model":
        os.makedirs(F + "/sparse/0", exist_ok=True)
        for cid, c in und.cameras.items():
            print("  camera %d %dx%d -> %dx%d (factor %d)" % (cid, c.width, c.height, *size[cid], fac[cid]))
        for im in und.images.values():
            sx = size[im.camera_id][0] / und.cameras[im.camera_id].width; sy = size[im.camera_id][1] / und.cameras[im.camera_id].height
            for p2 in im.points2D: p2.xy = p2.xy * [sx, sy]
        for cid, c in und.cameras.items(): c.rescale(*size[cid])
        und.write(F + "/sparse/0")
        open(F + "/sparse/0/test.txt", "w").write("".join(n + "\n" for n in val))
        json.dump(frames(und, F, "masks"), open(F + "/transforms.json", "w"), indent=1)
        und.export_PLY(F + "/sparse_points.ply")
        print("train_2mp model: %d images" % und.num_reg_images())
    else:
        g = sys.argv[4]
        gains = {}
        hj = DS + "/meta/colour_harmonisation.json"
        if os.path.exists(hj) and json.load(open(hj))["apply"]:
            gains = {r["image"]: np.array([float(r["gain_b"]), float(r["gain_g"]), float(r["gain_r"])], np.float32) for r in csv.DictReader(open(DS + "/meta/colour_gains.csv"))}
        for im in und.images.values():
            if not im.name.startswith(g + "/"): continue
            sz = size[im.camera_id]
            img = cv2.imread(U + "/images/" + im.name)
            os.makedirs(F + "/images/" + g, exist_ok=True)
            if fac[im.camera_id] != 1: img = cv2.resize(img, sz, interpolation=cv2.INTER_AREA)
            if im.name in gains:                                             # colour harmonisation in linear light
                x = img.astype(np.float32) / 255.0
                x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) * gains[im.name]
                x = np.clip(x, 0, 1); x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
                img = (x * 255.0 + 0.5).astype(np.uint8)
            cv2.imwrite(F + "/images/" + im.name, img)
            mp = U + "/masks/" + os.path.splitext(im.name)[0] + ".png"
            if os.path.exists(mp):
                os.makedirs(F + "/masks/" + g, exist_ok=True)
                cv2.imwrite(F + "/masks/" + os.path.splitext(im.name)[0] + ".png", (cv2.resize(cv2.imread(mp, 0), sz, interpolation=cv2.INTER_AREA) > 254).astype(np.uint8) * 255, [cv2.IMWRITE_PNG_BILEVEL, 1])
        print(g, "fitted")
