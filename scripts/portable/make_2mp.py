#!/usr/bin/env python
"""Reduce the prepared images to about 2 MP (integer factor per image: long edge / 1920, rounded; 1 = copied unchanged).
usage: make_2mp.py <images_dir> <out_dir> [jobs=16]"""
import os, shutil, sys
from multiprocessing import Pool
import cv2
src, dst = sys.argv[1:3]; jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 16


def one(rel):
    im = cv2.imread(src + "/" + rel, cv2.IMREAD_UNCHANGED)
    k = max(1, int(round(max(im.shape[:2]) / 1920.0)))
    if k == 1: shutil.copyfile(src + "/" + rel, dst + "/" + rel)
    else: cv2.imwrite(dst + "/" + rel, cv2.resize(im, (int(round(im.shape[1] / k)), int(round(im.shape[0] / k))), interpolation=cv2.INTER_AREA))
    return k


if __name__ == "__main__":
    cv2.setNumThreads(1)
    rels = sorted(g + "/" + f for g in os.listdir(src) for f in os.listdir(src + "/" + g))
    for g in os.listdir(src): os.makedirs(dst + "/" + g, exist_ok=True)
    with Pool(jobs) as p: ks = p.map(one, rels, chunksize=8)
    print("%d images written, factors: %s" % (len(rels), {k: ks.count(k) for k in sorted(set(ks))}))
