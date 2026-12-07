"""Refine proposal 16 using editable image evidence. Run after extracting the ZIP.

Install numpy and Pillow, then run: python scripts/tools/refine_table.py PATH_TO_EXTRACTED_SEGMENTATION_FOLDER
Red regions in the review images mark pixels known to be outside the table.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

TABLE = 16
# Drawn on 211 x 376 previews. The bottom contour stops above the visible tabletop.
# These partial annotations deliberately leave ambiguous areas undecided.
EXCLUSIONS = {
    "ipa_f00008.jpg": [(0, 0), (210, 0), (210, 192), (60, 184), (0, 180)],
    "ipa_f01412.jpg": [(0, 0), (210, 0), (210, 181), (0, 207)],
    "ipa_f02100.jpg": [(0, 0), (210, 0), (210, 210), (0, 206)],
    "ipa_f03504.jpg": [(0, 0), (210, 0), (210, 168), (40, 182), (0, 183)],
    "ipa_f04220.jpg": [(0, 0), (210, 0), (210, 187), (0, 196)],
    "ipb_f03208.jpg": [(0, 0), (210, 0), (210, 205), (0, 204)],
}


def read_vertices(path):
    """Read the fixed-width binary vertex records of the supplied PLYs."""
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}
    fields = []
    vertex_section = False
    with path.open("rb") as stream:
        header = bytearray()
        for line in stream:
            header.extend(line)
            words = line.decode("ascii").split()
            if words[:1] == ["element"]:
                vertex_section = words[1] == "vertex"
                if vertex_section:
                    count = int(words[2])
            elif vertex_section and words[:1] == ["property"]:
                fields.append((words[2], types[words[1]]))
            elif words == ["end_header"]:
                break
        vertices = np.fromfile(stream, np.dtype(fields), count=count)
        if len(vertices) != count:
            raise ValueError(f"Incomplete PLY: {path}")
        return header, vertices, stream.read()


def positions(vertices):
    return np.column_stack([vertices[k] for k in ("x", "y", "z")])


def project(xyz, view):
    # Transform world coordinates into the camera frame, then divide by depth.
    pose = np.asarray(view["c2w"])
    local = (xyz - pose[:3, 3]) @ pose[:3, :3]
    z = local[:, 2]
    depth = np.where(z > 0, z, 1)
    x = np.rint(view["fx"] * local[:, 0] / depth + view["cx"]).astype(int)
    y = np.rint(view["fy"] * local[:, 1] / depth + view["cy"]).astype(int)
    inside = (z > 0) & (x >= 0) & (x < view["width"]) & (y >= 0) & (y < view["height"])
    return x, y, z, inside


def outside_votes(candidates, surface, views, frames, out):
    votes = np.zeros(len(candidates), dtype=int)
    for view in views:
        name = view["file"]
        if name not in EXCLUSIONS:
            continue
        w, h = view["width"], view["height"]
        mask = Image.new("L", (w, h))
        polygon = [(round(x*w/211), round(y*h/376)) for x, y in EXCLUSIONS[name]]
        ImageDraw.Draw(mask).polygon(polygon, fill=255)

        # Approximate visibility with the frontmost full-scene sample in 8px cells.
        cell = 8
        front = np.full(((h+cell-1)//cell, (w+cell-1)//cell), np.inf)
        x, y, z, ok = project(surface, view)
        np.minimum.at(front, (y[ok]//cell, x[ok]//cell), z[ok])
        x, y, z, ok = project(candidates, view)
        idx = np.flatnonzero(ok)
        near = front[y[idx]//cell, x[idx]//cell]
        visible = np.isfinite(near) & (np.abs(z[idx]-near) <= 0.06)
        idx = idx[visible]
        votes[idx] += np.asarray(mask)[y[idx], x[idx]] > 0

        with Image.open(frames / name) as frame:
            preview = frame.convert("RGB")
        overlay = Image.blend(preview, Image.new("RGB", preview.size, "red"), 0.30)
        preview.paste(overlay, mask=mask)
        preview.thumbnail((422, 752))
        preview.save(out / ("review_" + name))
    return votes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Extracted Segmentation folder")
    root = parser.parse_args().package
    base = root / "03_segmentation"
    frames = root / "05_reference_images/capture_frames"
    out = root / "07_table_refinement"
    out.mkdir(exist_ok=True)
    cloud_header, cloud, tail = read_vertices(base / "segmented_points.ply")
    _, mesh, _ = read_vertices(root / "02_mesh/mesh_tsdf_roi.ply")
    _, surface, _ = read_vertices(root / "01_pointclouds/surface_full_rgb.ply")
    with np.load(base / "mesh_vertex_labels.npz") as original:
        labels = {key: original[key] for key in original.files}
    if len(labels["instance_id"]) != len(mesh):
        raise ValueError("Mesh vertices and labels must match in order and count")
    cloud_idx = np.flatnonzero(cloud["instance_id"] == TABLE)
    mesh_idx = np.flatnonzero(labels["instance_id"] == TABLE)
    candidates = np.vstack([positions(cloud[cloud_idx]), positions(mesh[mesh_idx])])
    views = json.loads((frames / "views.json").read_text())["views"]
    votes = outside_votes(candidates, positions(surface), views, frames, out)
    # Require two different photographs to dispute the baseline assignment.
    dropped_cloud = cloud_idx[votes[:len(cloud_idx)] >= 2]
    dropped_mesh = mesh_idx[votes[len(cloud_idx):] >= 2]
    cloud["instance_id"][dropped_cloud] = -1
    for channel in ("red", "green", "blue"):
        cloud[channel][dropped_cloud] = cloud["orig_" + channel][dropped_cloud]
    labels["instance_id"][dropped_mesh] = -1
    with (out / "segmented_points.ply").open("wb") as stream:
        stream.write(cloud_header)
        cloud.tofile(stream)
        stream.write(tail)
    np.savez_compressed(out / "mesh_vertex_labels.npz", **labels)
    print(f"Cloud: {len(dropped_cloud)} of {len(cloud_idx)} table points reassigned to unknown")
    print(f"Mesh: {len(dropped_mesh)} of {len(mesh_idx)} table vertices reassigned to unknown")


if __name__ == "__main__":
    main()
