"""Refine one label on a point cloud and mesh using annotated camera views."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


PLY_TYPES = {
    "char": "i1",
    "uchar": "u1",
    "short": "<i2",
    "ushort": "<u2",
    "int": "<i4",
    "uint": "<u4",
    "float": "<f4",
    "double": "<f8",
}


def read_vertices(path):
    """Read binary little-endian PLY vertices and retain the trailing elements."""
    with path.open("rb") as stream:
        header = bytearray()
        for line in stream:
            header.extend(line)
            if line.strip() == b"end_header":
                break
        else:
            raise ValueError(f"{path.name}: missing end_header")

        lines = header.decode("ascii").splitlines()
        if lines[:2] != ["ply", "format binary_little_endian 1.0"]:
            raise ValueError(f"{path.name}: expected binary little-endian PLY")
        elements = [i for i, line in enumerate(lines) if line.startswith("element ")]
        if not elements or not lines[elements[0]].startswith("element vertex "):
            raise ValueError(f"{path.name}: expected vertices as the first PLY element")
        count = int(lines[elements[0]].split()[2])
        end = elements[1] if len(elements) > 1 else len(lines) - 1
        fields = []
        for line in lines[elements[0] + 1:end]:
            parts = line.split()
            if parts[:1] == ["property"]:
                if len(parts) != 3 or parts[1] not in PLY_TYPES:
                    raise ValueError(f"{path.name}: unsupported vertex property {line}")
                fields.append((parts[2], PLY_TYPES[parts[1]]))
        if count < 0 or not {"x", "y", "z"} <= {name for name, _ in fields}:
            raise ValueError(f"{path.name}: invalid vertex count or missing xyz")
        vertices = np.fromfile(stream, np.dtype(fields), count=count)
        if len(vertices) != count:
            raise ValueError(f"{path.name}: truncated vertex data")
        return header, vertices, stream.read()


def positions(vertices):
    xyz = np.column_stack([vertices[axis] for axis in "xyz"])
    if not np.isfinite(xyz).all():
        raise ValueError("Vertex coordinates must be finite")
    return xyz


def project(xyz, view):
    """Return original row indices, pixel coordinates and positive camera depth."""
    pose = np.asarray(view["c2w"], dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Each c2w must be a finite 4 × 4 rigid transform")
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4)):
        raise ValueError("c2w must contain a proper rotation and translation")
    fx, fy, cx, cy = (float(view[name]) for name in ("fx", "fy", "cx", "cy"))
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError("Camera intrinsics must be finite with positive focal lengths")
    local = (xyz - pose[:3, 3]) @ rotation
    idx = np.flatnonzero(local[:, 2] > 0)
    x, y, depth = local[idx].T
    px = np.rint(fx * x / depth + cx)
    py = np.rint(fy * y / depth + cy)
    inside = (px >= 0) & (px < view["width"]) & (py >= 0) & (py < view["height"])
    return idx[inside], px[inside].astype(int), py[inside].astype(int), depth[inside]


def read_image(root, name, size, mode):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Mask and image paths must stay inside the input folder")
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError(f"{path.name}: expected {size[0]} × {size[1]} pixels")
        return image.convert(mode)


def outside_votes(candidates, surface, views, root, cell, tolerance):
    votes = np.zeros(len(candidates), dtype=int)
    previews = []
    used_masks = set()
    for view in views:
        size = width, height = view["width"], view["height"]
        if not all(isinstance(n, int) and n > 0 for n in size):
            raise ValueError("Image dimensions must be positive integers")
        mask_path = (root / view["mask"]).resolve()
        if mask_path in used_masks:
            raise ValueError("Supply one distinct exclusion mask per view")
        used_masks.add(mask_path)
        mask = read_image(root, view["mask"], size, "L")

        # Keep the frontmost full-scene depth in each image cell.
        front = np.full(((height + cell - 1) // cell, (width + cell - 1) // cell), np.inf)
        _, x, y, depth = project(surface, view)
        np.minimum.at(front, (y // cell, x // cell), depth)

        idx, x, y, depth = project(candidates, view)
        nearest = front[y // cell, x // cell]
        visible = np.isfinite(nearest) & (np.abs(depth - nearest) <= tolerance)
        excluded = np.asarray(mask)[y, x] != 0
        votes[idx[visible & excluded]] += 1

        if "image" in view:
            image = read_image(root, view["image"], size, "RGB")
            red = Image.blend(image, Image.new("RGB", size, "#ff4b3b"), 0.30)
            image.paste(red, mask=mask.point(lambda value: 255 if value else 0))
            image.thumbnail((600, 800))
            previews.append(image)
    return votes, previews


def refine(args):
    root, output = args.input.resolve(), args.output.resolve()
    if output.exists():
        raise ValueError("Choose a new output directory")
    views = json.loads((root / "views.json").read_text(encoding="utf-8-sig"))["views"]
    if len(views) < args.min_views:
        raise ValueError("At least --min-views annotated cameras are required")

    header, cloud, tail = read_vertices(root / "cloud.ply")
    _, mesh, _ = read_vertices(root / "mesh.ply")
    _, surface, _ = read_vertices(root / "surface.ply")
    with np.load(root / "mesh_labels.npz", allow_pickle=False) as archive:
        labels = {key: archive[key] for key in archive.files}

    if "instance_id" not in cloud.dtype.names or "instance_id" not in labels:
        raise ValueError("Cloud vertices and mesh labels both need an instance_id field")
    cloud_ids = cloud["instance_id"]
    mesh_ids = labels["instance_id"]
    if mesh_ids.shape != (len(mesh),):
        raise ValueError("mesh_labels.npz must contain one instance_id per mesh vertex")
    if cloud_ids.dtype.kind != "i" or mesh_ids.dtype.kind != "i":
        raise ValueError("Both instance_id arrays must use signed integers")
    cloud_idx = np.flatnonzero(cloud_ids == args.target_id)
    mesh_idx = np.flatnonzero(mesh_ids == args.target_id)
    candidates = np.vstack((positions(cloud[cloud_idx]), positions(mesh[mesh_idx])))
    votes, previews = outside_votes(
        candidates, positions(surface), views, root, args.cell_size, args.depth_tolerance
    )

    cloud_votes, mesh_votes = np.split(votes, [len(cloud_idx)])
    drop_cloud = cloud_idx[cloud_votes >= args.min_views]
    drop_mesh = mesh_idx[mesh_votes >= args.min_views]
    cloud_ids[drop_cloud] = -1
    mesh_ids[drop_mesh] = -1
    for channel in ("red", "green", "blue"):
        original = "orig_" + channel
        if channel in cloud.dtype.names and original in cloud.dtype.names:
            cloud[channel][drop_cloud] = cloud[original][drop_cloud]

    output.mkdir(parents=True)
    with (output / "cloud.ply").open("wb") as stream:
        stream.write(header)
        cloud.tofile(stream)
        stream.write(tail)
    np.savez_compressed(output / "mesh_labels.npz", **labels)
    for index, preview in enumerate(previews, 1):
        preview.save(output / f"review_{index:02}.png")
    print(f"Cloud: {len(drop_cloud)} of {len(cloud_idx)} target points reassigned to unknown")
    print(f"Mesh: {len(drop_mesh)} of {len(mesh_idx)} target vertices reassigned to unknown")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Folder containing geometry, labels and views.json")
    parser.add_argument("output", type=Path, help="New folder for refined labels and previews")
    parser.add_argument("--target-id", type=int, default=16)
    parser.add_argument("--min-views", type=int, default=2)
    parser.add_argument("--cell-size", type=int, default=8, help="Depth grid spacing in pixels")
    parser.add_argument("--depth-tolerance", type=float, default=0.06, help="In input scene units")
    args = parser.parse_args()
    if args.target_id < 0 or min(args.min_views, args.cell_size) < 1:
        parser.error("Use a nonnegative target ID and positive view count and cell size")
    if not np.isfinite(args.depth_tolerance) or args.depth_tolerance < 0:
        parser.error("Depth tolerance must be finite and nonnegative")
    try:
        refine(args)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Refinement failed: {error}\n")


if __name__ == "__main__":
    main()
