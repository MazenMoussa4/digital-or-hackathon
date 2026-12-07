"""Generate a small, synthetic dataset for the multi-view refinement tool."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from demo import make_scene


TABLE_ID = 16
WIDTH = 240
HEIGHT = 180
FOCAL_LENGTH = 180.0
ANGLES = (70, 180, 270, 0)


def write_ply(path, points, *, labels=None, faces=()):
    properties = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(points)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if labels is not None:
        properties.append(("instance_id", "<i4"))
        header.append("property int instance_id")
    if faces:
        header.extend([f"element face {len(faces)}", "property list uchar int vertex_indices"])

    vertices = np.empty(len(points), dtype=properties)
    vertices["x"], vertices["y"], vertices["z"] = points.T
    if labels is not None:
        vertices["instance_id"] = labels
    with path.open("wb") as stream:
        stream.write(("\n".join([*header, "end_header"]) + "\n").encode("ascii"))
        vertices.tofile(stream)
        for face in faces:
            stream.write(bytes([len(face)]))
            np.asarray(face, dtype="<i4").tofile(stream)


def camera_pose(eye, target):
    """Return a camera-to-world transform with right, down and forward axes."""
    eye = np.asarray(eye)
    forward = np.asarray(target) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, down, forward))
    pose[:3, 3] = eye
    return pose


def camera_poses():
    for angle in ANGLES:
        radians = np.deg2rad(angle)
        eye = (25 * np.cos(radians), 25 * np.sin(radians), 10.0)
        yield camera_pose(eye, (0.0, 0.0, 3.0))

    # From both of these positions the stand hides a point on the tabletop.
    yield camera_pose((4.0, 25.0, 4.0), (4.0, 3.0, 4.0))
    yield camera_pose((4.1, 16.0, 4.15), (4.0, 3.0, 4.0))


def render_view(folder, points, is_table, index, pose):
    camera_points = (points - pose[:3, 3]) @ pose[:3, :3]
    depth = camera_points[:, 2]
    principal_point = np.array([WIDTH / 2, HEIGHT / 2])
    pixels = np.rint(FOCAL_LENGTH * camera_points[:, :2] / depth[:, None] + principal_point)
    pixels = pixels.astype(int)

    # A pixel is marked outside the table only when its nearest sample is on the stand.
    frontmost = {}
    for row in np.argsort(depth)[::-1]:
        x, y = pixels[row]
        if depth[row] > 0 and 0 <= x < WIDTH and 0 <= y < HEIGHT:
            frontmost[(x, y)] = row
    mask = Image.new("L", (WIDTH, HEIGHT))
    preview = Image.new("RGB", (WIDTH, HEIGHT), "#101f21")
    artist = ImageDraw.Draw(preview)
    for (x, y), row in frontmost.items():
        color = "#68e2cb" if is_table[row] else "#ff917d"
        artist.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
        if not is_table[row]:
            mask.putpixel((x, y), 255)

    mask_path = f"mask_{index}.png"
    image_path = f"view_{index}.png"
    mask.save(folder / mask_path)
    preview.save(folder / image_path)
    return {
        "width": WIDTH,
        "height": HEIGHT,
        "fx": FOCAL_LENGTH,
        "fy": FOCAL_LENGTH,
        "cx": WIDTH / 2,
        "cy": HEIGHT / 2,
        "c2w": pose.tolist(),
        "mask": mask_path,
        "image": image_path,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New folder to write the example into")
    folder = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=False)

    scene = make_scene()
    points = np.array([(sample.x, sample.y, sample.z) for sample in scene], dtype="<f4")
    is_table = np.array([sample.is_table for sample in scene])
    labels = np.full(len(scene), TABLE_ID, dtype="<i4")
    corners = {tuple(point): index for index, point in enumerate(points)}
    a, b, c, d = [corners[corner] for corner in [(-5, -2, 4), (5, -2, 4), (5, 2, 4), (-5, 2, 4)]]

    write_ply(folder / "cloud.ply", points, labels=labels)
    write_ply(folder / "mesh.ply", points, faces=((a, b, c), (a, c, d)))
    write_ply(folder / "surface.ply", points)
    np.savez(folder / "mesh_labels.npz", instance_id=labels, vertex_index=np.arange(len(scene)))
    views = [
        render_view(folder, points, is_table, index, pose)
        for index, pose in enumerate(camera_poses())
    ]
    (folder / "views.json").write_text(json.dumps({"views": views}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(points)} synthetic points and {len(views)} registered masks to {folder}")


if __name__ == "__main__":
    main()
