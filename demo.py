"""Refine a synthetic operating-table label with votes from registered views."""

from collections import Counter
from dataclasses import dataclass
from math import cos, radians, sin


@dataclass(frozen=True)
class Sample:
    x: int
    y: int
    z: int
    is_table: bool


def make_scene():
    """Build a tabletop, four legs and a nearby stand with a base and a crossbar."""
    tabletop = {(x, y, 4) for x in range(-5, 6) for y in range(-2, 3)}
    legs = {(x, y, z) for x in (-4, 4) for y in (-2, 2) for z in range(4)}
    table = tabletop | legs
    stand = {(4, 3, z) for z in range(8)}
    stand |= {(x, 3, 0) for x in range(3, 6)}
    stand |= {(x, 3, 7) for x in range(3, 6)}
    return [Sample(*point, True) for point in sorted(table)] + [
        Sample(*point, False) for point in sorted(stand)
    ]


def project(scene, angle):
    """Project into an orthographic image and retain depth toward the camera."""
    heading = radians(angle)
    right_x, right_y = sin(heading), -cos(heading)
    front_x, front_y = cos(heading), sin(heading)
    return [
        (
            (round(right_x * p.x + right_y * p.y), p.z),
            front_x * p.x + front_y * p.y,
        )
        for p in scene
    ]


def render_annotations(scene, projection):
    """Simulate an ideal image mask and depth image using the visible samples."""
    front = {}
    for sample, (pixel, depth) in zip(scene, projection):
        if pixel not in front or depth > front[pixel][0]:
            front[pixel] = (depth, sample.is_table)
    return front


def collect_votes(scene, angles):
    """Count outside-table observations, with and without a visibility check."""
    all_votes = Counter()
    visible_votes = Counter()
    for angle in angles:
        projection = project(scene, angle)
        annotations = render_annotations(scene, projection)
        for index, (pixel, depth) in enumerate(projection):
            front_depth, front_is_table = annotations[pixel]
            if front_is_table:
                continue
            all_votes[index] += 1
            if abs(front_depth - depth) < 1e-8:
                visible_votes[index] += 1
    return all_votes, visible_votes


def report(name, scene, retained):
    correct = sum(scene[index].is_table for index in retained)
    false_table = len(retained) - correct
    missed_table = sum(sample.is_table for sample in scene) - correct
    precision = correct / len(retained) if retained else 0
    recall = correct / (correct + missed_table)
    print(
        f"{name:<24} {correct:>11} {false_table:>11} "
        f"{missed_table:>11} {precision:>10.1%} {recall:>9.1%}"
    )


def main():
    scene = make_scene()
    angles = (70, 90, 110, 180, 270, 0)
    min_views = 2
    # The initial cluster wrongly assigns every tabletop and stand sample to the table.
    baseline = set(range(len(scene)))
    all_votes, visible_votes = collect_votes(scene, angles)
    naive = {index for index in baseline if all_votes[index] < min_views}
    depth_gated = {index for index in baseline if visible_votes[index] < min_views}

    print(f"Synthetic scene: {len(scene)} points, {len(angles)} annotated views")
    print(f"Remove the table label when at least {min_views} views vote against it.\n")
    print(
        f"{'Method':<24} {'True table':>11} {'False table':>11} "
        f"{'Missed':>11} {'Precision':>10} {'Recall':>9}"
    )
    report("Initial cluster", scene, baseline)
    report("Mask votes only", scene, naive)
    report("Depth-gated mask votes", scene, depth_gated)


if __name__ == "__main__":
    main()
