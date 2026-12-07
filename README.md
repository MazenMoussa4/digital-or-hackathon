# The Digital OR

**First place overall · Team Miras · MedTech Hackathon 2026**

Our team built a digital twin of an operating room at Research Campus STIMULATE in Magdeburg. The prototype combined a Gaussian splat for a navigable view, segmented 3D geometry for inspecting equipment, and a simulated cart for exploring routes through the room. [Hackathon overview](https://www.ga.ovgu.de/grs/en/News/Events%2Bin%2BMagdeburg/Hackathon%2B_%2BMedTech%2Band%2BMore-p-6347.html)

[Browse the original Team Miras source code](scripts/) · [Open the project showcase](https://mazenmoussa4.github.io/digital-or-hackathon/)

## The original hackathon code

The source in [`scripts/`](scripts/) comes from [Team Miras's final submission](https://github.com/medtech-hck-stimulate-2026/challenge-03-miras/tree/6cb0e9b/scripts) and is published here with the team's permission. It covers photo preparation, COLMAP/GLOMAP camera registration, Gaussian splatting, point-cloud and mesh processing, segmentation, alignment, and ROS 2 simulation.

| Stage | Entry points |
| --- | --- |
| Prepare images and estimate camera poses | [Mask generation](scripts/make_masks.py) · [COLMAP/GLOMAP scripts](scripts/portable/colmap/) |
| Train Gaussian splats and reconstruct geometry | [Training wrappers](scripts/methods/) · [Depth fusion](scripts/demo_fuse.py) |
| Segment and align the scene | [Open3D segmentation](scripts/seg_open3d.py) · [Table refinement](scripts/tools/refine_table.py) · [Alignment](scripts/tools/align.py) |
| Explore the room and simulate the cart | [Studio viewer](scripts/web/studio.html) · [Occupancy map](scripts/tools/make_map.py) · [ROS 2 nodes and launch configuration](scripts/ros/) |

### Run the original room viewer with generated geometry

With Python 3.10+ and a browser, run these commands from a fresh clone. The generated room uses the team's primitive robot description, supplied in [`assets/robot/`](assets/robot/).

```sh
git clone https://github.com/MazenMoussa4/digital-or-hackathon.git
cd digital-or-hackathon
python -m pip install numpy
python scripts/tools/make_mock.py
python scripts/tools/align.py data/recon/scene_raw.ply release/tutorial --objects data/seg/objects_raw.json --robot assets/robot --table-length 2
python -m http.server 8000 --bind 127.0.0.1
```

Open the [local room viewer](http://127.0.0.1:8000/scripts/web/studio.html?release=../../release/tutorial/). The viewer loads rendering libraries from a CDN. See the [original pipeline guide](scripts/README.md) for GPU training dependencies and cluster paths. For a new capture, supply your own images and metric calibration. The public release omits the original room data, its three calibration JSON files, the presentation, and the KUKA CAD meshes. The [upstream license notices](third-party/) apply to the bundled dependency patches.

## My contribution

I worked on refining the operating-table label on the point cloud and mesh. The baseline grouped the table with nearby equipment. I used annotated images and their camera poses to project candidate 3D points into multiple views. A depth check estimated whether each point was visible from that camera. Reassigning a point to unknown required agreement from more than one view. I compared the result with the original labels and inspected where the proposed changes appeared.

The same equipment can look very different from opposite sides, and a point hidden behind an object can project inside its image mask. That made visibility an important part of deciding which observations to trust.

## Run the full refinement pipeline

[refine_table.py](refine_table.py) is a standalone adaptation of the table-refinement script. It projects a point cloud and mesh vertices through calibrated pinhole cameras, checks visibility against the scene cloud, and updates the chosen instance label from multi-view evidence. The example generator supplies a scene and camera annotations so the complete pipeline can run without the hackathon data.

```sh
python -m pip install numpy pillow
python make_refinement_example.py synthetic_input
python refine_table.py synthetic_input synthetic_result --cell-size 1 --depth-tolerance 0.05
```

The result folder contains an updated cloud, mesh-vertex labels and review overlays where red marks an exclusion region. The label `-1` means unknown. Keep pairing the new mesh label array with the original mesh because vertex order defines the mapping. The tool requires a new output directory.

To run it on your own scene, provide the following files in the input folder. Geometry and camera poses should use the same coordinate system.

| Input | Format |
| --- | --- |
| `cloud.ply` | Binary little-endian PLY with vertex positions `x`, `y` and `z` and a signed integer `instance_id`. |
| `mesh.ply` | Binary little-endian PLY with mesh vertices. The refinement uses their positions. |
| `surface.ply` | Binary little-endian PLY containing the complete scene samples used to estimate visibility. |
| `mesh_labels.npz` | One signed integer `instance_id` per mesh vertex, in vertex order. |
| `views.json` | A `views` list with image dimensions `width` and `height`, intrinsics `fx`, `fy`, `cx` and `cy`, and a 4 × 4 OpenCV camera-to-world matrix `c2w`. Each view specifies a relative `mask` PNG path and optionally an `image` path for a review overlay. |
| Exclusion masks | A grayscale PNG matching each camera’s dimensions. Nonzero pixels mark observations outside the target object. Black leaves the label undecided. |

`--target-id` chooses the label to refine and defaults to `16`. The depth check uses `--cell-size` in pixels and `--depth-tolerance` in scene units. The label changes only when at least `--min-views` cameras agree, with a default of two.

## Run the synthetic demo

This standalone Python demo illustrates the same visibility problem on generated geometry. It compares the initial table label, mask voting, and mask voting with a depth check. The scene generator supplies known labels so the script can report precision and recall directly.

```sh
python demo.py
```

In this example, the initial cluster mislabels all 12 stand points as table. Plain mask voting removes the stand but also drops seven real table points hidden behind it. Checking visibility preserves those table points.

| Method | True table points kept | Stand points mislabeled as table | Table points missed |
| --- | ---: | ---: | ---: |
| Initial cluster | 71 | 12 | 0 |
| Mask votes | 64 | 0 | 7 |
| Mask votes with a depth check | 71 | 0 | 0 |

The synthetic experiment uses ideal masks and depth from the generator. These scores describe the generated scene. The hackathon used registered photographs and an existing reconstruction.

## Credits

Team Miras developed The Digital OR for the BEC Medical challenge at Research Campus STIMULATE. This portfolio presents the team project and describes my individual contribution above.
