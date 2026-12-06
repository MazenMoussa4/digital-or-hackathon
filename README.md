# The Digital OR

**First place overall · Team Miras · MedTech & More Hackathon 2026**

Our team built a digital twin of an operating room at Research Campus STIMULATE in Magdeburg. The prototype combined a Gaussian splat for a navigable view, segmented 3D geometry for inspecting equipment, and a simulated cart for exploring routes through the room. [Hackathon overview](https://www.ga.ovgu.de/grs/en/News/Events%2Bin%2BMagdeburg/Hackathon%2B_%2BMedTech%2Band%2BMore-p-6347.html)

[Open the interactive project showcase](https://mazenmoussa4.github.io/digital-or-hackathon/)

## My contribution

I worked on refining the operating-table label on the point cloud and mesh. The baseline grouped the table with nearby equipment. I used annotated images and their camera poses to project candidate 3D points into multiple views. A depth check estimated whether each point was visible from that camera. Reassigning a point to unknown required agreement from more than one view. I compared the result with the original labels and inspected where the proposed changes appeared.

The same equipment can look very different from opposite sides, and a point hidden behind an object can project inside its image mask. That made visibility an important part of deciding which observations to trust.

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

The Digital OR was a Team Miras project. This personal showcase describes my contribution and provides an independently generated example.
