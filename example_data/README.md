# Example sequences

Each scene contains four matched frames from `seq-01` of the
[7Scenes dataset](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/):

| Scene | Frame IDs |
| --- | --- |
| `chess` | 000010, 000110, 000150, 000210 |
| `redkitchen` | 000000, 000213, 000463, 000899 |

- `image/*.color.png`: RGB images at 640×480.
- `depth/*.depth.proj.png`: projected depth in uint16 millimeters; 0 and 65535 are invalid.
- `pose/*.pose.txt`: native 4×4 camera-to-world matrices, with translations in meters.
- `intrinsics.txt`: 3×3 calibration matrix at the source image resolution, using
  `fx=525, fy=525, cx=320, cy=240`, consistent with this repository's 7Scenes loader.
  This is an approximate calibration convention, not a measured RGB calibration;
  the original dataset does not provide calibrated RGB intrinsics.

The depth and poses come from the same source sequence as the RGB frames. These
are ground-truth geometry inputs supplied as clean priors for the demo. They do
not demonstrate robustness to estimated or corrupted priors.

Run from the repository root:

```bash
bash bash_scripts/inference_robust3r.sh \
  --images-dir example_data/chess/image \
  --depths-dir example_data/chess/depth \
  --poses-dir example_data/chess/pose \
  --intrinsics example_data/chess/intrinsics.txt \
  --scenario rgb_depth_poseintr --prefix-lengths 4 --save-predictions \
  --output-dir eval_results/chess
```

The `--intrinsics` option accepts the matrix file above or inline `fx,fy,cx,cy`.
The same calibration is applied to every frame.

Replace `chess` with `redkitchen` for the other sequence. For RGB-only inference,
omit depth, pose, and intrinsics arguments and use `--scenario rgb_only`.

Source: Microsoft Research 7Scenes, *RGB-D Camera Relocalization* (Shotton et al.,
2013). Source sequence identifiers are retained here for attribution and provenance.


Copyright (c) Microsoft Corporation. All rights reserved. The example data retains
its [Microsoft Research noncommercial dataset license](LICENSE.rtf), separate
from the repository's code and model license. The projected depth files are a
prepared derivative of the source data; RGB images and pose matrices are copied
unchanged from the matching local 7Scenes sequences.
