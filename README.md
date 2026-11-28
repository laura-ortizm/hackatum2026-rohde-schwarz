# hackatum2026-rohde-schwarz
Camera trajectory estimation and portable radar applications

## Stereo visual odometry

The front end estimates the left camera's position and orientation from the challenge stereo videos.
It runs on a CPU, streams one stereo pair at a time, and works without the Kalman module, IMU
fusion, or back-end optimization.

### Setup and run

Use Python 3.10 or newer. On Ubuntu, from the repository root, create and activate a virtual
environment and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r vo_challenge/requirements.txt
```

On Windows PowerShell, use the virtual environment's Python directly.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r vo_challenge/requirements.txt
.\.venv\Scripts\python.exe vo_challenge/main.py --sequence seq01 --max-frames 100 --no-gui
```

The default dataset root is `vo_challenge/data/dataset_extracted`. If your dataset lives
elsewhere, pass the folder that directly contains `seq01` through `seq20`.

```bash
python vo_challenge/main.py --sequence seq01 --max-frames 100 --no-gui --debug --output-dir vo_challenge/output/smoke
python vo_challenge/main.py --sequence seq01 --data-dir /path/to/dataset --no-gui
python -m unittest discover -s vo_challenge -v
```

Omit `--max-frames` for a complete run. The program is always headless. Add `--debug` to
save an image of the first successful set of tracked inliers. Use `--log-every 0` to turn
off per-frame logs.

The default output root is `vo_challenge/output`. A run writes to a subdirectory named after
its sequence. Use different output roots to retain multiple runs of the same sequence.
The default dataset and output folders are ignored by Git.

### Compare bidirectional stereo matching

Enable `--stereo-cross-check` to search back from the matched right patch to the
left image and require a return within one pixel of the original corner. This test
runs on each candidate match before depth calculation. Compare two complete runs
of the same recording to measure its effect on pose accuracy and tracking.

```bash
python vo_challenge/main.py --sequence seq10 --output-dir vo_challenge/output/stereo-ab-control
python vo_challenge/main.py --sequence seq10 --output-dir vo_challenge/output/stereo-ab-reverse --stereo-cross-check
```

Use `metrics.json` for trajectory errors, failed steps, and processing time. The
`stereo_matches` column in `trajectory.csv` reports accepted matches from the
reference pair. A drop in matches can have several causes, including repeated
patterns, changes in visibility, and blur.

### How a pose is estimated

1. Read the left and right frames at the same index and attach the corresponding
   `timestamp_ms` from the CSV. The dataset provides rectified images, so the same point
   should appear on nearly the same image row in both cameras. The loader reads and validates
   each sequence's own calibration.
2. Divide the left image into a grid and detect Shi–Tomasi corners in each cell. A corner is a
   small patch with distinct brightness changes in two directions, which helps it stay
   identifiable between images. The grid spreads the selected corners across the image.
3. Search along the matching row in the right image. The horizontal shift, called
   disparity, is `d = x_left - x_right`. Depth is `Z = fx * baseline_m / d`. Since
   the baseline is in meters and `fx` and `d` are in pixels, `Z` is in meters.
   Discard ambiguous matches and depths outside 0.15–8 m.
4. Use pyramidal Lucas–Kanade optical flow to find the left-image points in the next
   left frame. A pyramid starts with smaller images to handle larger movement.
   Discard tracks that fail to return to the starting point when tracked backwards.
5. Use OpenCV PnP with RANSAC to find the pose that projects the previous frame's 3D
   points onto their new pixels. RANSAC tries fits from subsets of tracks and keeps matches
   that agree with the fitted pose. These agreeing matches are the inliers.
6. Invert the fitted transform before chaining it. If there are too few reliable tracks
   or the fit fails validation, emit an identity step and carry the last pose forward.
   Use the new stereo frame as the reference for the next pair so tracking can resume.

### Output and handoff

Each sequence folder contains `vo_frontend_output.npz`, `trajectory.txt`,
`trajectory.csv`, `trajectory_plot.png`, and `metrics.json`.
`tracking_debug.png` is optional. The text trajectory has eight space-separated fields
with no header, in the order `timestamp_ms tx ty tz qx qy qz qw`. It keeps the
original timestamp text, reports position in meters, and uses unit XYZW quaternions.

Load the NPZ with NumPy. Here `N` is the number of processed stereo pairs, including
the first frame.

| Array | Shape | Meaning |
| --- | --- | --- |
| `timestamps` | `(N,)` | Frame times in milliseconds as float64 |
| `relative_transforms` | `(N, 4, 4)` | `T_previous_from_current` |
| `poses` | `(N, 4, 4)` | `T_world_from_camera` |
| `inliers` | `(N,)` | RANSAC inlier counts |
| `trust_vo` | `(N,)` | Boolean indicating that a motion estimate passed validation |
| `detected_features`, `stereo_matches`, `valid_3d_points` | `(N,)` | Counts from the reference stereo pair, which is the previous pair after initialization |
| `tracked_features`, `inlier_ratio` | `(N,)` | Accepted forward/backward tracks and the fraction of them accepted by RANSAC |
| `reprojection_error_px` | `(N,)` | Median pixel error of the accepted inliers, or `-1` when unavailable |
| `tracking_status` | `(N,)` | `INIT`, `TRACKING`, `LOW_TRACKS`, `PNP_FAILED`, `LOW_INLIERS`, or `INVALID_POSE` |

```python
import numpy as np

with np.load("vo_challenge/output/seq01/vo_frontend_output.npz", allow_pickle=False) as data:
    times_ms = data["timestamps"]
    steps = data["relative_transforms"]
    poses = data["poses"]
    good_steps = data["trust_vo"]

np.testing.assert_allclose(poses[1:], poses[:-1] @ steps[1:], atol=1e-12)
```

A transform named `T_destination_from_source` maps a point's coordinates from the
source frame into the destination frame. Here `poses[k] = poses[k-1] @ steps[k]`.
The `@` operator multiplies matrices. Read this product from right to left to map a
point from the current camera into the previous camera, then into the world frame.
The first pose and step are identity and `trust_vo[0]` is false because there is
no previous frame. A failed step after initialization also has `trust_vo=False`
and an identity step. The missing motion can bias the trajectory after that point.

The world axes are those of the first rectified left camera. Camera X points right,
Y down, and Z forward. The IMU timestamps share the camera CSV time base.
The loader retains IMU samples in the raw `timestamp_ms, ax, ay, az, gx, gy, gz`
column order and calibration gives `T_left_camera_from_imu`. Acceleration is in
m/s² and gyroscope readings are in degrees/s. Use the timestamps to associate
measurements with frame intervals and check IMU coverage at each interval boundary.
The IMU stream ends slightly before the last camera timestamp in these recordings.
IMU data is loaded for handoff and validation. The pose estimator uses only the two
camera streams.

### Evaluation

For `seq01`–`seq10`, `metrics.json` reports position and angular errors after one
best-fit rotation and translation per run. The same alignment rotation applies to
the camera orientations and the position scale stays fixed. Angular metrics are
omitted when the fitted position alignment cannot determine a unique rotation.
The exported poses are the raw front-end estimates. The metrics are for local
comparison with ground truth.

For submission, use full runs of `seq11`–`seq20`. Rename each sequence's
`trajectory.txt` to its sequence name, such as `seq11.txt`, and put the ten text
files at the root of `submission_task1_<team_name>.zip`. The presentation goes
in a separate `pitch_task1_<team_name>.zip`.
