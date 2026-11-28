# hackatum2026-rohde-schwarz
Camera trajectory estimation and portable radar applications

## Stereo visual odometry

The front end estimates the left camera's position and orientation from the challenge stereo videos.
It runs on a CPU and streams one stereo pair at a time. The gyroscope only guides feature tracking
and bridges failed visual steps; there is no Kalman filter or global back-end optimization.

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
off per-frame logs. `--no-imu` ignores the gyroscope, and `--set key=value` (repeatable)
overrides any field of `StereoVOConfig` in `vo_challenge/config.py`, for example
`--set use_keyframes=false`.

To evaluate several sequences in parallel and print a summary table, run the benchmark. It
writes each sequence to `vo_challenge/output/<run-name>/<seq>/` and accepts the same
`--set` and `--no-imu` options.

```bash
python vo_challenge/benchmark.py --data-dir /path/to/dataset --run-name my_run
python vo_challenge/benchmark.py --data-dir /path/to/dataset --run-name my_run --compare baseline_main --summary-only
```

The default output root is `vo_challenge/output`. A run writes to a subdirectory named after
its sequence. Use different output roots to retain multiple runs of the same sequence.
The default dataset and output folders are ignored by Git.

### How a pose is estimated

1. Read the left and right frames at the same index and attach the corresponding
   `timestamp_ms` from the CSV. The dataset provides rectified images, so the same point
   should appear on nearly the same image row in both cameras. The loader reads and validates
   each sequence's own calibration.
2. Convert both images to grayscale and apply mild CLAHE (local contrast equalization), which
   brings out texture on dark clothing and skin.
3. Divide the left image into a 6×8 grid and detect Shi–Tomasi corners in each cell, then refine
   them to subpixel accuracy with `cornerSubPix`. A corner is a small patch with distinct
   brightness changes in two directions, which helps it stay identifiable between images.
   The grid spreads the selected corners across the image.
4. Search along the matching row in the right image with normalized cross-correlation on a
   patch sampled at the exact subpixel corner. Then refine the match with a one-dimensional
   Lucas–Kanade step along the row, which avoids the integer bias of the correlation peak.
   The horizontal shift, called disparity, is `d = x_left - x_right`. Depth is
   `Z = fx * baseline_m / d`. Since the baseline is in meters and `fx` and `d` are in pixels,
   `Z` is in meters. Discard ambiguous matches and depths outside 0.15–8 m.
5. These stereo points form a keyframe. Each following frame is tracked against the keyframe
   rather than only against the previous frame, which keeps drift from accumulating at every
   frame. Pyramidal Lucas–Kanade optical flow finds the keyframe points in the current left
   image. The gyroscope rotation between the two frames predicts where each point moved
   (`H = K R^T K^-1`), which keeps tracks alive during fast wrist turns. Tracks that fail to
   return to the starting point when tracked backwards are discarded.
6. Use OpenCV PnP with RANSAC to find the pose that projects the keyframe's 3D points onto
   their new pixels, then polish it with Levenberg–Marquardt on the inliers.
7. Refine the pose jointly with each point's inverse depth, using the keyframe disparity and the
   current left and right pixels, with a robust Huber loss. Points beyond a few meters have
   uncertain depth with the 5 cm baseline, and in this formulation they mainly constrain
   rotation.
8. Start a new keyframe when too few keyframe points remain tracked or the camera moved or
   turned too far. If a step fails validation, re-anchor on the previous frame and retry once.
   If it still fails, emit the gyroscope rotation with a damped constant-velocity translation,
   mark the step untrusted, and start a new keyframe so tracking can resume.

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
| `detected_features`, `stereo_matches`, `valid_3d_points` | `(N,)` | Counts from the reference stereo pair, which is the active keyframe |
| `tracked_features`, `inlier_ratio` | `(N,)` | Accepted forward/backward tracks and the fraction of them kept after RANSAC and refinement |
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
no previous frame. A failed step after initialization also has `trust_vo=False`. Its
step carries the gyroscope rotation (or a damped copy of the previous rotation when no IMU
sample covers the interval) and half of the previous translation. A back end should treat
these steps as low-confidence predictions.

The world axes are those of the first rectified left camera. Camera X points right,
Y down, and Z forward. The IMU timestamps share the camera CSV time base.
The loader retains IMU samples in the raw `timestamp_ms, ax, ay, az, gx, gy, gz`
column order and calibration gives `T_left_camera_from_imu`. Acceleration is in
m/s² and gyroscope readings are in degrees/s. Use the timestamps to associate
measurements with frame intervals and check IMU coverage at each interval boundary.
The IMU stream ends slightly before the last camera timestamp in these recordings, so
`vo_challenge/imu.py` holds the final gyroscope sample over that short gap. The integrated
gyroscope rotation matches the ground-truth frame-to-frame rotation to about 0.02° per frame.
Accelerometer data is not used.

### Evaluation

For `seq01`–`seq10`, `metrics.json` reports position and angular errors after one
best-fit rotation and translation per run. The same alignment rotation applies to
the camera orientations and the position scale stays fixed. Angular metrics are
omitted when the fitted position alignment cannot determine a unique rotation.
The exported poses are the raw front-end estimates. The metrics are for local
comparison with ground truth.

Full runs of `seq01`–`seq10` with `benchmark.py` give the following rigid-aligned errors.
`frame-to-frame` is the earlier front end, which tracked each frame only against the previous one.

| Front end | Mean position RMSE | Median position RMSE | Mean orientation error | Failed steps |
| --- | --- | --- | --- | --- |
| frame-to-frame | 25.1 mm | 20.2 mm | 5.26° | 22 |
| keyframe local map (current) | 2.6 mm | 1.7 mm | 0.79° | 1 |

`seq10`, the fastest sequence, accounts for most of the remaining error (10.2 mm).

For submission, use full runs of `seq11`–`seq20`. Rename each sequence's
`trajectory.txt` to its sequence name, such as `seq11.txt`, and put the ten text
files at the root of `submission_task1_<team_name>.zip`. The presentation goes
in a separate `pitch_task1_<team_name>.zip`.

## Current best submission (hybrid_v6): how to reproduce
```
python vo_challenge/benchmark.py --data-dir <data> --output-root out/esteban_runs --run-name v2 --first 1 --last 20
python vo_challenge/benchmark.py ... --run-name v4 --set grid_rows=7 --set grid_columns=10 --set track_cell_quota=14
python vo_challenge/benchmark.py ... --run-name v5 --set corner_min_distance=6 --set track_min_distance_px=7 --set local_map_keyframes=3
# copy out/esteban_runs/<run>/seqXX/trajectory.txt -> out/esteban_<run>/seqXX.txt
python code/run_ba_tracks.py out/esteban_runs/v2 ba_kf3_g0.01 --keyframe-every 3 --sigma-gyro-deg 0.01 --seqs seq01 ... seq20
python code/run_ba_tracks.py out/esteban_runs/v4 ba_v4_g0.01  --keyframe-every 3 --sigma-gyro-deg 0.01 --seqs seq01 ... seq20
python code/ensemble.py ens_ori_D esteban_v2 esteban_v5 ba_kf3_g0.01 ba_v4_g0.01
python code/run_ba_tracks.py out/esteban_runs/v2 ba_acc_kf2 --keyframe-every 2 --sigma-gyro-deg 0.01 --accel --sigma-a 0.02 --seqs seq01 ... seq20
# Esteban's Task B tracks: run vo_challenge/benchmark.py from branch feat/esteban-task-b-fast-motion with --run-name fast_b
python code/run_ba_tracks.py out/esteban_runs/fast_b ba_fastb_kf2acc --keyframe-every 2 --sigma-gyro-deg 0.01 --accel --sigma-a 0.02 --seqs seq01 ... seq20
python code/ensemble.py ens_pos_v2fb ba_acc_kf2 ba_fastb_kf2acc
python code/combine.py ens_pos_v2fb ens_ori_D hybrid_v6
python code/make_submission.py out/hybrid_v6 TumTumSahur
```

## Independent stereo-inertial SLAM

See the [Task C runbook](docs/ORB_SLAM3.md) for the pinned ORB-SLAM3 build, repeated runs, and ensemble comparison.
