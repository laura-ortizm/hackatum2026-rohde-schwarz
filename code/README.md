# Shared tools (Task 1)

Run from the repo root. Data is found in `data/` or `vo_challenge/data/dataset_extracted/` (or set `HACKATUM_DATA`).

| Script | What |
|---|---|
| `evaluate.py out/<method>` | score seq01–10 with the official-style metric (mean pos mm, mean ori deg) |
| `make_submission.py out/<method> <team>` | validate seq11–20 and build `submission_task1_<team>.zip` |
| `export_euroc.py seq01` | data → EuRoC format + ORB-SLAM3 yaml (`--color` for DROID-SLAM) |
| `import_traj.py <file> seq01 <method>` | external tool output → `out/<method>/seq01.txt` (`--imu-frame` for ORB-SLAM3 inertial) |
| `baseline_gyro.py` | safety net: gyro orientation, zero position |
| `synth_ba_data.py seq01` | synthetic BA test case: real seq01 poses, fake 3D points, pixel noise, outliers, drifting init (5.7 mm / 0.38° before BA) |
| `imu_calib.py` | gyro bias + camera–IMU time offset per sequence (seq01–10) |
| `bundle_adjust.py` | global BA (Varvara + Carles) – stub |

Every method writes `out/<method>/seqXX.txt`, one pose per frame (`timestamp_ms tx ty tz qx qy qz qw`), never skipping frames.
Log results in `RESULTS.md`.
