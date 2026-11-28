# Work overview – Task 1 (TumTumSahur)

Best submission: **hybrid_v3 — 1.980 mm / 0.1904° mean error on seq01–seq10** (official-style metric).
Pipeline: stereo VO front-end → global stereo bundle adjustment with gyro terms → ensemble of orientations.

```
images ─► front-end (Laura, Esteban) ─► tracks.npz ─► bundle adjustment (Varvara) ─► positions
                                             ▲                    ▲
                                   gyro + time offset (Carles) ───┘
VO runs + BA runs ─► orientation ensemble (Varvara) ─► combine + validate + zip (Carles) ─► submission
```

## Repository map

| Branch | Content |
|---|---|
| `main` | Laura's first stereo VO |
| `feat/esteban-stereo-boost` | Esteban's improved front-end (`vo_challenge/`) |
| `shared-eval-tools` | First version of the shared tools (PR #1) |
| **`feat/ba-backend`** | Everything: front-end + back-end + results (latest) |

---

## Varvara – optimisation back-end (mathematics)

| File | What it does |
|---|---|
| `code/bundle_adjust.py` | **Global stereo bundle adjustment.** Unknowns: every camera pose and every 3D point. Minimises the reprojection error in the left and right image (pixels). Levenberg–Marquardt with analytic Jacobians (right perturbation on SO(3)), Schur complement (points eliminated, dense 6N×6N system in the poses), Huber robust loss via IRLS, best-observed frame fixed (gauge), calibration fixed (scale). Keyframes every 3rd frame; the other frames are refined with **motion-only BA** (iterative stereo PnP with the points fixed). Also hosts the gyro and motion-prior residuals. |
| `code/synth_ba_data.py` | **Synthetic test case**: real seq01 poses, invented 3D points, 0.3 px noise, 3 % outliers, drifting initial guess. BA brings 5.67 mm → 0.18 mm, which validates the solver. |
| `code/ensemble.py` | **Averaging several runs**: rigid alignment of each run (Kabsch), mean of positions, chordal mean of rotations (projection onto SO(3)). Gives the final orientation (4 runs, better in 8/10 sequences). |
| `code/avg_orient.py` | Geodesic average of two orientation estimates: R = R_A Exp(w Log(R_A⁻¹ R_B)). |
| `code/smooth_traj.py` | **Motion prior** (Tikhonov on second differences = acceleration), λ chosen by leave-one-out cross-validation. Result: no gain, the errors are drift, not jitter. |
| `code/merge_tracks.py` | Merging tracks of the same physical point (3D proximity + SIFT descriptor + reprojection check), to create long-range constraints. Result: neutral. |
| `docs/ba_explanation.tex` | Write-up of the BA: cost function, projection model, robust loss, gyro terms, plan. |

Key results: BA engine verified on synthetic data; Huber 1σ better than 3σ; keyframes every 3rd frame as good as all frames and 5–7× faster; ensemble of orientations 0.2004° → 0.1904°.

## Carles – IMU, evaluation and submission (physics)

| File | What it does |
|---|---|
| `code/imu_calib.py` | **Gyro calibration.** Integrates the gyro (deg/s → rad/s, IMU → camera frame) and compares its frame-to-frame rotations with a trajectory. Finds the **camera–IMU time offset per recording** (−1 to −35 ms, different in each) and the gyro bias (< 0.1°/s, negligible). Works with our own VO, so it is usable on seq11–20 without reference. |
| Gyro terms in `bundle_adjust.py` / `run_ba_tracks.py` | The gyro as a second witness of the rotation: residual Log(ΔR_gyroᵀ R_kᵀ R_{k+1}), increments composed between keyframes, σ = 0.01° per frame (σ grows like √n over a span). **Biggest single gain: fast seq10 from 9.4 → 5.9 mm and 0.74 → 0.46°**; calm sequences unchanged. |
| `code/fuse_gyro_rot.py` | Gyro + VO fusion for orientation only (sparse linear least squares). Result: no gain on its own. |
| `code/zed_init_tilt.py` | Analysis of the reference: found the **start-up tilt jump** (0.3–1.8° for the first ~1.2 s, then a sudden correction about the horizontal axes = ZED SDK gravity refinement). An accelerometer model could not predict its size. |
| `code/baseline_gyro.py` | Safety-net submission: gyro-only orientation (0.36°), zero position. |
| `code/evaluate.py` | **Replica of the organisers' metric**: nearest-timestamp matching within 1 ms, carry-forward, rigid alignment of positions, constant left rotation for orientations, mean per sequence then over sequences. Audited twice. |
| `code/make_submission.py` | Validates seq11–20 (8 values per line, one pose per frame, exact timestamps) and builds the flat zip. |
| `code/combine.py` | Positions from one method + orientations from another (the metric scores them independently). |
| `RESULTS.md` | Every experiment with its result and decision. |

Key findings: per-recording time offset; reference start-up jump; reference in sync with images (time shift optimum 0 ms); no global scale correction justified; seq19 in the test set is fast like seq10.

## Shared infrastructure

| File | What it does |
|---|---|
| `code/common.py` | Paths, loading of timestamps / IMU / calibration / reference, trajectory writer. |
| `code/run_ba_tracks.py` | Runs the whole back-end on the front-end's `tracks.npz` for many sequences in parallel. |
| `code/export_euroc.py`, `code/import_traj.py` | Convert data to EuRoC format (ORB-SLAM3/Basalt) and external outputs back to ours. |

## Front-end (Laura, Esteban) – `vo_challenge/`
Stereo visual odometry: grid corners, sub-pixel stereo matching, LK tracking with forward-backward check, keyframes with a local map, PnP + RANSAC + LM refinement, gyro-guided tracking, and export of persistent tracks (`tracks.npz`) for the BA.

## Results summary (seq01–seq10)

| Version | Pos (mm) | Ori (°) |
|---|---|---|
| Gyro only (safety net) | 144.0 | 0.364 |
| Front-end VO | 2.475 | 0.2145 |
| + BA positions | 2.345 | 0.2145 |
| + gyro in the BA, two orientations averaged | 1.980 | 0.2004 |
| **+ orientation ensemble of 4 runs (hybrid_v3)** | **1.980** | **0.1904** |

## How to reproduce
See the end of `README.md` ("Current best submission (hybrid_v3): how to reproduce").
