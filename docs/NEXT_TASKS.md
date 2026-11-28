# Next tasks – Task 1 (TumTumSahur)

Shared context for every task below.

- Repo: https://github.com/laura-ortizm/hackatum2026-rohde-schwarz, branch **`feat/ba-backend`** (PR #3). Work on your own branch from it.
- Goal: 6DoF pose of the **left camera** for every frame of seq11–seq20. Poses are `T_world_from_cam`; output lines are `timestamp_ms tx ty tz qx qy qz qw` (scipy xyzw), metres, one line per frame with the exact timestamps of `timestamps.csv`. Never skip frames.
- Data: `data/seqXX/{left.mp4,right.mp4,imu.csv,timestamps.csv,calibration.json}`; seq01–10 also have `trajectory.txt` (reference). Images are rectified: fx = fy = 370.37, cx = 502.08, cy = 305.16, baseline 4.996 cm. IMU ~200 Hz, gyro in **deg/s**, accel in m/s², `imu_to_left_camera` maps IMU → camera.
- Score: `python code/evaluate.py out/<method>` on seq01–10 (replica of the official metric: positions aligned rigidly without scale, orientations aligned with one constant rotation, scored **independently**, mean per sequence then over sequences). Log every run in `RESULTS.md`.
- **Current best: hybrid_v3 = 1.980 mm / 0.1904°.** Per sequence ~1–2.3 mm except **seq10 (fast motion) = 5.90 mm / 0.45°**, which alone is 30 % of the position error. In the test set, **seq19 is fast like seq10** (rotation p95 27°/s, median track length 4 frames); the others are calm. Improving fast motion is the priority.
- Known facts: camera–IMU time offset differs per recording (−1 to −35 ms; `code/imu_calib.py` estimates it from any trajectory, no reference needed); gyro bias negligible; the reference has a tilt jump at ~1.2 s that we cannot reproduce (see `RESULTS.md`).
- Rules: never use reference data for seq11–20; keep runs deterministic; don't commit `data/`, `out/`, `submissions/`.

---

## Task A — Accelerometer in the bundle adjustment (A1: Carles, A2: Varvara) — ✅ DONE (hybrid_v4: 1.892 mm), see RESULTS.md

**Why.** The BA already uses the gyro (rotation between frames), which gave the biggest gain on seq10 (9.4 → 5.9 mm). The accelerometer is still unused. In fast or blurred segments the camera is weak; the accelerometer constrains **velocity and position** between keyframes, exactly where we lose accuracy.

The work is split in two parts that can run **in parallel**, joined by one interface (below). A1 is the IMU physics; A2 is the optimisation.

### Interface between A1 and A2
`code/imu_preint.py` (A1) provides
```python
preintegrate(seq, t_img_ms, kf_idx, td_ms, b_g=np.zeros(3), b_a=np.zeros(3)) -> list of dicts, one per keyframe pair i -> j:
    {"i": int, "j": int, "dt": float [s],
     "dR": (3,3), "dv": (3,), "dp": (3,),        # in the camera frame of keyframe i, lever arm already handled
     "cov": (9,9),                                 # covariance of (dtheta, dv, dp), from the noise model
     "J_bg": {"dR": (3,3), "dv": (3,3), "dp": (3,3)},   # first-order bias Jacobians (optional, for re-linearisation)
     "J_ba": {"dv": (3,3), "dp": (3,3)},
     "ok": bool}                                   # False if the interval is not fully covered by IMU data
gravity_init(seq, t_img_ms, R_world_cam) -> (3,)  # gravity vector in OUR world frame, |g| = 9.81
```
Until A1 is ready, A2 can test with **synthetic IMU** generated from the reference poses (see A2 step 1).

### A1 — IMU preintegration and noise model (owner: Carles)
Physics references: Solà §5.3.1 (IMU measurement model) and §4.6 (integration); Forster et al. 2017 / VINS-Mono "IMU pre-integration".
1. **Measurement model** in the camera frame: ω_c = R_ci ω_m, and for the accelerometer include the **lever arm** (IMU is 3.5 cm from the left camera, `imu_to_left_camera`): the camera's specific force differs by ω̇ × r + ω × (ω × r). Check whether it matters (it is small but our errors are ~mm).
2. **Preintegration** between keyframes i → j (midpoint rule, ~20 IMU samples per 3-frame span):
   ΔR_ij = Π Exp((ω − b_g)Δt), Δv_ij = Σ ΔR_ik (a_k − b_a)Δt, Δp_ij = Σ [Δv_ik Δt + ½ ΔR_ik (a_k − b_a)Δt²].
   Respect the per-sequence **time offset** `td` (`imu_calib.estimate_td_from_traj`) and mark intervals not fully covered by IMU data as `ok=False`.
3. **Noise model**: covariance propagation of (δθ, δv, δp) with the gyro/accelerometer noise densities (Solà appendix E). Estimate the densities **from the data**: on seq01–10, compare the preintegrated Δv, Δp with those of the reference trajectory (finite differences of the reference positions → velocities). The spread of the residuals gives σ_a; the gyro one (σ = 0.01° per frame) is already known from the BA sweep.
4. **Gravity**: `gravity_init` = mean of the accelerometer rotated into our world frame with the VO poses (hand motion averages out over 20 s), scaled to 9.81 m/s².
5. **Validation (report in RESULTS.md):** on seq01–10, the preintegrated Δp over a 3-frame span vs the reference: residual RMS in mm. If it is not clearly below our camera error per span, the accelerometer will not help and we stop here.

### A2 — IMU terms in the bundle adjustment (owner: Varvara)
In `code/bundle_adjust.py` (class `StereoBA`, `run_ba`):
1. **Synthetic IMU test first**: extend `code/synth_ba_data.py` to also write ΔR, Δv, Δp between keyframes computed from the reference poses (+ noise), so the BA can be tested before A1 finishes.
2. **New unknowns**: velocity v_k per keyframe (3), gravity direction (2 DoF, magnitude fixed at 9.81), optionally one accelerometer bias b_a for the whole sequence (3).
3. **Residuals** per keyframe pair (whitened with the Cholesky factor of `cov` from A1):
   r_v = R_iᵀ(v_j − v_i − g Δt_ij) − Δv_ij,  r_p = R_iᵀ(p_j − p_i − v_i Δt_ij − ½ g Δt_ij²) − Δp_ij.
   The rotation residual r_R already exists (gyro terms, σ = 0.01° per frame); with A1 it can switch to ΔR_ij from `preintegrate`.
4. **Solver**: the Schur complement still eliminates the points; v_k, g and b_a join the dense pose block (it grows from 6 to 9 unknowns per keyframe, + 5). Jacobians can start numerical (finite differences on the IMU block only) and be made analytic later. Watch the gauge: with gravity in the problem, the yaw about gravity and the position stay free (fix the anchor pose as now).
5. **Initialise** v_k from finite differences of the VO positions.

**Test (both).** First seq10: `python code/run_ba_tracks.py out/esteban_runs/v2 ba_imu --keyframe-every 3 --sigma-gyro-deg 0.01 --seqs seq10`, then seq01–10.
**Success:** seq10 clearly below 5.9 mm, mean below 1.98 mm, no calm sequence worse by more than ~0.05 mm. Then rerun on seq11–20 and rebuild hybrid (see `README.md`, "how to reproduce").

---

## Task B — Front-end for fast motion (owner: Esteban)

**Why.** In fast sequences (seq10, seq19) tracks are short: median 4 frames (8 in calm ones), obs/frame min 39. The BA can only remove drift if the same point is seen in many frames. Longer, denser tracks in fast motion = less error where it matters most.

**What to try** (in `vo_challenge/`, everything configurable with `--set`):
1. **Large motion**: more pyramid levels (`lk_levels` 3 → 4–5) and/or larger `lk_window`; use the gyro-predicted position as the KLT initial guess for every track (you already do this for the pose; check it is used for the exported tracks too).
2. **Re-identify lost points instead of re-creating them**: when a track is lost and later a new corner appears close to the reprojection of an existing local-map point, match descriptors (e.g. ORB/BRIEF on the patch) and **keep the old point id**. This makes tracks longer without new detections. (A post-hoc version in `code/merge_tracks.py` was neutral, so doing it inside the tracker, with the local map, is the better place.)
3. **Blurred frames**: relax `track_max_forward_backward_error_px` / spawn quality only when the gyro rate is high, rather than dropping tracks.
4. More tracks exported for the BA (`track_cell_quota`, `track_min_distance_px`); v4 (grid 7×10, quota 14) was worse as VO but useful in the orientation ensemble.

**How to judge** (the BA, not the VO alone, is what we submit):
```
python vo_challenge/benchmark.py --data-dir <data> --output-root out/esteban_runs --run-name <name> --first 1 --last 20 --set ...
python code/run_ba_tracks.py out/esteban_runs/<name> ba_<name> --keyframe-every 3 --sigma-gyro-deg 0.01 --seqs seq01 ... seq20
python code/evaluate.py out/ba_<name>
```
Also report track-length median / p90 and obs/frame min for seq10 and seq19.
**Success:** `ba_<name>` on seq10 below 5.9 mm with the mean over seq01–10 not worse than 1.98 mm. Keep the run deterministic and run all 20 sequences (the test set needs them).

---

## Task C — ORB-SLAM3 stereo-inertial as an independent method (owner: Laura)

**Why.** A second, independent system gives (1) a check on our numbers and (2) diversity for the ensemble: averaging methods with different errors already improved orientation from 0.2004° to 0.1904°. ORB-SLAM3 stereo-inertial is also the open-source system closest to how the ZED SDK (which probably produced the reference) works.

**Steps.**
1. Build ORB-SLAM3 (v1.0) in WSL2 Ubuntu or Docker.
2. Export each sequence: `python code/export_euroc.py seqXX` → `export/seqXX/` with EuRoC folders (`mav0/cam0`, `cam1`, `imu0` in rad/s), `times.txt` (ns) and `orbslam3_stereo.yaml` (`Camera.type: "Rectified"`, `Stereo.b`, `IMU.T_b_c1` = pose of the left camera in the IMU frame). ~26 s and ~260 MB per sequence.
3. **Time offset**: ORB-SLAM3 does not estimate it, and it differs per recording. Shift the IMU timestamps by the offset from `code/imu_calib.py` (`estimate_td_from_traj` on our VO trajectory `out/esteban_v2/seqXX.txt`) before running: an IMU sample stamped `t` belongs to image time `t − td`. Add a `--td-ms` option to `export_euroc.py` for this.
4. Tune `IMU.NoiseGyro/NoiseAcc/GyroWalk/AccWalk` (the yaml has generic values) and `ORBextractor.nFeatures` (try 1500–2500).
5. Run `stereo_inertial_euroc` (and plain `stereo_euroc` for comparison). Use the **frame** trajectory (`f_*.txt`, every frame), not the keyframe one. In inertial mode it is the **IMU (body) pose**, so convert with
   `python code/import_traj.py <f_file> seqXX orbslam3_si --imu-frame` (plain stereo: without `--imu-frame`). The importer detects the time unit and interpolates missing frames.
6. ORB-SLAM3 is not deterministic: run each sequence 3 times, keep all runs (`orbslam3_si_r1`, `_r2`, …).
7. Score: `python code/evaluate.py out/orbslam3_si`. Then test it in the ensemble:
   `python code/ensemble.py ens_test esteban_v2 esteban_v5 ba_kf3_g0.01 ba_v4_g0.01 orbslam3_si` and evaluate.

**Success:** any of (a) ORB-SLAM3 alone better than 1.9 mm or 0.19°; (b) adding it to the ensemble lowers position or orientation on seq01–10 in most sequences. All 20 sequences must be run for it to be usable in the submission.

**Plugging the result in (ready):** once all 20 sequences are in `out/orbslam3_si/`, run
`python code/try_external.py orbslam3_si` (evaluates it and tests it in the position and orientation ensembles,
counting how many sequences improve) and `--build` to rebuild the submission only if it improves consistently
(lower mean AND at least 7/10 sequences better).
