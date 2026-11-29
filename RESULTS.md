# Results on seq01–seq10

Mean error over seq01–10 (`python code/evaluate.py out/<method>`). Lower is better.

| Method | Who | Settings / notes | Pos (mm) | Ori (deg) |
|---|---|---|---|---|
| gyro | Carles | gyro-only orientation, position = 0 (safety net) | 144.04 | 0.364 |
| esteban_stereo_boost_v1 | Esteban | keyframes + local map, sub-pixel stereo, gyro guidance, LM refine on | 2.37 | 0.215 |
| esteban_stereo_boost_v2 | Esteban | v1 + persistent BA tracks (`tracks.npz`) + healthy keyframe retention on fail | 2.29 | 0.210 |
| esteban_v2 (re-run here) | Esteban/Claude | same code, re-run on all 20 seqs (run-to-run variation, mostly seq10) | 2.475 | 0.2145 |
| ba_kf3_all | Claude | global stereo BA on Esteban's tracks, every 3rd frame + motion-only refine for the rest, Huber 1σ | **2.345** | 0.2414 |
| ba_kf3_h3 | Claude | as above, Huber 3σ | 2.391 | 0.2420 |
| hybrid_v1 | Claude | positions from ba_kf3_all + orientations from esteban_v2 (metric scores them independently) | 2.345 | 0.2145 |
| ba_kf3_g0.01 | Claude | keyframe BA **+ gyro terms** (σ = 0.01° per frame, composed between keyframes; time offset estimated from the VO per sequence) | 1.980 | 0.2128 |
| hybrid_v2 | Claude | positions from ba_kf3_g0.01 + orientation = 50/50 geodesic average of esteban_v2 and ba_kf3_g0.01 | 1.980 | 0.2004 |
| esteban_v4 / v5 | Claude | front-end variants: v4 grid 7×10 + track_cell_quota 14; v5 corner/track min distance 6/7 + local_map_keyframes 3 | 2.664 / 2.643 | 0.2212 / 0.1999 |
| ba_v4_g0.01 / ba_v5_g0.01 | Claude | BA + gyro on the variants | 2.048 / 2.348 | 0.2059 / 0.2181 |
| **hybrid_v3** | Claude | **positions from ba_kf3_g0.01; orientation = chordal mean of esteban_v2, esteban_v5, ba_kf3_g0.01, ba_v4_g0.01 (`ensemble.py`), better than hybrid_v2 in 8/10 seqs** | **1.980** | **0.1904** |
| **ba_fast_b** | Esteban | Task B tracks (`out/esteban_runs/fast_b`): KLT level 4, no gyro seed on the exported tracks, fast/blur gates, 2-frame coast, strict re-id. BA as below | **1.915** | 0.2124 |

## Experiments (seq01–10 unless noted)

| Question | Result | Decision |
|---|---|---|
| BA on synthetic seq01 (0.3 px noise, 3 % outliers) | 5.67 mm / 0.38° → 0.18 mm / 0.007° | BA engine is correct |
| All frames vs every 3rd frame (seq01) | 1.655 vs 1.652 mm; 200–250 s vs 30–45 s | keyframes every 3 |
| Minimum track length 10 (seq01) | 1.658 vs 1.655 mm | no effect |
| Huber threshold 1σ vs 3σ (all) | 2.345 vs 2.391 mm | 1σ |
| Outlier removal at 1.5 px + re-solve (seq01) | 1.676 vs 1.655 mm | not used |
| More iterations (60 vs 20, seq01) | identical | 20 is enough |
| Gyro terms inside BA (σ = 0.03°, seq01, calm) | 1.654 vs 1.655 mm | no gain on calm seqs |
| Gyro terms inside BA, seq10 (fast), σ sweep 0.001–0.3° | best σ = 0.01°: 9.38 → 5.90 mm, 0.74 → 0.46° | **use σ = 0.01°** (generalises: calm seqs unchanged) |
| Time offset for the gyro on seq10: VO estimate (−10.4 ms) vs other values | BA cost minimum at −10 ms (= VO estimate); reference error keeps falling up to +2 ms without physical reason | keep the VO estimate |
| Time shift of the whole trajectory vs reference | optimum 0 ms in 8–9/10 seqs | reference is in sync with images |
| Every frame / every 2nd frame with gyro (seq10) | 6.4–6.9 / 5.95 vs 5.90 mm | keep every 3rd |
| Orientation: 50/50 average of VO and BA+gyro | 0.2145 / 0.2128 → 0.2004° (leave-one-out weight 0.2069) | use w = 0.5 |
| Positions: average of VO and BA+gyro | 2.043 vs 1.980 mm | BA only |
| Merging tracks of the same physical point (3D + SIFT + reprojection check) | neutral with strict checks, harmful without | not used |
| Second identical front-end run | byte-identical (deterministic) | ensembles need different settings |
| Position ensembles (BA v2+v4, +v5) | 1.977 / 2.060 vs 1.980 mm | keep BA v2 positions |
| Orientation ensembles of VO/BA runs | best 0.1881 (2 runs, 6/10 seqs better), chosen 0.1904 (4 runs, 8/10 seqs better), all 6 runs 0.1931 | use the 4-run mean (most consistent) |
| Gyro + VO orientation fusion (cross-validated λ) | 0.2145 → 0.2145° (leave-one-out) | no gain |
| Motion-prior smoothing of positions (cross-validated λ) | 2.475 → 2.470 mm | no gain (errors are drift, not jitter) |
| Camera–IMU time offset from VO vs from reference | agree within ~1–6 ms | usable on seq11–20 |
| Gyro bias | < 0.1°/s | ignore |
| Global scale correction | scale varies 0.989–1.008 per seq | not justified |

## Findings about the reference
- Time offset camera–IMU differs per recording (−1 to −35 ms).
- **Start-up tilt jump**: in 8/10 sequences the reference orientation is tilted by 0.3–1.8° (about horizontal axes only) for the first 34–43 frames (~1.1–1.4 s), then jumps to the corrected tilt within 1–3 frames (ZED SDK gravity refinement). A simple accelerometer model does not predict its size, so we do not try to mimic it.
- seq10 (fast motion) dominates the mean position error (~9–10 mm vs 1–2 mm for the others).
- In the test set, **seq19 looks like seq10** (rotation p95 27°/s, median track length 4); the other test sequences are calm.

## A1 – IMU preintegration (Carles) — `code/imu_preint.py`
Validation on seq01–10: keep the reference poses fixed at keyframes every 3 frames (100 ms) and solve, by
covariance-whitened least squares, the velocities, accelerometer bias and gravity vector that best explain the
preintegrated IMU. The leftover position residual measures how precisely the IMU knows the motion over 100 ms.

| seq | IMU r_p RMS (mm / 100 ms) | our camera (hybrid_v3) RMS (mm / 100 ms) |
|---|---|---|
| seq01 | 0.654 | 0.717 |
| seq02 | 0.362 | 0.449 |
| seq03 | 0.773 | 0.730 |
| seq04 | 0.637 | 0.620 |
| seq05 | 0.384 | 0.454 |
| seq06 | 0.553 | 0.616 |
| seq07 | 0.504 | 0.616 |
| seq08 | 0.557 | 0.626 |
| seq09 | 0.545 | 0.661 |
| seq10 | 1.826 | 2.128 |
| **all** | **0.788** (median 0.413) | **0.892** (median 0.463) |

- The IMU is as precise as the camera over short spans (better in 8/10, including fast seq10), and independent of it → **A2 is worth doing**.
- Accelerometer noise density estimated from the data: **σ_a = 0.038 m/s²/√Hz** (χ²/dof = 1, same value from any starting σ_a). Includes reference noise and hand vibration, so it is conservative. Gyro: σ = 0.01° per frame (from the BA sweep).
- Lever arm (IMU 3.5 cm from the left camera): small but real gain (0.807 → 0.788 mm) → on.
- Estimated |g| per sequence 9.65–10.02 m/s² (gravity and accelerometer bias are only weakly separable over 20 s) → in A2, estimate g as a free 3-vector or fix |g| and estimate the bias.
- Bias Jacobians checked against finite differences (max error ~1e-8). Audited twice with Astra (Codex); remaining note: lever arm uses the raw gyro (effect ~6e-5 m/s², negligible).

## Task B — fast-motion front-end (Esteban) — `ba_fast_b`

Same BA as the 1.980 mm run: `python code/run_ba_tracks.py out/esteban_runs/fast_b ba_fast_b --keyframe-every 3 --sigma-gyro-deg 0.01`.
The pose estimator is unchanged. Only the exported tracks changed. Defaults live in `StereoVOConfig` (no `--set`).

| seq | pos mm | ori deg | seq | pos mm | ori deg |
|---|---:|---:|---|---:|---:|
| seq01 | 1.522 | 0.1706 | seq06 | 1.136 | 0.1189 |
| seq02 | 1.772 | 0.1415 | seq07 | 1.226 | 0.1036 |
| seq03 | 0.937 | 0.2786 | seq08 | 2.420 | 0.2131 |
| seq04 | 1.683 | 0.3411 | seq09 | 1.824 | 0.1823 |
| seq05 | 1.066 | 0.0939 | seq10 | **5.565** | 0.4805 |
| **mean** | **1.915** | **0.2124** | | | |

Re-run of the previous front-end on this machine, same BA: seq01 1.793 mm / 0.188°, seq10 5.936 mm / 0.483° (the logged 5.90 mm). seq04 and seq08 were the high calm sequences; the previous front-end scores 2.038 and 2.445 mm there, this one 1.683 and 2.420. Orientation of the BA itself was 0.2128° before and is 0.2124° now (the 0.1904° figure is the four-run ensemble, not this BA).

Track length (exported observations):

| seq | median | mean | p90 | obs/frame min |
|---|---:|---:|---:|---:|
| seq10 before | 4.0 | 9.5 | 23 | 46 |
| seq10 fast_b | 4.0 | 9.9 | 24 | 64 |
| seq19 fast_b | 5.0 | 14.2 | 33 | 78 |

seq19 was the fast test sequence (median 4 in the brief). All 20 sequences are in `out/esteban_runs/fast_b` and `out/ba_fast_b`.

What was kept, from the seq10 / seq01 sweeps:

| Variant | seq10 | seq01 | Decision |
|---|---:|---:|---|
| Previous tracks | 5.936 | 1.793 | baseline |
| Loose re-id (NCC 0.90, radius 16 px, memory 60) | 9.429 | 1.541 | rejected — false ids survive Huber |
| Reprojection gate 4 px, nothing else | 8.044 | 1.670 | rejected — the 2 px gate drops drifted tracks the BA cannot |
| Adaptive FB + coast + right-NCC, no re-id | 5.775 | 1.795 | helps seq10, seq01 unchanged |
| Strict re-id + pyramid 4, gyro seed on | 5.585 | 1.520 | both better |
| **Strict re-id + pyramid 4, gyro seed off** | **5.565** | **1.522** | **shipped** |
| Same, pyramid 3, gyro seed on | 5.612 | — | pyramid 4 is a small gain |

The gyro KLT seed (`OPTFLOW_USE_INITIAL_FLOW`) is slightly worse on seq10 (5.585 vs 5.565 mm) because the camera–IMU offset is not applied in the front-end. The pose tracker still uses the gyro. Exported tracks let the pyramid search from scratch.

Strict re-id: 11×11 NCC ≥ 0.96, peak gap 0.08, search 3 px (5 px when fast or blurry), disparity within 0.75 px, memory 12 frames, no geometry grace. A failed right match keeps the point id with `u_right` NaN. On a fast frame (gyro ≥ 18 °/s, or raw Laplacian below 0.65× its recent median) the forward-backward gate opens from 0.5 px to 1.25 px and a lost left track can coast for 2 frames if its patch is still nearby. The running 3D point is not updated on those frames.
## A2 – Accelerometer terms in the bundle adjustment — `code/bundle_adjust.py` (`--accel`)
New unknowns: velocity per keyframe, gravity vector, accelerometer bias (prior σ = 0.3 m/s²). Residuals r_v, r_p from
`imu_preint.preintegrate`, whitened with the preintegration covariance; analytic Jacobians checked against finite
differences (relative error < 1e-7). Points are still eliminated by the Schur complement; the IMU unknowns join the
dense pose block.

| Test | Result |
|---|---|
| Synthetic seq01 (true IMU + noise at the real covariance) | 0.190 → 0.163 mm, 0.0073 → 0.0062° |
| Real seq10, σ_a sweep 0.005 / 0.01 / 0.02 / 0.038 / 0.08 | 5.84 / 5.31 / **5.11** / 5.24 / 5.61 mm (gyro only: 5.90) |
| seq01–10, σ_a = 0.038 (χ² estimate) | 1.910 mm / 0.2143° |
| **seq01–10, σ_a = 0.02** | **1.892 mm** / 0.2159° — better than gyro-only (1.980) in 9/10 seqs |
| Estimated |g| (train / test) | 9.83–9.91 / 9.68–10.11 m/s² |

| Version | Pos (mm) | Ori (°) |
|---|---|---|
| **hybrid_v4** = positions from `ba_acc_all_0.02` + orientation `ens_ori_D` | **1.892** | **0.1904** |

## Out-of-the-box experiments (after A2)

| Idea | Test | Result | Decision |
|---|---|---|---|
| Gyro calibration (misalignment / per-axis scale) fitted against the reference | in-sample BA on seq10/01/04/08 | fit suggests 1.2° + ±0.5 %, but BA gets **worse** (seq10 5.11 → 6.03 mm) | rejected: factory calibration is better; the "misalignment" is reference noise |
| Camera vs IMU weight (σ_px) | seq10/01/04/08, then 9 calm seqs | calm seqs prefer σ_px 1.2–2.4 (1.535 → 1.51 mm, 6/9); fast seq10 prefers 0.5 | not adopted: needs a calm/fast rule chosen after seeing the data, with only one fast training sequence; gain 0.016 mm |
| Exposure / latency time shift of the trajectory | fine sweep −10…+20 ms | global optimum 0 ms; per-seq optima scattered −5…+5 ms | rejected |
| One BA on the union of the tracks of three front-end runs (v2+v4+v5) | 4 seqs, σ_px 0.5 / 0.87 / 1.2; then all 20 in the ensemble | orientation better alone, position worse; as an ensemble member 0.1925° (1/10 better) | rejected (duplicated, correlated observations) |
| Constant disparity bias (scale depends on scene depth) | per-seq scale vs mean 1/d | correlation +0.17 | rejected |
| Global scale correction (ours is 0.3 % larger than the reference in 7/10 seqs) | leave-one-out | median factor: 1.892 → 1.872 mm (7/10); mean factor: 1.897 | not adopted: scatter between sequences (±5 ‰) larger than the effect |
| **Keyframe spacing with the accelerometer** | 4 seqs, then all 20 | every 2nd frame: **1.892 → 1.863 mm** (seq10 5.11 → 4.82); every frame: seq10 5.42 | **adopted** |

| Version | Pos (mm) | Ori (°) |
|---|---|---|
| **hybrid_v5** = positions from `ba_acc_kf2` (`--keyframe-every 2 --sigma-gyro-deg 0.01 --accel --sigma-a 0.02`) + orientation `ens_ori_D` | **1.863** | **0.1904** |

## How much of the error is the reference's own? — three-cornered hat (atomic-clock metrology)
With three trajectories R (reference), A (ours, hybrid_v5) and B (an independent-ish method), pairwise mean squared
differences after rigid alignment give each one's own variance, e.g. σ_R² = (σ_AR² + σ_BR² − σ_AB²)/2.

| B | σ_reference (calm seqs, RMS) | σ_ours (calm seqs, RMS) | A–R total |
|---|---|---|---|
| VO v4 (different detection grid) | 1.31 mm | 1.19 mm | 1.77 mm |
| VO v5 | 1.40 mm | 1.09 mm | 1.77 mm |
| BA on v4 tracks (too correlated with A, not reliable) | 1.69 mm | 0.54 mm | 1.77 mm |

- In the calm sequences, **~1.3–1.4 mm RMS of the 1.77 mm difference is the reference's own error**, and ~1.1–1.2 mm is ours.
  A perfect trajectory would still score ~1.2 mm (mean distance) on these sequences — the same floor for every team.
  We are at 1.53 mm: at most ~0.3 mm of headroom there.
- seq10 gives negative variances: in fast motion the methods (and probably the IMU-driven reference) are correlated,
  so the formula does not apply. The remaining competition is in fast motion.

## Physical gravity prior (`--g-norm 9.80`)
- Accelerometer magnitude in quasi-static moments: **9.80 ± 0.02 m/s²** in all sequences (local g ≈ 9.807): the
  accelerometer is well calibrated, and the BA's free |g| estimates (9.68–10.11) are only gravity/bias coupling.
- Soft prior |g| = 9.80 (σ = 0.005, analytic gradient checked numerically): seq10 4.822 → 4.827, seq01 1.640 → 1.637,
  seq04 1.947 → 1.942, seq08 2.339 → 2.336 mm → **neutral**; kept as an option, submission unchanged.

## Quantum?
Bundle adjustment is continuous nonlinear least squares with ~10⁴ unknowns; no current quantum algorithm (QAOA,
VQE, annealing) offers an advantage there. Quantum computer vision does phrase robust fitting / rotation averaging as
QUBO problems, but those parts are already solved well classically here (Huber loss, RANSAC). Outlook only.

## Esteban's Task B tracks (`feat/esteban-task-b-fast-motion`, run on this machine as `out/esteban_runs/fast_b`)
Same pose estimator (VO identical: 2.475 mm), new exported tracks (strict re-identification, KLT pyramid 4, coasting
through blur). Passed through the current BA (`--keyframe-every 2 --sigma-gyro-deg 0.01 --accel --sigma-a 0.02`):

| seq | BA on v2 tracks | BA on fast_b tracks | **average of both** |
|---|---|---|---|
| seq01 | 1.640 | 1.531 | 1.559 |
| seq02 | 1.848 | 1.795 | 1.817 |
| seq03 | 0.962 | 0.950 | 0.952 |
| seq04 | 1.947 | 1.553 | 1.576 |
| seq05 | 1.054 | 1.106 | 1.052 |
| seq06 | 1.114 | 1.077 | 1.090 |
| seq07 | 1.112 | 1.126 | 1.117 |
| seq08 | 2.339 | 2.292 | 2.311 |
| seq09 | 1.794 | 1.796 | 1.795 |
| seq10 | 4.822 | 5.315 | 4.920 |
| **mean** | 1.863 | 1.854 | **1.819** (better than v2-BA in 7/10) |

- fast_b helps the calm sequences (seq04 1.95 → 1.55) but, with the accelerometer BA, not fast seq10 (4.82 → 5.32);
  averaging the two BAs (no fitted parameter) keeps most of both gains.
- Orientation: adding the fast_b BA to the ensemble is worse (0.1926°, 2/10) → orientation stays `ens_ori_D`.
- Test-set safety: the two BAs agree to 0.1–0.2 mm on calm test sequences; seq15 1.3 mm and seq19 1.7 mm (same level as
  seq04/seq10 in training), no divergence.

| Version | Pos (mm) | Ori (°) |
|---|---|---|
| **hybrid_v6** = positions = mean of `ba_acc_kf2` and `ba_fastb_kf2acc` (`ensemble.py`) + orientation `ens_ori_D` | **1.819** | **0.1904** |

## Task C · ORB-SLAM3 stereo-inertial integration

| Check | Observed result |
|---|---|
| seq01 team VO input | 601 poses, 600 tracked steps, zero failed steps. Official replica score 1.560 mm / 0.1612°. |
| seq01 EuRoC export | 601 grayscale 960×600 PNGs per camera, exact ns matches, calibrated 0.04996 m baseline, 235 MiB on disk |
| seq01 IMU synchronization | VO-derived td **+2.75 ms** subtracted from 3,812 measured IMU timestamps. Start margin 383.336 ms. One terminal held sample extended coverage by 4.025001 ms. |
| seq10 team VO input | 601 poses, 598 tracked steps, two failed steps. Official replica score 12.561 mm / 0.7663°. |
| seq10 IMU preflight | VO-derived td **−10.60 ms**, corrected coverage margins 281.594 ms before the first image and 9.939 ms after the last. |
| Automated checks | 6 Task C tests and 14 existing VO tests passed. Task C includes a simulated subprocess test for the runner and resume. |
| Ensemble wiring | A synthetic 20-sequence smoke test produced both candidates via `try_external.py` and `ensemble.py`. |
| ORB-SLAM3 execution | **0/60** actual stereo-inertial runs. Native preflight stopped at missing CMake. Eigen and OpenCV development packages and Pangolin were also absent. The VM had about 1.1 GiB free before the export, and sudo requires a password. |
| Independent and ensemble benchmarks | Pending a working native build, 20 canonical trajectories, and the hybrid_v6 comparison inputs. |

All 20 original camera and IMU timestamp files were checked for strict ordering. All camera timestamps fit the team writer's three-decimal millisecond format exactly.

Reproduction, completion checks, and output locations are documented in [Task C](docs/ORB_SLAM3.md).

## ORB-SLAM3 stereo (Laura's Task C pipeline) as an ensemble member
Built and run in WSL (Ubuntu 26.04, GCC 15) with `run_orbslam3.py --stereo --runs 1` on all 20 recordings
(`out/orbslam3_st`, 100 % coverage everywhere). Build fixes needed on this toolchain: `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`
(CMake 4), `-include cstdint` for Pangolin, `bool mnFullBAIdx` → `int` (C++17), `LD_LIBRARY_PATH=<build>/prefix/lib`
for Pangolin, and in `Settings.cc` the settings printout dereferences camera 2 for `Camera.type: "Rectified"` (null) →
guarded by camera type. Stereo-inertial still crashes (IMU initialisation "not enough acceleration", then 0 keyframes),
also with `IMU.fastInit: 1`, so only stereo is used.

| Version | Pos (mm) | Ori (°) |
|---|---|---|
| orbslam3_st alone | 2.105 | 0.2003 (seq10: 7.7 mm) |
| plain average with ours, all recordings | 1.827 (7/10 better, seq10 6.08) | 0.1855 (8/10) |

Agreement gate (`code/agree_ensemble.py`, no reference used): mean distance between ORB-SLAM3 and our positions after
rigid alignment; ≤ 3 mm → average positions 50/50 and add ORB-SLAM3 as 5th member of the orientation chordal mean;
> 3 mm (fast recording, no IMU in ORB-SLAM3) → keep ours. Disagreement: training calm 0.81–1.96 mm, seq10 4.55 mm;
test 0.74–1.37 mm except seq12 2.47, seq15 2.11, seq19 3.12 (seq19 = the fast test recording).

| Version | Pos (mm) | Ori (°) |
|---|---|---|
| hybrid_v7 = gated average with orbslam3_st | **1.711** (7/10 better, 2/10 slightly worse) | **0.1853** (8/10 better) |

**Decision (29 Nov, after an audit):** adopted with the stricter gate **2.0 mm** (averaging only within the disagreement range validated in training): test seq12, seq15 and seq19 keep hybrid_v6. Training result identical: **1.711 mm / 0.1853°**. ORB-SLAM3 outputs frozen (one run each; not re-run to select by score). Submission = `hybrid_v7`; v6 kept in `submissions/archive/`.

## Gyro bias from our own VO inside both BAs (`--use-bias`, Esteban's overnight lab, `exp/esteban-moonshot`)
The gyro bias that `imu_calib.estimate_td_from_traj` estimates from the VO trajectory (no reference) is subtracted in
the gyro terms and in the preintegration. Both BAs rerun on all 20 recordings:

| Positions | before | with bias | seq10 |
|---|---|---|---|
| BA on v2 tracks | 1.863 | 1.848 | 4.822 → 4.676 |
| BA on fast_b tracks | 1.854 | 1.839 | 5.315 → 5.175 |
| average (ens_pos_v2fb_bias) | 1.819 | 1.802 | 4.920 → 4.764 |
| **hybrid_v8** = same ORB-SLAM3 gate (2.0 mm) on the bias average | 1.711 (v7) | **1.695** | calm recordings change ≤ 0.0023 mm |

Orientation unchanged (0.1853°). Test biases 0.022–0.058 °/s, inside the training range. **Adopted as a documented
exception to the 7/10 rule** (it only changes the fast recording; no reference, no tuned parameter; audited). Submission =
`hybrid_v8`; v7 kept in `submissions/archive/`. `agree_ensemble.py` default threshold set to 2.0 mm.

## Fast-mode-off tracks (`fast_c`, Esteban's fix 1)
fast_b front-end with `--set track_fast_gyro_deg_s=1e9 --set track_blur_sharpness_ratio=0 --set track_coast_frames=0`
(strict re-ID, pyramid 4 and u_right=NaN kept), BA with `--use-bias`:

| | fast_b (bias) | fast_c (bias) |
|---|---|---|
| BA mean | 1.839 | 1.813 |
| seq10 | 5.175 | **4.684** |
| seq04 | **1.551** | 1.786 |
| hybrid with ORB gate | v8 1.6950 | v9 1.6949 |

The diagnosis holds (relaxed blur observations pull against the accelerometer in seq10), but fast mode also helps the
fast parts of seq04, so the net change is zero → **v8 kept**. Choosing fast_c only for "fast" recordings would be a
calm/fast rule picked after seeing the data (rejected before). Next: per-observation down-weighting instead of removal
(`run_ba_tracks.py --relaxed-sigma-factor 2.5` with an `obs_relaxed` flag exported by the front-end; factor = 1.25/0.5,
fixed a priori). The BA path without the flag is bit-identical to before.


## 29 Nov 2026 — fixed per-observation sigma x2.5 (overnight obs_relaxed experiment)
Regenerated fast_b seq01–seq20 from the obs-flags snapshot as `out/esteban_runs/n_fastb_flags`, then ran the local
bias/accelerometer BA with and without `--relaxed-sigma-factor 2.5` (fixed 1.25/0.5). Old tracks/metrics were unreadable
(PermissionError), so direct obs/poses_init determinism is unverified. The no-factor hybrid nevertheless reproduces
`hybrid_v8` byte-for-byte on all 20 sequences. No BA changes imported from Esteban.

| Version | Mean pos (mm) | Mean ori (deg) | Better vs v8 |
|---|---:|---:|---:|
| hybrid_v8 / new no-factor control | 1.694996 | 0.1853296 | — |
| n_hybrid_v9r, fixed sigma x2.5 | 1.693690 | 0.1853296 | 3/10 |

**DO NOT ADOPT.** Mean improves only 0.001306 mm, with 3 better / 4 worse / 3 unchanged. seq10 improves 0.017769 mm,
seq04 worsens 0.004505 mm. Nonzero changes also occur on near-zero-flag seq01/06/07/08, so the strict confinement
exception does not hold. Zero-flag outputs are byte-identical; orientation is unchanged. Test poses finite, complete,
unit quaternions within 5.10e-8, maximum step 11.7913 mm (seq19). All 117 protected-file hashes unchanged; submission
remains v8. Only ORB stereo r1 was present locally, not r2/r3. Full commands, tables and limitations:
`out/astra_night/REPORT.md` (including Python/OpenCV environment and direct determinism access failure).

## Three ORB-SLAM3 runs averaged (`hybrid_v10`, adopted as an exception)

Laura provided three fixed ORB-SLAM3 stereo runs for all 20 recordings (branch `data/orbslam3-st3`; here
`out/orbslam3_st3_r1..r3`). Individually 2.064 / 3.581 / 2.114 mm (r2 fails on seq10, 22.6 mm). All three are
averaged with no selection (`ensemble.py orbslam3_st3 orbslam3_st3_r1 orbslam3_st3_r2 orbslam3_st3_r3`) and used
as the gate member instead of the single run: `agree_ensemble.py orbslam3_st3 hybrid_v10 --thresh 2.0 --pos-base ens_pos_v2fb_bias`.

| | hybrid_v8 | hybrid_v10 |
|---|---:|---:|
| mean position | 1.6950 mm | **1.6783 mm** |
| mean orientation | 0.1853° | **0.1850°** |
| better / worse / equal | | 6 / 3 / 1 |

Worse: seq02 +0.018, seq05 +0.005, seq08 +0.005 mm. The gate decisions are unchanged (seq10, 12, 15, 19 keep
ours, byte-identical to v8), so r2's seq10 failure does not enter. This misses the 7/10 rule by one recording.
Astra (read-only audit) recommended adopting it as an explicit exception: averaging realisations of a
nondeterministic method without selection reduces variance for a reason independent of the scores. The small
regressions are not turned into a new tolerance. Submission: `hybrid_v10`; v8 archived.

`--relaxed-sigma-factor 2.5` on Esteban's `obs_relaxed` fast_b tracks (overnight, `out/astra_night/REPORT.md`):
1.6950 → 1.6937 mm, 3/10 better, not adopted.
