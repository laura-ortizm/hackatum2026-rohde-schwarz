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
