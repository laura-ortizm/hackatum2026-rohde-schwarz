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
| **hybrid_v1** | Claude | **positions from ba_kf3_all + orientations from esteban_v2** (metric scores them independently) | **2.345** | **0.2145** |

## Experiments (seq01–10 unless noted)

| Question | Result | Decision |
|---|---|---|
| BA on synthetic seq01 (0.3 px noise, 3 % outliers) | 5.67 mm / 0.38° → 0.18 mm / 0.007° | BA engine is correct |
| All frames vs every 3rd frame (seq01) | 1.655 vs 1.652 mm; 200–250 s vs 30–45 s | keyframes every 3 |
| Minimum track length 10 (seq01) | 1.658 vs 1.655 mm | no effect |
| Huber threshold 1σ vs 3σ (all) | 2.345 vs 2.391 mm | 1σ |
| Outlier removal at 1.5 px + re-solve (seq01) | 1.676 vs 1.655 mm | not used |
| More iterations (60 vs 20, seq01) | identical | 20 is enough |
| Gyro terms inside BA (σ = 0.03°, seq01) | 1.654 vs 1.655 mm | no gain |
| Gyro + VO orientation fusion (cross-validated λ) | 0.2145 → 0.2145° (leave-one-out) | no gain |
| Motion-prior smoothing of positions (cross-validated λ) | 2.475 → 2.470 mm | no gain (errors are drift, not jitter) |
| Camera–IMU time offset from VO vs from reference | agree within ~1–6 ms | usable on seq11–20 |
| Gyro bias | < 0.1°/s | ignore |
| Global scale correction | scale varies 0.989–1.008 per seq | not justified |

## Findings about the reference
- Time offset camera–IMU differs per recording (−1 to −35 ms).
- **Start-up tilt jump**: in 8/10 sequences the reference orientation is tilted by 0.3–1.8° (about horizontal axes only) for the first 34–43 frames (~1.1–1.4 s), then jumps to the corrected tilt within 1–3 frames (ZED SDK gravity refinement). A simple accelerometer model does not predict its size, so we do not try to mimic it.
- seq10 (fast motion) dominates the mean position error (~9–10 mm vs 1–2 mm for the others).
