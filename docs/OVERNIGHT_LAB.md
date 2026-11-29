# Overnight lab — moonshot (Task 1)

Branch `exp/esteban-moonshot` from `origin/feat/ba-backend` (`a138315`).
Dataset is read-only. Every new run goes under `out/moonshot_*`.

Record to beat: **hybrid_v6 = 1.819 mm / 0.1904°** on seq01–seq10
(position and orientation scored independently, 50/50).
Calm seq01–seq09 sit near 1.50 mm; seq10 is 4.920 mm (v2 accel-BA 4.822, fast_b accel-BA 5.315).

Screening set: **seq10** (fast), **seq01** (calm), **seq04** (hard calm).
A change is discarded if it does not clearly help, or if it hurts seq01 or seq04.
Nothing below is allowed to look at ground truth while fitting.

## H1 — Time-reversed stereo VO, then forward BA, then fuse

**Theory.** KLT drift, track birth/death and keyframe placement are causal. Tracking
the same video backwards (gyro increment inverted, then reindexed onto the original
timestamps) yields an independent observation graph. The accelerometer BA stays on
the original IMU. A rigid/chordal average of the forward and backward solutions
cancels the antisymmetric part of the drift and has no parameter fitted to the data.

**Not the same as** the rejected union of v2+v4+v5 (those tracks share the forward
KLT direction and are highly correlated).

**Implementation.** `code/backward_vo.py`. Same `StereoVO` defaults as the v2 frontend.
Outputs `out/moonshot_bwd_v2/<seq>/tracks.npz` with original frame indices.

**Screen (this machine, fresh v2 frontend).** Forward accel-BA kf2 is the control:
seq10 5.094 mm / 0.5118°, seq01 1.764 / 0.1856°, seq04 1.975 / 0.3691°.
(The published v2 numbers were 4.822 / 1.640 / 1.947. This tree has no saved v2 tracks, so the control is a fresh run of the same code.)

Backward tracks are consistent with their own poses (median reprojection 0.66–0.70 px, path length matches forward).
Standalone backward BA is worse: seq10 **7.345** / 0.514°, seq01 1.878 / 0.191°, seq04 2.120 / 0.352°.
Position-error correlation with forward is **+0.74 / +0.82 / +0.47** (orientation ~0.90): the drift is shared, not antisymmetric.

| fusion | seq10 | seq01 | seq04 |
|---|---|---|---|
| forward only | 5.094 / 0.512° | 1.764 / 0.186° | 1.975 / 0.369° |
| pose average | 6.035 / 0.509° | 1.763 / 0.182° | **1.848 / 0.357°** |
| one BA on the union of tracks | 5.612 / 0.494° | 1.782 / 0.184° | **1.790 / 0.353°** |

**Decision: rejected.** Both fusions help seq04 and hurt seq10. A calm/fast switch would be fit to the single fast training sequence. The backward graph is real and independent, but on seq10 it is a noisier observation of the same failure, not an opposite bias.

## H2 — Gyro weight is already at the orientation optimum

σ_gyro per frame, forward v2, same three sequences (0.010 is the control above):

| σ_gyro | seq10 pos/ori | seq01 | seq04 |
|---|---|---|---|
| 0.005 | 5.351 / 0.537° | 1.768 / 0.187° | 1.947 / 0.372° |
| **0.010** | **5.094 / 0.512°** | 1.764 / 0.186° | 1.975 / 0.369° |
| 0.020 | 5.656 / 0.540° | 1.763 / 0.185° | 1.991 / 0.369° |
| 0.040 | 6.058 / 0.589° | 1.763 / 0.185° | 1.995 / 0.369° |
| 0.080 | 6.178 / 0.612° | 1.763 / 0.185° | 1.996 / 0.369° |

**Decision: rejected.** 0.010° minimises seq10 position and orientation together. Loosening the gyro does not buy orientation; the visual tracks still carry orientation, and the gyro-only prior (0.36°) is worse than the VO ensemble (0.19°).

## H3 — seq10 does not revisit a viewpoint

Forward BA camera centres, pairs ≥40 frames apart: seq10 never comes back inside 8 cm (minimum 83 mm). seq01 and seq04 do (11 mm). A loop-closure factor has nothing to close on the sequence that dominates the score. Not implemented.

## H4 — Anisotropic blur covariance — rejected

Control is the forward line in H1. `code/aniso_blur.py`, disparity kept tight (u_left/u_right correlated).

| model | seq10 | seq01 | seq04 |
|---|---|---|---|
| gyro flow, gate 4 px, frac 0.5 | 5.485 / 0.508° | 1.758 / 0.185° | 2.120 / 0.399° |
| track flow, gate 8 px, frac 0.5 | 5.408 / 0.507° | **1.707 / 0.183°** | 1.965 / 0.373° |

**Decision: rejected.** Both versions make seq10 worse. Down-weighting the flow direction throws away the visual measurement of that same motion, and the gyro (already at its best weight, H2) does not replace it. seq01 liked the track-flow version; that is not enough.

## H5 — 60 LM iterations — rejected

Cost on the control was already flat (seq10 32872.9 → 32869.4). Errors unchanged at 6 decimals of the state: seq10 5.094, seq01 1.764, seq04 1.975.

## H6 — Constant gyro bias from the VO (no ground truth)

`estimate_td_from_traj` already returns a bias (~0.03–0.07 °/s). Integrated over 20 s that is ~1°, the same size as seq10's end-of-run orientation slope (−0.056 °/s on one axis). The pipeline was ignoring it (`--use-bias` off). Screen on forward v2:

| | seq10 | seq01 | seq04 |
|---|---|---|---|
| bias off | 5.094 / 0.512° | 1.764 / 0.186° | 1.975 / 0.369° |
| bias on | **4.919 / 0.504°** | 1.766 / 0.186° | **1.965 / 0.368°** |

Screen passes (seq10 −0.17 mm, calm sequences unchanged).

Full seq01–seq10 on the on-disk fast_b tracks (these are not the published fast_b: seq10 control is 6.516 mm, not 5.315):

| | mean pos | mean ori | seq10 |
|---|---|---|---|
| bias off | 1.997 mm | 0.2157° | 6.516 / 0.527° |
| bias on | **1.974 mm** | **0.2145°** | **6.303 / 0.516°** |

Nine sequences move by ≤0.006 mm. seq05 is +0.001 mm. seq10 is −0.213 mm. Same sign as the v2 screen, no calm damage.

Fresh v2, all ten sequences (this is the best reproducible run):

| | mean pos | mean ori | seq10 |
|---|---|---|---|
| bias off | 1.932 mm | 0.2200° | 5.094 / 0.512° |
| **bias on** | **1.913 mm** | **0.2192°** | **4.919 / 0.504°** |

Per sequence, bias on vs off, position changes by at most 0.010 mm except seq10 (−0.175) and seq04 (−0.010). Orientation mean −0.0008°. Real, small, not enough.

A second pass that re-estimates the bias from the unbiased BA poses instead of the VO (`--bias-from`) lands on the same point: seq10 4.914, seq01 1.767, seq04 1.970. Not adopted.

### v2 + fast_b average, same machine

| fusion | mean pos | mean ori | seq10 pos |
|---|---|---|---|
| v2 only | 1.932 | 0.2200° | 5.094 |
| v2 + fast_b | 1.937 | 0.2168° | 5.686 |
| v2 + fast_b, both with bias | 1.914 | 0.2158° | 5.470 |

The published hybrid wins on calm sequences because its fast_b seq10 was 5.315 mm, close to v2. The fast_b tracks on disk today BA to 6.516 mm (6.303 with bias), so averaging them pulls seq10 up by more than the calm sequences give back.

## H7 — Re-optimise camera–IMU `t_d` by the BA cost — rejected

Deltas of −4, −2, +2, +4 ms around the VO estimate, bias left at zero so the cost is comparable. Cost at 0 ms: seq10 32873, seq01 65964, seq04 88750. Every neighbour is higher (seq10 33048–33640, seq01 66039–66364, seq04 88788–88952). The cost minimum is the estimate the pipeline already uses.

seq10's reference error does fall a little at −4 ms (5.094 → 5.006 mm) while the cost rises. That is the same GT-vs-cost split already rejected in `RESULTS.md`. Not used.

## Where this leaves hybrid_v6

Nothing in this run beats **1.819 mm / 0.1904°**. Best position on a full train eval is fresh v2 with the VO gyro bias, **1.913 mm / 0.2192°**. seq10 matches the published hybrid (4.919 vs 4.920). The gap is the calm sequences, where the published average used a fast_b run we no longer have on disk.

| seq | hybrid_v6 pos | v2 + bias pos | v2 + bias ori |
|---|---|---|---|
| seq01 | 1.559 | 1.766 | 0.1861° |
| seq02 | 1.817 | 1.868 | 0.1428° |
| seq03 | 0.952 | 0.916 | 0.2736° |
| seq04 | 1.576 | 1.965 | 0.3684° |
| seq05 | 1.052 | 1.088 | 0.0981° |
| seq06 | 1.090 | 1.140 | 0.1177° |
| seq07 | 1.117 | 1.157 | 0.1031° |
| seq08 | 2.311 | 2.436 | 0.2143° |
| seq09 | 1.795 | 1.880 | 0.1843° |
| seq10 | 4.920 | 4.919 | 0.5040° |
| mean | **1.819** / 0.1904° | **1.913** / 0.2192° | |

Orientation stays near 0.22° because this is one BA. `ens_ori_D` (0.1904°) is a four-way chordal mean; a second copy of the same frontend is correlated ~0.9 and does not move it (H1).

No commit. Nothing cleared the bar. Reproduce the best run with:

```
HACKATUM_DATA=/Users/estebanochoa/Projects/dataset_extracted \
  .venv/bin/python code/run_ba_tracks.py out/moonshot_fwd_v2 moonshot_v2_all_bias \
  --keyframe-every 2 --sigma-gyro-deg 0.01 --accel --sigma-a 0.02 --use-bias \
  --seqs seq01 seq02 seq03 seq04 seq05 seq06 seq07 seq08 seq09 seq10
.venv/bin/python code/evaluate.py out/moonshot_v2_all_bias
```
