# Overnight lab v2 — moonshot (Task 1)

Branch `exp/esteban-moonshot-v2`, started from `origin/main` (`912bade`).
That tree is identical to `origin/feat/ba-backend` (`639b8c9`); main is only the merge commit ahead.
`--use-bias` is already on this tree (it does not need another cherry-pick of `caa0a28`).
The `obs_relaxed` export is cherry-picked from `feat/esteban-obs-flags` (`39d8b1e` → `cc0ef6c` here).

Dataset is read-only. New runs are under `out/m2_*`. Nothing below was fit to the reference:
the only new scale is the a-priori factor `2.5 = 1.25/0.5`.

`hybrid_v8` (1.695 mm / 0.185°) is in the repo (`9296daf`, `RESULTS.md`) and was **not** reproduced
on this machine. Missing local inputs:

- `out/orbslam3_st/` (Laura's stereo ORB-SLAM3 trajectories, the gate member)
- `out/ens_pos_v2fb_bias/`, `out/ens_ori_D/`, `out/hybrid_v8/`
- the published fast_b tracks whose BA is 5.175 mm on seq10. A fresh `fast_b` run of the
  current frontend, with `--use-bias`, is **6.303 mm** on seq10 (same number as the previous
  overnight lab's on-disk fast_b). The v2 tracks in `out/moonshot_fwd_v2` reproduce that lab's
  **4.919 mm**, not the 4.676 mm in `RESULTS.md`.

Local baseline, same code, seq01–seq10, `--keyframe-every 2 --sigma-gyro-deg 0.01 --accel --sigma-a 0.02 --use-bias`.
Position is the mean rigid error in mm, orientation the mean in degrees. This matches the previous
overnight log to the last reported digit.

| arm | mean pos | mean ori | seq10 pos | seq10 ori |
|---|---:|---:|---:|---:|
| v2 + bias (`out/m2_base_v2`) | 1.913 | 0.2192 | 4.919 | 0.5040 |
| fast_b + bias (`out/m2_base_fastb`) | 1.974 | 0.2145 | 6.303 | 0.5158 |
| average of the two (`out/m2_base_avg`) | **1.914** | **0.2158** | 5.470 | 0.5028 |

Screening set: seq10, seq01, seq04. A change is kept only if it helps seq10 without hurting seq01 or seq04.
Not repeated: backward VO, loop closure, anisotropic blur, gyro-sigma sweep, time-offset sweep
(all rejected in `docs/OVERNIGHT_LAB.md`), and Carles's Fix 1 (fast_b with fast-mode off).

## Where seq10's error sits

fast_b + bias trajectory against the reference, gyro rate between frames:

| rate (deg/s) | frames | pos (mm) | ori (deg) |
|---|---:|---:|---:|
| 0–10 | 234 | 5.99 | 0.562 |
| 10–30 | 334 | 6.35 | 0.497 |
| 30–60 | 25 | 8.32 | 0.403 |
| 60–120 | 8 | 7.33 | 0.309 |

Correlation of rate with position is **+0.21**, with orientation **−0.28**.
The worst position window is during the fast section. The worst orientation is **after** it,
at about 4 deg/s near the end of the recording (about 1.1°). Orientation here is a residual
ramp, not the blur peak itself.

## What was tried

All rows are position mm / orientation deg. v2 baseline on the three sequences is
4.919/0.5040, 1.766/0.1861, 1.965/0.3684.
fast_b baseline is 6.303/0.5158, 1.509/0.1701, 1.570/0.3289.

| experiment | seq10 | seq01 | seq04 | decision |
|---|---|---|---|---|
| v2, keyframe every frame | 5.197/0.5024 | 1.773/0.1863 | 1.982/0.3687 | rejected. seq10 position +0.28 mm |
| v2, `--opt-gyro-bias` (prior 0.1 deg/s) | 4.906/0.5035 | 1.766/0.1861 | 1.977/0.3697 | not adopted. seq10 −0.013 mm, seq04 slightly worse. The solved correction on seq10 is only 0.016 deg/s, so the VO bias was already the operating point |
| v2, Cauchy loss | 5.526/0.5276 | 1.820/0.1859 | 1.730/0.3668 | rejected. helps seq04, hurts seq10 |
| v2, Student-t (ν=5) | 4.923/0.5031 | 1.813/0.1889 | 1.903/0.3684 | rejected. seq10 flat, seq01 worse |
| v2, drop reprojection > 3σ (1.5 px) and re-solve | 5.144/0.5068 | 1.802/0.1845 | 1.767/0.3645 | rejected. hurts seq10 and seq01 |
| v2, `--imu-nonkf` (300 intermediate frames) | 4.923/0.5050 | 1.764/0.1858 | 1.962/0.3682 | rejected. moves seq10 by +0.004 mm. The intermediate frames are not where the score is lost |
| fast_b, `--relaxed-sigma-mult 2.5` | **6.067/0.5261** | 1.510/0.1702 | **1.530/0.3152** | **kept.** seq10 −0.236 mm, seq04 better on both, seq01 unchanged |

GNC was not implemented. Cauchy, Student-t and a hard 3σ drop are the same family, and none of them
helped seq10. A separate SO(3) polish was not added either: `--opt-gyro-bias` is that update with
the positions still free, and it refused to leave the VO bias.

`--keyframe-every 1` is the direct test of "every frame carries gyro and accelerometer". It made
seq10 worse, so the blur is not fixed by giving the non-keyframes their own IMU factors. The
explicit non-keyframe refine (`--imu-nonkf`) confirms it.

### fast_b with `--relaxed-sigma-mult 2.5`, all of seq01–seq10

| | mean pos | mean ori | seq10 |
|---|---:|---:|---|
| fast_b + bias | 1.974 | 0.2145 | 6.303 / 0.5158° |
| fast_b + bias + σ×2.5 | **1.947** | 0.2141 | **6.067 / 0.5261°** |

Per sequence the position change is 0.000 mm except seq04 (−0.040), seq09 (−0.001) and seq10 (−0.236).
Those are the recordings whose `obs_relaxed` fraction is not ~0 (seq04 14.8%, seq10 8.6%, seq09 0.37%).
seq10 orientation is 0.010° worse; the ten-sequence orientation mean is 0.0004° better.

Average of v2+bias with this fast_b, same chordal/rigid mean as `ensemble.py`:

| | mean pos | mean ori | seq10 pos | seq10 ori |
|---|---:|---:|---:|---:|
| v2 + fast_b, both with bias | 1.914 | 0.2158 | 5.470 | 0.5028 |
| v2 + fast_b(σ×2.5) | **1.906** | 0.2158 | **5.390** | 0.5098 |

Position of the local ensemble improves by 0.008 mm, and seq10 by 0.080 mm. Orientation of the
ensemble does not improve. This does not approach `hybrid_v8`.

### Jacobians

`code/test_bias_jacobian.py` compares `J_bg` from `imu_preint.preintegrate_interval` with a central
difference, and compares the BA residual's derivative w.r.t. the new bias state with that Jacobian.
Worst absolute error **1.7e-8** (threshold was 1e-6).

## Sanity, seq11–seq20

The fast_b frontend on seq11–seq20 has **0 failed steps** on every recording. seq19, the fast
test recording, has 96 fast frames and 6.75% of observations flagged.

Both the plain bias BA and the σ×2.5 BA then ran on all ten. **0 divergences.** Every pose is
finite, every quaternion has norm 1, and the largest frame-to-frame step is 7.9 mm on the calm
test recordings and 12.2 mm on seq19 (11.9 mm without the extra sigma). seq19's path length is
1.103 m either way. The two trajectories differ by 0.69 mm on average on seq19, 0.14 mm on
seq15 and 0.02 mm on seq12, which tracks the flag rate (6.8%, 1.0%, 0.4%).

## What to hand over tomorrow

Use `--relaxed-sigma-mult 2.5` on **fast_b tracks that contain `obs_relaxed`**. It is the fixed
factor Carles already planned, and on this machine it is the only change that helped seq10 without
touching seq01. It does not fix orientation, and it does not replace the ORB-SLAM3 gate.

```bash
python code/run_ba_tracks.py <fast_b tracks root> <method> \
  --keyframe-every 2 --sigma-gyro-deg 0.01 --accel --sigma-a 0.02 --use-bias \
  --relaxed-sigma-mult 2.5 --seqs seq01 seq02 seq03 seq04 seq05 seq06 seq07 seq08 seq09 seq10
```

Leave `--opt-gyro-bias`, `--imu-nonkf`, `--loss cauchy|student` and `--keyframe-every 1` off.
