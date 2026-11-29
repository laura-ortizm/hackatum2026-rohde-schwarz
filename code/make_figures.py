"""Figures for the Task 1 pitch (static PNG, light background). Output: pitch/figures/*.png

Palette (validated with the dataviz validator, light mode): blue #257de0, orange #f47230, aqua #00b894;
reference / context in grey. Max 3 series per chart, legend + direct labels (contrast relief).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation as R

from common import OUT_DIR, PROJECT_DIR, TRAIN_SEQS, load_reference, load_timestamps
from evaluate import kabsch, match_to_reference, orientation_error, parse_traj_file, position_error

BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
FIG = os.path.join(PROJECT_DIR, "pitch", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlecolor": INK})


def load(method, seq):
    ref = load_reference(seq)
    e, _ = match_to_reference(ref[:, 0], parse_traj_file(os.path.join(OUT_DIR, method, f"{seq}.txt")))
    return ref, e


def errs(method):
    P, O = [], []
    for s in TRAIN_SEQS:
        ref, e = load(method, s)
        P.append(position_error(e[:, :3], ref[:, 1:4]).mean() * 1e3)
        O.append(orientation_error(e[:, 3:7], ref[:, 4:8]).mean())
    return np.array(P), np.array(O)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# 1 ─ progress of the pipeline (two charts, never a dual axis)
versions = [("Visual odometry\n(front-end)", "esteban_v2"), ("+ global bundle\nadjustment", "hybrid_v1"),
            ("+ gyroscope in the BA\n(+ VO–BA orientation avg)", "hybrid_v2"), ("+ orientation\nensemble", "hybrid_v3"),
            ("+ accelerometer\n(preintegration)", "hybrid_v4"), ("+ keyframes every\n2nd frame", "hybrid_v5"),
            ("+ average of two\nBA track sets", "hybrid_v6")]
vals = [errs(m) for _, m in versions]
for k, (unit, title, fname) in enumerate([("mm", "Mean position error, seq01–10", "1_progress_position.png"),
                                          ("°", "Mean orientation error, seq01–10", "1_progress_orientation.png")]):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    y = [v[k].mean() for v in vals]
    cols = [GREY] * (len(y) - 1) + [BLUE]
    bars = ax.barh(range(len(y))[::-1], y, color=cols, height=0.6)
    for i, (b, v) in enumerate(zip(bars, y)):
        ax.text(v + max(y) * 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f} {unit}" if k else f"{v:.2f} {unit}",
                va="center", color=INK, fontsize=11)
    ax.set_yticks(range(len(y))[::-1]); ax.set_yticklabels([n for n, _ in versions])
    ax.set_xlim(0, max(y) * 1.22); ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left"); ax.set_xlabel(f"error ({unit})")
    save(fig, fname)

# 2 ─ per-sequence position error: front-end vs final
pv, _ = errs("esteban_v2"); pf, _ = errs("hybrid_v6")
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(10); w = 0.38
ax.bar(x - w / 2 - 0.01, pv, w, color=ORANGE, label="Visual odometry (front-end)")
ax.bar(x + w / 2 + 0.01, pf, w, color=BLUE, label="Final (hybrid_v6)")
ax.set_xticks(x); ax.set_xticklabels([s.replace("seq", "") for s in TRAIN_SEQS]); ax.set_xlabel("sequence")
ax.set_ylabel("mean position error (mm)"); ax.set_title("Position error per sequence", loc="left")
ax.annotate(f"fast motion\n{pv[9]:.1f} → {pf[9]:.1f} mm", xy=(9 + w / 2, pf[9]), xytext=(6.6, 8.2), color=INK, fontsize=11,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
save(fig, "2_per_sequence.png")

# 3 ─ seq10 trajectory, top view (x–z), aligned to the reference
ref, ev = load("esteban_v2", "seq10"); _, ef = load("hybrid_v6", "seq10")
fig, ax = plt.subplots(figsize=(7, 6))
P = ref[:, 1:4] * 100
ax.plot(P[:, 0], P[:, 2], color=GREY, lw=3, label="Reference (organisers)")
for e, c, lab in [(ev, ORANGE, "Visual odometry"), (ef, BLUE, "Final (hybrid_v6)")]:
    Rm, t = kabsch(e[:, :3], ref[:, 1:4]); Q = (e[:, :3] @ Rm.T + t) * 100
    ax.plot(Q[:, 0], Q[:, 2], color=c, lw=1.5, label=lab)
ax.set_aspect("equal"); ax.set_xlabel("x (cm)"); ax.set_ylabel("z, forward (cm)")
ax.set_title("seq10 (fast motion), top view", loc="left"); ax.legend(frameon=False, loc="best")
save(fig, "3_seq10_topview.png")

# 4 ─ reference start-up tilt jump: VO orientation error over the first 4 s
fig, ax = plt.subplots(figsize=(9, 4.2))
for s, c in [("seq01", BLUE), ("seq03", ORANGE), ("seq08", AQUA)]:
    ref, e = load("esteban_v2", s)
    oe = orientation_error(e[:, 3:7], ref[:, 4:8])
    tt = (ref[:, 0] - ref[0, 0]) / 1000
    m = tt < 4
    ax.plot(tt[m], oe[m], color=c, lw=2, label=s)
    off = {"seq01": -0.13, "seq03": 0.06, "seq08": 0.06}[s]             # direct label, kept clear of the others
    ax.text(0.55, oe[m][15] + off, s, color=INK, fontsize=10)
ax.axvspan(1.1, 1.4, color="#f2f2f2", zorder=0)
ax.text(1.5, 1.45, "reference corrects its tilt\n(1.1–1.4 s)", ha="left", color=INK2, fontsize=10)
ax.set_xlabel("time since start (s)"); ax.set_ylabel("orientation error (°)")
ax.set_title("The reference jumps ~1.2 s after start-up (consistent with gravity refinement)", loc="left")
ax.legend(frameon=False, loc="upper right"); ax.set_xlim(0, 4.4)
save(fig, "4_reference_tilt_jump.png")

# 5 ─ camera–IMU time offset per recording
from imu_calib import calibrate
td = [calibrate(s)["td_ms"] for s in TRAIN_SEQS]
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(range(10), td, color=BLUE, width=0.6)
for i, v in enumerate(td):
    ax.text(i, v - 1.5, f"{v:.0f}", ha="center", va="top", color=INK, fontsize=10)
ax.axhline(0, color="#bbbbbb", lw=0.8)
ax.set_xticks(range(10)); ax.set_xticklabels([s.replace("seq", "") for s in TRAIN_SEQS]); ax.set_xlabel("sequence")
ax.set_ylabel("offset (ms)"); ax.set_ylim(min(td) - 8, 5)
ax.set_title("Camera–IMU time offset differs in every recording", loc="left"); ax.grid(axis="x", visible=False)
save(fig, "5_time_offset.png")

# 6 ─ IMU vs camera precision over 100 ms (A1 validation, values from RESULTS.md)
imu = [0.654, 0.362, 0.773, 0.637, 0.384, 0.553, 0.504, 0.557, 0.545, 1.826]
cam = [0.717, 0.449, 0.730, 0.620, 0.454, 0.616, 0.616, 0.626, 0.661, 2.128]
fig, ax = plt.subplots(figsize=(9, 4.0))
ax.bar(x - w / 2 - 0.01, cam, w, color=ORANGE, label="Camera: our BA's displacement error")
ax.bar(x + w / 2 + 0.01, imu, w, color=AQUA, label="IMU: fit residual (reference poses fixed)")
ax.set_xticks(x); ax.set_xticklabels([s.replace("seq", "") for s in TRAIN_SEQS]); ax.set_xlabel("sequence")
ax.set_ylabel("error over 100 ms (mm)")
ax.set_title("IMU fit residuals and camera displacement errors over 100 ms", loc="left")
ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
save(fig, "6_imu_vs_camera.png")

# 7 ─ gyro weight sweep on seq10
sig = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3]
pos = [10.809, 9.195, 6.879, 5.897, 6.832, 8.437, 9.027, 9.338]
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.semilogx(sig, pos, color=BLUE, lw=2, marker="o", ms=7)
ax.axhline(9.381, color=GREY, lw=1.5, ls="--"); ax.text(0.12, 9.6, "without gyro: 9.4 mm", color=INK2, fontsize=10)
ax.annotate("σ = 0.01° → 5.9 mm", xy=(0.01, 5.897), xytext=(0.022, 5.95), color=INK, fontsize=11,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlabel("gyro noise per frame σ (°), log scale"); ax.set_ylabel("seq10 position error (mm)")
ax.set_title("How much to trust the gyroscope (seq10)", loc="left")
save(fig, "7_gyro_sweep.png")
