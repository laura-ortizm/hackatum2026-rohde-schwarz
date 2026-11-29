"""Figures for both pitch decks in the organisers' (R&S) look: transparent background for navy slides, white text,
one cyan accent. Output: pitch/figures/brand/*.png

Usage: python make_brand_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from common import OUT_DIR, PROJECT_DIR, TRAIN_SEQS, load_reference
from evaluate import kabsch, match_to_reference, orientation_error, parse_traj_file, position_error

CYAN, WHITE, MUTED, SOFT, GRID = "#009AE8", "#F8F8F8", "#6F8DB8", "#C9D7EA", "#1C4478"
FIG = os.path.join(PROJECT_DIR, "pitch", "figures", "brand")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "font.family": "Arial", "font.size": 16, "text.color": WHITE, "axes.labelcolor": SOFT,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#3A5A8A", "axes.facecolor": "none",
    "figure.facecolor": "none", "savefig.transparent": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=160, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print("wrote", name)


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


FINAL = "hybrid_v10"

# progress (positions)
steps = [("Visual odometry", "esteban_v2"), ("+ bundle adjustment", "hybrid_v1"), ("+ gyroscope", "hybrid_v2"),
         ("+ accelerometer", "hybrid_v4"), ("+ keyframes every 2nd frame", "hybrid_v5"),
         ("+ two track sets", "hybrid_v6"), ("+ ORB-SLAM3 (calm recordings)", "hybrid_v7"),
         ("+ gyro bias from our VO", "hybrid_v8"),
         ("+ three ORB-SLAM3 runs averaged", FINAL)]
pos = [errs(m)[0].mean() for _, m in steps]
fig, ax = plt.subplots(figsize=(12, 6.6))
y = np.arange(len(steps))[::-1]
ax.barh(y, pos, color=[MUTED] * (len(pos) - 1) + [CYAN], height=0.62)
for yi, v in zip(y, pos):
    ax.text(v + 0.03, yi, f"{v:.3f} mm", va="center", color=WHITE, fontsize=17)
ax.set_yticks(y); ax.set_yticklabels([n for n, _ in steps], color=WHITE, fontsize=17)
ax.set_xlim(0, 2.9); ax.grid(axis="y", visible=False); ax.set_xlabel("mean position error, seq01–10 (mm)")
ax.tick_params(axis="y", length=0)
save(fig, "t1_progress.png")

# per recording: VO vs final
pv, _ = errs("esteban_v2"); pf, _ = errs(FINAL)
fig, ax = plt.subplots(figsize=(12, 5.6))
x = np.arange(10); w = 0.38
ax.bar(x - w / 2 - 0.01, pv, w, color=MUTED, label="visual odometry")
ax.bar(x + w / 2 + 0.01, pf, w, color=CYAN, label="final")
ax.set_xticks(x); ax.set_xticklabels([s.replace("seq", "") for s in TRAIN_SEQS], color=WHITE)
ax.set_ylabel("mean position error (mm)"); ax.set_xlabel("training recording")
ax.legend(loc="upper left", fontsize=16, labelcolor=WHITE); ax.grid(axis="x", visible=False)
save(fig, "t1_per_seq.png")

# seq10 top view
ref, ev = load("esteban_v2", "seq10"); _, ef = load(FINAL, "seq10")
fig, ax = plt.subplots(figsize=(9, 7))
P = ref[:, 1:4] * 100
ax.plot(P[:, 0], P[:, 2], color=WHITE, lw=4, alpha=0.85, label="reference")
for e, c, lab in [(ev, MUTED, "visual odometry"), (ef, CYAN, "final")]:
    Rm, t = kabsch(e[:, :3], ref[:, 1:4]); Q = (e[:, :3] @ Rm.T + t) * 100
    ax.plot(Q[:, 0], Q[:, 2], color=c, lw=2, label=lab)
ax.set_aspect("equal"); ax.set_xlabel("x (cm)"); ax.set_ylabel("z (cm)")
ax.legend(loc="upper right", fontsize=16, labelcolor=WHITE)
save(fig, "t1_seq10.png")

# gyro sweep (values from RESULTS.md)
sig = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3]
val = [10.809, 9.195, 6.879, 5.897, 6.832, 8.437, 9.027, 9.338]
fig, ax = plt.subplots(figsize=(10, 5.4))
ax.axhline(9.381, color=WHITE, lw=1.5, ls="--", alpha=0.8)
ax.text(0.0012, 9.6, "without gyro 9.4 mm", color=WHITE, fontsize=15)
ax.semilogx(sig, val, color=CYAN, lw=3, marker="o", ms=8)
ax.annotate("5.9 mm", xy=(0.01, 5.897), xytext=(0.016, 5.75), color=CYAN, fontsize=18, fontweight="bold")
ax.set_xlabel("assumed gyro noise per frame (°)"); ax.set_ylabel("seq10 position error (mm)")
save(fig, "t1_gyro.png")

# reference tilt jump
fig, ax = plt.subplots(figsize=(11, 5.4))
for s, c in [("seq01", CYAN), ("seq03", WHITE), ("seq08", MUTED)]:
    r, e = load("esteban_v2", s)
    oe = orientation_error(e[:, 3:7], r[:, 4:8]); tt = (r[:, 0] - r[0, 0]) / 1000; m = tt < 4
    ax.plot(tt[m], oe[m], color=c, lw=2.5, label=s)
ax.axvspan(1.1, 1.4, color="#0B3A75", zorder=0)
ax.set_xlabel("time since start (s)"); ax.set_ylabel("orientation difference (°)")
ax.legend(loc="upper right", fontsize=16, labelcolor=WHITE); ax.set_xlim(0, 4.2)
save(fig, "t1_reference_jump.png")

# Task 2: positioning of existing tools (qualitative, our assessment)
tools = [("thermal camera", 0.10, 0.45, MUTED), ("pin / capacitive meter", 0.28, 0.12, MUTED),
         ("microwave meter\n(MOIST 350 B, T610)", 0.72, 0.38, MUTED), ("Walabot DIY 2", 0.52, 0.14, MUTED),
         ("DrySight", 0.82, 0.88, CYAN)]
fig, ax = plt.subplots(figsize=(10, 7))
for name, x0, y0, c in tools:
    ax.scatter([x0], [y0], s=420 if c == CYAN else 240, color=c, zorder=3)
    ax.text(x0, y0 - 0.075, name, ha="center", va="top", color=CYAN if c == CYAN else WHITE,
            fontsize=19 if c == CYAN else 16, fontweight="bold" if c == CYAN else "normal")
ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.02)
ax.set_xticks([0.05, 0.95]); ax.set_xticklabels(["surface", "inside the wall"], fontsize=16)
ax.set_yticks([0.02, 0.95]); ax.set_yticklabels(["single point", "registered map"], fontsize=16)
ax.grid(False); ax.spines["left"].set_color("#3A5A8A"); ax.spines["bottom"].set_color("#3A5A8A")
save(fig, "t2_positioning.png")

# Task 2: price per job (published estimates) vs our hypothesis
fig, ax = plt.subplots(figsize=(12, 4.6))
rows = [("drying, per job", 500, 2000, MUTED), ("leak detection, per job", 100, 500, MUTED),
        ("DrySight, per claim", 35, 35, CYAN)]
for i, (lab, a, b, c) in enumerate(rows):
    ax.barh(i, max(b - a, 18), left=a if b > a else a - 9, color=c, height=0.5)
    ax.text(b + 40, i, f"€{a:,}–{b:,}" if b > a else f"€{a}", va="center", color=c if c == CYAN else WHITE, fontsize=18)
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows], color=WHITE, fontsize=17)
ax.set_xlim(0, 2500); ax.set_xlabel("€"); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
save(fig, "t2_price.png")

# SAR panels in the dark brand colour map (from the saved simulation)
D = dict(np.load(os.path.join(OUT_DIR, "sar_demo_seq01.npz")))
cmap = LinearSegmentedColormap.from_list("brand", ["#001233", "#003870", CYAN, WHITE])
for t in ("truth", "ours", "none"):
    img = 20 * np.log10(np.maximum(D[f"img_uwb_{t}"], 1e-3))
    fig = plt.figure(figsize=(4, 4), dpi=150); ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.imshow(img, origin="lower", cmap=cmap, vmin=-25, vmax=0, interpolation="bilinear")
    fig.savefig(os.path.join(FIG, f"sar_{t}.png"), facecolor="#001233")
    plt.close(fig)
print("wrote sar panels")
