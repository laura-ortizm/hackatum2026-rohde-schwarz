"""Short video for the Task 1 pitch: a recording's trajectory drawn over time, top view.

Reference (grey), visual odometry front-end (orange) and our final trajectory (blue), each rigidly aligned to the
reference like the official metric; the running position error is shown for both estimates.

Usage:
    python make_video.py [--seq seq10] [--final hybrid_v6] [--vo esteban_v2]
Writes pitch/videos/<seq>_topview.mp4 (needs ffmpeg on the PATH).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

from common import OUT_DIR, PROJECT_DIR, load_reference
from evaluate import kabsch, match_to_reference, parse_traj_file

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"


def aligned(method, seq, ref):
    e, _ = match_to_reference(ref[:, 0], parse_traj_file(os.path.join(OUT_DIR, method, f"{seq}.txt")))
    Rm, t = kabsch(e[:, :3], ref[:, 1:4])
    return e[:, :3] @ Rm.T + t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="seq10")
    ap.add_argument("--final", default="hybrid_v6")
    ap.add_argument("--vo", default="esteban_v2")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    ref = load_reference(a.seq)
    P = ref[:, 1:4] * 100
    V = aligned(a.vo, a.seq, ref) * 100
    F = aligned(a.final, a.seq, ref) * 100
    ev = np.linalg.norm(V - P, axis=1) * 10          # mm
    ef = np.linalg.norm(F - P, axis=1) * 10
    t = (ref[:, 0] - ref[0, 0]) / 1000

    plt.rcParams.update({"font.size": 13, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec"})
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
    pad = 3
    ax.set_xlim(min(P[:, 0].min(), V[:, 0].min()) - pad, max(P[:, 0].max(), V[:, 0].max()) + pad)
    ax.set_ylim(min(P[:, 2].min(), V[:, 2].min()) - pad, max(P[:, 2].max(), V[:, 2].max()) + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x (cm)"); ax.set_ylabel("z, forward (cm)")
    ax.set_title(f"{a.seq}, top view: reference vs visual odometry vs our final trajectory", loc="left",
                 color=INK, fontsize=15, fontweight="bold")
    lr, = ax.plot([], [], color=GREY, lw=4, label="Reference (organisers)")
    lv, = ax.plot([], [], color=ORANGE, lw=1.8, label="Visual odometry (front-end)")
    lf, = ax.plot([], [], color=BLUE, lw=1.8, label="Our final trajectory")
    dot, = ax.plot([], [], "o", color=BLUE, ms=8)
    ax.legend(frameon=False, loc="upper right")
    fig.subplots_adjust(left=0.27, right=0.98, top=0.92, bottom=0.09)
    txt = fig.text(0.02, 0.80, "", color=INK, fontsize=15, family="monospace", va="top")

    os.makedirs(os.path.join(PROJECT_DIR, "pitch", "videos"), exist_ok=True)
    out = os.path.join(PROJECT_DIR, "pitch", "videos", f"{a.seq}_topview.mp4")
    writer = FFMpegWriter(fps=a.fps, bitrate=2400)
    with writer.saving(fig, out, dpi=100):
        for k in range(1, len(P) + 1):
            lr.set_data(P[:k, 0], P[:k, 2])
            lv.set_data(V[:k, 0], V[:k, 2])
            lf.set_data(F[:k, 0], F[:k, 2])
            dot.set_data([F[k - 1, 0]], [F[k - 1, 2]])
            txt.set_text(f"t = {t[k - 1]:4.1f} s\n\nerror now (mm)\n  VO    {ev[k - 1]:5.1f}\n  ours  {ef[k - 1]:5.1f}\n\n"
                         f"mean so far (mm)\n  VO    {ev[:k].mean():5.1f}\n  ours  {ef[:k].mean():5.1f}")
            writer.grab_frame()
    print("wrote", out, f"({len(P)} frames)")


if __name__ == "__main__":
    main()
