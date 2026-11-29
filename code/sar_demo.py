"""'Patch + Pose = Image': what a handheld radar would see with OUR tracked trajectories.

Simulation (supporting material for the Task 2 pitch):
- Real hand-held trajectory of a training recording (the reference is treated as the true path).
- Hidden scene on a plane D metres in front of the device (inside a wall): a water pipe, a wet patch, a screw.
- Monostatic stepped-frequency radar at the left camera: echoes simulated from every frame's TRUE pose.
- Image by phase-only backprojection using a pose ESTIMATE: truth, our final trajectory (hybrid_v6), visual odometry
  only, and "no tracking" (every shot placed at the mean position). Estimates are rigidly aligned to the truth first
  (like the official metric), so only the relative errors that defocus an image remain.
- Two radar bands: 3-10 GHz (the prototype, whole scene) and 76-81 GHz (mm-wave, one isolated point).

Caveats (also on the slides): ideal point scatterers on a known plane; no noise, wall, dispersion or multipath; cos^2
beam; phase centre at the camera; no extrinsic or synchronisation errors; ideal rigid registration; limited spatial
sampling. A simulation, not an experimental validation.

Usage:
    python sar_demo.py [--seq seq01] [--depth 0.30] [--step 1]   # simulate, save out/sar_demo_<seq>.npz, plot
    python sar_demo.py --seq seq01 --replot                      # plot again from the saved npz (no simulation)
Writes pitch/figures/8_sar_demo.png and the text-free slide panels pitch/figures/sar/<band>_<track>.png.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial.transform import Rotation as R

from common import OUT_DIR, PROJECT_DIR, load_reference
from evaluate import kabsch, match_to_reference, parse_traj_file

C = 299_792_458.0
INK, INK2 = "#191919", "#666666"
CMAP = LinearSegmentedColormap.from_list("one_hue", ["#ffffff", "#9cc3f0", "#257de0", "#0b2d5c"])
NFREQ = 48
TRACKS = {"truth": "Truth (reference)", "ours": "Our tracking (Task 1)", "vo": "Visual odometry only",
          "none": "No tracking"}
# band key, label, frequencies, image centre (u, v) [m], half width [m], pixels, point-spread test (screw only)
BANDS = [
    ("uwb", "3–10 GHz (prototype)" + chr(10) + "whole scene", (3e9, 10e9), (0.0, 0.0), 0.15, None, False),
    ("mmw", "76–81 GHz (mm-wave)" + chr(10) + "one isolated point", (76e9, 81e9), (0.05, -0.08), 0.02, 151, True),
]


def scene(rng):
    """Scatterers (u, v, amplitude) on the hidden plane, metres."""
    pts = []
    for v in np.arange(-0.10, 0.101, 0.004):            # vertical water pipe at u = -0.07
        pts.append((-0.07, v, 1.0))
    for _ in range(60):                                   # wet patch (diffuse, strong): disc r = 3 cm at (0.06, 0.04)
        r, a = 0.03 * np.sqrt(rng.random()), 2 * np.pi * rng.random()
        pts.append((0.06 + r * np.cos(a), 0.04 + r * np.sin(a), 0.6 * rng.random() + 0.4))
    pts.append((0.05, -0.08, 2.0))                        # screw / bracket (point)
    return np.array(pts)


def plane_frame(Rs, P, depth):
    n = Rs[:, :, 2].mean(0); n /= np.linalg.norm(n)       # mean boresight (camera z)
    u = Rs[:, :, 0].mean(0); u -= u.dot(n) * n; u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return P.mean(0) + depth * n, u, v, n


def simulate(P_true, Rs_true, S3, amp, freqs):
    """Echo d[k, f] for every pose k (two-way phase, 1/R^2 spreading, cos^2 beam)."""
    d = np.zeros((len(P_true), len(freqs)), complex)
    for k in range(len(P_true)):
        vec = S3 - P_true[k]
        Rk = np.linalg.norm(vec, axis=1)
        cosb = np.clip((vec @ Rs_true[k][:, 2]) / Rk, 0, 1)
        w = amp * cosb**2 / Rk**2
        d[k] = (w[None, :] * np.exp(-1j * 4 * np.pi * freqs[:, None] * Rk[None, :] / C)).sum(1)
    return d


def backproject(d, P_est, grid3, freqs):
    """Phase-only backprojection: undo the two-way phase each pixel would have from the ESTIMATED pose."""
    img = np.zeros(len(grid3), complex)
    for k in range(len(P_est)):
        Rk = np.linalg.norm(grid3 - P_est[k], axis=1)
        img += (d[k][None, :] * np.exp(1j * 4 * np.pi * freqs[None, :] * Rk[:, None] / C)).sum(1)
    return np.abs(img)


def load_est(method, seq, ref):
    e, _ = match_to_reference(ref[:, 0], parse_traj_file(os.path.join(OUT_DIR, method, f"{seq}.txt")))
    Rm, t = kabsch(e[:, :3], ref[:, 1:4])
    return e[:, :3] @ Rm.T + t


def npz_path(seq):
    return os.path.join(OUT_DIR, f"sar_demo_{seq}.npz")


def compute(a):
    rng = np.random.default_rng(0)
    ref = load_reference(a.seq)
    sel = slice(None, None, a.step)
    P_true = ref[sel, 1:4]
    Rs_true = R.from_quat(ref[sel, 4:8]).as_matrix()
    centre, u, v, n = plane_frame(Rs_true, P_true, a.depth)
    sc = scene(rng)
    S3 = centre + sc[:, :1] * u + sc[:, 1:2] * v
    tracks = {
        "truth": P_true,
        "ours": load_est("hybrid_v6", a.seq, ref)[sel],
        "vo": load_est("esteban_v2", a.seq, ref)[sel],
        # all shots assigned to one position; the mean is what a least-squares alignment of a constant path gives
        "none": np.repeat(P_true.mean(0, keepdims=True), len(P_true), 0),
    }
    out = {"seq": a.seq, "depth": a.depth, "nshots": len(P_true),
           "extent_m": np.ptp(P_true, axis=0)}
    for key in ("ours", "vo"):
        err = np.linalg.norm(tracks[key] - P_true, axis=1) * 1e3
        out[f"poserr_{key}_mean_mm"], out[f"poserr_{key}_rms_mm"] = err.mean(), np.sqrt((err**2).mean())
        print(f"pose error {key}: mean {err.mean():.2f} mm, rms {np.sqrt((err**2).mean()):.2f} mm", flush=True)
    for bkey, bname, (f0, f1), (cu, cv), half, npix, point_only in BANDS:
        npix = npix or a.npix
        freqs = np.linspace(f0, f1, NFREQ)
        g = np.linspace(-half, half, npix)
        GU, GV = np.meshgrid(cu + g, cv + g)
        grid3 = centre + GU.reshape(-1, 1) * u + GV.reshape(-1, 1) * v
        S_row, amp_row = (S3[-1:], sc[-1:, 2]) if point_only else (S3, sc[:, 2])
        d = simulate(P_true, Rs_true, S_row, amp_row, freqs)
        ref_img = None
        for t in TRACKS:
            img = backproject(d, tracks[t], grid3, freqs).reshape(npix, npix)
            if ref_img is None:
                ref_img = img
            out[f"img_{bkey}_{t}"] = (img / ref_img.max()).astype(np.float32)   # common scale per band
            out[f"corr_{bkey}_{t}"] = np.corrcoef(img.ravel(), ref_img.ravel())[0, 1]
            out[f"peak_{bkey}_{t}"] = 20 * np.log10(img.max() / ref_img.max())
            print(f"{bname.splitlines()[0]:22s} {TRACKS[t]:24s} correlation with truth image: "
                  f"{out[f'corr_{bkey}_{t}']:.3f}  peak {out[f'peak_{bkey}_{t}']:+.1f} dB", flush=True)
        out[f"ext_{bkey}"] = np.array([cu - half, cu + half, cv - half, cv + half]) * 100   # cm
    np.savez(npz_path(a.seq), **out)
    print("saved", npz_path(a.seq), flush=True)
    return out


def to_db(norm):
    return 20 * np.log10(np.maximum(norm, 1e-3))


def plot_full(D, seq, depth):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.9))
    for i, (bkey, bname, _, (cu, cv), *_rest) in enumerate(BANDS):
        ext = D[f"ext_{bkey}"]
        for j, (t, tname) in enumerate(TRACKS.items()):
            corr, peak_db = float(D[f"corr_{bkey}_{t}"]), float(D[f"peak_{bkey}_{t}"])
            ax = axes[i, j]
            im = ax.imshow(to_db(D[f"img_{bkey}_{t}"]), extent=ext, origin="lower", cmap=CMAP, vmin=-25, vmax=0)
            if peak_db < -25:                                  # nothing above the colour scale: say so explicitly
                ax.text(cu * 100, cv * 100, f"peak below −25 dB{chr(10)}of the reference ({peak_db:.0f} dB)",
                        ha="center", va="center", color=INK2, fontsize=10.5)
            extra = f" · peak {peak_db:.0f} dB" if peak_db < -1 else ""
            ax.set_title(tname + chr(10) + f"match with truth {corr:.2f}{extra}", fontsize=10.5, color=INK)
            ax.tick_params(labelsize=8, colors=INK2)
            if j == 0:
                ax.set_ylabel(bname + chr(10) + "v (cm)", fontsize=10.5, color=INK)
            ax.set_xlabel("u (cm)", fontsize=9, color=INK2)
        cb = fig.colorbar(im, ax=axes[i, :].tolist(), fraction=0.015, pad=0.01)
        cb.set_label("dB relative to the reference image peak", color=INK2, fontsize=9)
        cb.ax.tick_params(labelsize=8, colors=INK2)
    ax = axes[0, 0]
    ax.annotate("pipe", (-7, 11), color=INK, fontsize=9, ha="center")
    ax.annotate("wet patch", (6, 8.2), color=INK, fontsize=9, ha="center")
    fig.suptitle(f"Patch + pose = image: simulated hidden objects {int(depth * 100)} cm in front of the device, "
                 f"imaged from the real hand-held trajectory of {seq}", fontsize=12.5, color=INK, x=0.01, ha="left")
    out = os.path.join(PROJECT_DIR, "pitch", "figures", "8_sar_demo.png")
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)
    print("wrote", out)


def plot_panels(D):
    """Square, text-free panels for the slides (labels are written on the slide itself)."""
    outdir = os.path.join(PROJECT_DIR, "pitch", "figures", "sar")
    os.makedirs(outdir, exist_ok=True)
    for bkey, *_ in BANDS:
        for t in TRACKS:
            fig = plt.figure(figsize=(4, 4), dpi=150)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_axis_off()
            ax.imshow(to_db(D[f"img_{bkey}_{t}"]), origin="lower", cmap=CMAP, vmin=-25, vmax=0,
                      interpolation="bilinear")
            fig.savefig(os.path.join(outdir, f"{bkey}_{t}.png"), facecolor="white")
            plt.close(fig)
    # dark variant of our-tracking image for the cover slide (deck colours: navy -> blue -> sky -> paper)
    dark = LinearSegmentedColormap.from_list("dark_one_hue", ["#0F2235", "#1A62C4", "#7FB2F0", "#F5F3EE"])
    fig = plt.figure(figsize=(4, 4), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.imshow(to_db(D["img_uwb_ours"]), origin="lower", cmap=dark, vmin=-25, vmax=0, interpolation="bilinear")
    fig.savefig(os.path.join(outdir, "uwb_ours_dark.png"), facecolor="#0F2235")
    plt.close(fig)
    print("wrote panels to", outdir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="seq01")
    ap.add_argument("--depth", type=float, default=0.30)
    ap.add_argument("--step", type=int, default=2, help="use every n-th frame (speed)")
    ap.add_argument("--npix", type=int, default=121)
    ap.add_argument("--replot", action="store_true", help="plot from the saved npz without simulating")
    a = ap.parse_args()
    if a.replot:
        D = dict(np.load(npz_path(a.seq)))
    else:
        D = compute(a)
    plot_full(D, a.seq, float(D["depth"]))
    plot_panels(D)


if __name__ == "__main__":
    main()
