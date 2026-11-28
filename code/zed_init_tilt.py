"""Mimic the reference's start-up tilt correction (ZED SDK behaviour found on seq01-10).

Finding: during the first ~1.1-1.4 s the reference orientation is tilted by 0.3-1.8 deg (about the
horizontal axes only); then it jumps to the corrected tilt. Hypothesis: at start-up the SDK sets the tilt
so that the accelerometer at the first frame points along gravity; the hand's acceleration biases that.

Model (in our own world frame, with our trajectory R_k):
    g_init = R_0 * R_ci * mean(acc over a short window around the first frame)   (what the SDK used)
    g_true = mean_k( R_k * R_ci * acc(t_k) ) over the whole sequence             (motion averages out)
    E      = minimal rotation taking g_init onto g_true
    frames k < k_jump get R_k <- E * R_k  (and p_k <- E * p_k)

Usage:
    python zed_init_tilt.py <in_method> <out_method> [--jump-frame 38] [--window-ms 100] [--eval]
"""
import argparse
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

from common import OUT_DIR, TEST_SEQS, TRAIN_SEQS, load_calib, load_imu, load_reference, load_timestamps, write_trajectory
from evaluate import match_to_reference, orientation_error, parse_traj_file, position_error


def tilt_offset(seq, t_img, Rs, window_ms=100.0, center_ms=0.0):
    t, acc, _ = load_imu(seq)
    Rci = load_calib(seq)["T_cam_imu"][:3, :3]
    acc_c = acc @ Rci.T
    t0 = t_img[0] + center_ms
    sel = np.abs(t - t0) <= window_ms / 2 if window_ms > 0 else [np.argmin(np.abs(t - t0))]
    g_init = Rs[0].apply(acc_c[sel].mean(0))
    a_frames = np.column_stack([np.interp(t_img, t, acc_c[:, i]) for i in range(3)])
    g_true = Rs.apply(a_frames).mean(0)
    E, _ = R.align_vectors([g_true], [g_init])   # E * g_init ~ g_true
    return E


def apply(p, q, E, k_jump):
    Rs = R.from_quat(q)
    q2, p2 = q.copy(), p.copy()
    q2[:k_jump] = (E * Rs[:k_jump]).as_quat()
    p2[:k_jump] = E.apply(p[:k_jump])
    return p2, q2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_method")
    ap.add_argument("out_method", nargs="?")
    ap.add_argument("--jump-frame", type=int, default=38)
    ap.add_argument("--window-ms", type=float, default=100.0)
    ap.add_argument("--center-ms", type=float, default=0.0)
    ap.add_argument("--invert", action="store_true", help="apply E^-1 instead (sign check)")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    seqs = TRAIN_SEQS if a.eval else TRAIN_SEQS + TEST_SEQS
    O0, O1, P0, P1 = [], [], [], []
    for s in seqs:
        f = os.path.join(OUT_DIR, a.in_method, f"{s}.txt")
        if not os.path.exists(f):
            continue
        ts = load_timestamps(s)
        e, _ = match_to_reference(ts, parse_traj_file(f))
        p, q = e[:, :3], e[:, 3:7]
        E = tilt_offset(s, ts, R.from_quat(q), a.window_ms, a.center_ms)
        if a.invert:
            E = E.inv()
        p2, q2 = apply(p, q, E, a.jump_frame)
        if a.out_method:
            write_trajectory(os.path.join(OUT_DIR, a.out_method, f"{s}.txt"), ts, p2, q2)
        if a.eval:
            ref = load_reference(s)
            o0, o1 = orientation_error(q, ref[:, 4:8]).mean(), orientation_error(q2, ref[:, 4:8]).mean()
            p0, p1 = position_error(p, ref[:, 1:4]).mean() * 1e3, position_error(p2, ref[:, 1:4]).mean() * 1e3
            O0.append(o0); O1.append(o1); P0.append(p0); P1.append(p1)
            print(f"{s}: predicted offset {np.rad2deg(E.magnitude()):.2f} deg | ori {o0:.4f} -> {o1:.4f} | pos {p0:.3f} -> {p1:.3f} mm")
    if a.eval:
        print(f"MEAN ori {np.mean(O0):.4f} -> {np.mean(O1):.4f} deg | pos {np.mean(P0):.3f} -> {np.mean(P1):.3f} mm")


if __name__ == "__main__":
    main()
