"""Run the bundle adjustment on front-end tracks (tracks.npz from Esteban's VO) for many sequences.

Usage:
    python run_ba_tracks.py <tracks_root> <method> [--seqs seq01 ...] [BA options]
tracks_root contains <seq>/tracks.npz. Writes out/<method>/<seq>.txt and out/<method>/<seq>_info.json.
Then: python evaluate.py ../out/<method>
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from bundle_adjust import run_ba
from common import OUT_DIR, TRAIN_SEQS, load_timestamps, write_trajectory
from imu_calib import estimate_td_from_traj, gyro_relative_rotations


def run_one(seq, a):
    raw = dict(np.load(os.path.join(a.tracks_root, seq, "tracks.npz"), allow_pickle=False))
    d = {k: raw[k] for k in ("K", "baseline", "timestamps", "poses_init", "obs")}
    if a.relaxed_sigma_factor is not None:   # down-weight observations kept only by a relaxed fast-motion gate
        if "obs_relaxed" not in raw or len(raw["obs_relaxed"]) != len(d["obs"]):
            raise ValueError(f"{seq}: --relaxed-sigma-factor needs an obs_relaxed array aligned with obs")
        d["obs"] = np.c_[d["obs"], np.where(raw["obs_relaxed"] > 0, a.relaxed_sigma_factor, 1.0)]
    ts = load_timestamps(seq)
    valid = (d["poses_init"].shape == (len(ts), 4, 4) and d["timestamps"].shape == ts.shape
             and np.all(np.isfinite(d["timestamps"])) and np.all(np.isfinite(d["poses_init"]))
             and np.max(np.abs(d["timestamps"] - ts)) <= 1e-3 and np.all(np.diff(ts) > 0))
    if not valid:
        raise ValueError(f"{seq}: tracks.npz does not have exactly one pose per frame of timestamps.csv")
    fr = d["obs"][:, 0]
    if not (np.all(fr == np.round(fr)) and fr.min() >= 0 and fr.max() < len(ts)):
        raise ValueError(f"{seq}: observation frame indices out of range")
    gyro = None
    info_extra = {}
    if a.sigma_gyro_deg is not None:
        q = Rot.from_matrix(d["poses_init"][:, :3, :3]).as_quat()
        td, bias, _ = estimate_td_from_traj(seq, ts, q)
        if a.td_ms is not None:
            td = a.td_ms
        info_extra.update(td_ms=td, bias_deg_s=np.rad2deg(bias).round(4).tolist())
        gyro, ok = gyro_relative_rotations(seq, ts, td, bias if a.use_bias else np.zeros(3))
        Rv = Rot.from_quat(q)
        gyro[~ok] = np.nan   # no IMU coverage: the BA drops these gyro residuals
    imu = None
    if a.accel:
        if a.sigma_gyro_deg is None:
            raise ValueError("--accel needs --sigma-gyro-deg (the time offset is estimated there)")
        imu = dict(seq=seq, td_ms=td, sigma_a=a.sigma_a, sigma_ba=a.sigma_ba, g_norm=a.g_norm,
                   b_g=bias if a.use_bias else np.zeros(3))   # same gyro bias as the gyro terms
    T, info = run_ba(d, keyframe_every=a.keyframe_every, min_track=a.min_track, sigma_px=a.sigma_px,
                     huber=a.huber, outlier_px=a.outlier_px, gyro_dR=gyro,
                     sigma_gyro_deg=a.sigma_gyro_deg, sigma_acc=a.sigma_acc, max_iter=a.max_iter, imu=imu)
    info.update(info_extra)
    out = os.path.join(OUT_DIR, a.method)
    write_trajectory(os.path.join(out, f"{seq}.txt"), ts, T[:, :3, 3], Rot.from_matrix(T[:, :3, :3]).as_quat())
    with open(os.path.join(out, f"{seq}_info.json"), "w") as f:
        json.dump(info, f, indent=1, default=float)
    return seq, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks_root")
    ap.add_argument("method")
    ap.add_argument("--seqs", nargs="*", default=TRAIN_SEQS)
    ap.add_argument("--keyframe-every", type=int, default=1)
    ap.add_argument("--min-track", type=int, default=2)
    ap.add_argument("--sigma-px", type=float, default=0.5)
    ap.add_argument("--huber", type=float, default=1.0)
    ap.add_argument("--outlier-px", type=float, default=None)
    ap.add_argument("--sigma-gyro-deg", type=float, default=None, help="per-frame gyro std; enables gyro terms")
    ap.add_argument("--use-bias", action="store_true")
    ap.add_argument("--relaxed-sigma-factor", type=float, default=None,
                    help="multiply sigma_px for observations flagged obs_relaxed in tracks.npz (e.g. 2.5)")
    ap.add_argument("--td-ms", type=float, default=None, help="override the estimated time offset (tests only)")
    ap.add_argument("--sigma-acc", type=float, default=None, help="m/s^2; enables motion prior")
    ap.add_argument("--accel", action="store_true", help="add accelerometer preintegration terms (A2)")
    ap.add_argument("--sigma-a", type=float, default=0.038, help="accelerometer noise density m/s^2/sqrt(Hz)")
    ap.add_argument("--sigma-ba", type=float, default=0.3, help="prior std of the accelerometer bias m/s^2")
    ap.add_argument("--g-norm", type=float, default=None, help="known |g| in m/s^2 (soft prior, sigma 0.005); free if omitted")
    ap.add_argument("--max-iter", type=int, default=20)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    if a.td_ms is not None and a.use_bias:
        ap.error("--td-ms cannot be combined with --use-bias (the bias is estimated for the estimated offset)")
    os.makedirs(os.path.join(OUT_DIR, a.method), exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for seq, info in ex.map(run_one, a.seqs, [a] * len(a.seqs)):
            print(seq, {k: info[k] for k in info if k in ("reproj_median_px", "seconds", "n_obs", "td_ms", "iters", "removed_obs", "final_cost", "gyro_cost", "g_norm", "b_a_est")}, flush=True)


if __name__ == "__main__":
    main()
