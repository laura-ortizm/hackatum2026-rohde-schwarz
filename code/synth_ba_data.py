"""Synthetic test case for bundle adjustment (for Varvara + Carles).

Uses the REAL reference poses of a sequence, invents 3D points in front of the camera,
projects them into left and right images with pixel noise + some outliers, and builds
a drifting initial trajectory (like frame-to-frame VO). A correct BA should bring the
initial trajectory back close to the reference.

Usage:
    python synth_ba_data.py seq01        -> out/synthetic/seq01.npz
                                            out/synth_init/seq01.txt  (initial poses, evaluable)
    python evaluate.py ../out/synth_init --seqs seq01          (error before BA)
    python evaluate.py ../out/<your_ba_output> --seqs seq01    (error after BA)

NPZ contents (this is also the interface the front-end should produce for real data):
    K (3,3), baseline (float, m), timestamps (N,) ms
    poses_init (N,4,4)  T_world_from_cam, initial guess (drifting)
    poses_gt   (N,4,4)  T_world_from_cam, reference (only for testing!)
    obs (M,5)  columns: frame_idx, point_id, u_left, v_left, u_right   [pixels]
               (rectified stereo: v_right == v_left)
    points_gt (P,3)     true 3D points in world frame (only for testing!)
    is_outlier (M,)     which observations were corrupted (only for testing!)
"""
import argparse
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

from common import OUT_DIR, load_calib, load_reference, write_trajectory


def to_T(p, q):
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, :3] = R.from_quat(q).as_matrix()
    T[:, :3, 3] = p
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq", nargs="?", default="seq01")
    ap.add_argument("--points", type=int, default=3000)
    ap.add_argument("--pixel-noise", type=float, default=0.3, help="std in px")
    ap.add_argument("--outliers", type=float, default=0.03, help="fraction of corrupted observations")
    ap.add_argument("--drift-rot-deg", type=float, default=0.02, help="per-frame rotation noise of the init")
    ap.add_argument("--drift-trans-mm", type=float, default=0.3, help="per-frame translation noise of the init")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    cal = load_calib(args.seq)
    K, b, W, H = cal["K"], cal["baseline"], cal["width"], cal["height"]
    ref = load_reference(args.seq)
    t = ref[:, 0]
    T_gt = to_T(ref[:, 1:4], ref[:, 4:8])
    N = len(t)

    # 3D points: in the viewing frustum of the middle frame, depth 0.5-2.5 m (mannequin + background)
    Tm = T_gt[N // 2]
    u = rng.uniform(0, W, args.points)
    v = rng.uniform(0, H, args.points)
    z = rng.uniform(0.5, 2.5, args.points)
    pc = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]
    P = pc @ Tm[:3, :3].T + Tm[:3, 3]

    # each point is "tracked" only during one random interval (like a real tracker losing it)
    start = rng.integers(0, N, args.points)
    life = rng.integers(15, 200, args.points)

    obs = []
    for k in range(N):
        Tcw = np.linalg.inv(T_gt[k])
        pc = P @ Tcw[:3, :3].T + Tcw[:3, 3]
        ul = K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]
        vl = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
        ur = K[0, 0] * (pc[:, 0] - b) / pc[:, 2] + K[0, 2]
        vis = (pc[:, 2] > 0.2) & (ul >= 0) & (ul < W) & (vl >= 0) & (vl < H) & (ur >= 0)
        vis &= (k >= start) & (k < start + life)
        for i in np.where(vis)[0]:
            obs.append((k, i, ul[i], vl[i], ur[i]))
    obs = np.array(obs, float)
    obs[:, 2:5] += rng.normal(0, args.pixel_noise, (len(obs), 3))
    is_out = rng.random(len(obs)) < args.outliers
    obs[is_out, 2:5] += rng.uniform(-30, 30, (is_out.sum(), 3))

    # drifting initial guess: chain the true relative motions with small noise
    T_init = [T_gt[0].copy()]
    for k in range(1, N):
        rel = np.linalg.inv(T_gt[k - 1]) @ T_gt[k]
        noise = np.eye(4)
        noise[:3, :3] = R.from_rotvec(rng.normal(0, np.deg2rad(args.drift_rot_deg), 3)).as_matrix()
        noise[:3, 3] = rng.normal(0, args.drift_trans_mm * 1e-3, 3)
        T_init.append(T_init[-1] @ rel @ noise)
    T_init = np.array(T_init)

    os.makedirs(os.path.join(OUT_DIR, "synthetic"), exist_ok=True)
    path = os.path.join(OUT_DIR, "synthetic", f"{args.seq}.npz")
    np.savez_compressed(path, K=K, baseline=b, timestamps=t, poses_init=T_init, poses_gt=T_gt,
                        obs=obs, points_gt=P, is_outlier=is_out)
    write_trajectory(os.path.join(OUT_DIR, "synth_init", f"{args.seq}.txt"), t,
                     T_init[:, :3, 3], R.from_matrix(T_init[:, :3, :3]).as_quat())

    per_frame = np.bincount(obs[:, 0].astype(int), minlength=N)
    track_len = np.bincount(obs[:, 1].astype(int))
    track_len = track_len[track_len > 0]
    print(f"wrote {path}")
    print(f"  {N} frames, {len(track_len)} points, {len(obs)} observations "
          f"({is_out.sum()} outliers), obs/frame median {np.median(per_frame):.0f} (min {per_frame.min()}), "
          f"track length median {np.median(track_len):.0f} frames")


if __name__ == "__main__":
    main()
