"""Fuse visual orientations with the gyro (orientation only; positions are copied unchanged).

Unknowns: small corrections d_k (rotation vectors) with R_k = R_vo_k Exp(d_k).
Cost (linear least squares, sparse):
    sum_k ||d_k||^2 / s_vo^2                                   stay close to the visual orientation
  + sum_k ||e_k + d_{k+1} - M_k d_k||^2 / s_gyro^2             agree with the gyro increments
with e_k = Log(G_k^T R_vo_k^T R_vo_{k+1}), M_k = R_vo_{k+1}^T R_vo_k (first-order).
Only the ratio lam = s_vo^2 / s_gyro^2 matters. Iterated twice (re-linearised).
Camera-IMU time offset estimated per sequence from the visual trajectory itself (works on seq11-20).

Usage:
    python fuse_gyro_rot.py <in_method> --cv                  # choose lam by leave-one-out on seq01-10
    python fuse_gyro_rot.py <in_method> <out_method> --lam 10
"""
import argparse
import os

import numpy as np
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation as R

from common import OUT_DIR, TEST_SEQS, TRAIN_SEQS, load_reference, load_timestamps, write_trajectory
from evaluate import match_to_reference, orientation_error, parse_traj_file
from imu_calib import estimate_td_from_traj, gyro_relative_rotations


def fuse(q_vo, G, lam, iters=2):
    Rv = R.from_quat(q_vo)
    N = len(Rv)
    ok = np.all(np.isfinite(G), axis=1)
    Gr = R.from_rotvec(np.where(ok[:, None], G, 0.0))
    Rcur = Rv
    for _ in range(iters):
        e = (Gr.inv() * Rcur[:-1].inv() * Rcur[1:]).as_rotvec()
        M = (Rcur[1:].inv() * Rcur[:-1]).as_matrix()           # (N-1,3,3)
        rows, cols, vals = [], [], []
        for k in range(N - 1):                                   # residual rows 3k..3k+2
            for i in range(3):
                rows.append(3 * k + i); cols.append(3 * (k + 1) + i); vals.append(1.0)
                for j in range(3):
                    rows.append(3 * k + i); cols.append(3 * k + j); vals.append(-M[k, i, j])
        W = diags(np.repeat(ok.astype(float), 3))               # drop intervals without IMU data
        J = W @ coo_matrix((vals, (rows, cols)), shape=(3 * (N - 1), 3 * N)).tocsr()
        e = e * ok[:, None]
        # prior towards the visual orientation: d_vo = Log(Rcur^-1 R_vo)
        d_vo = (Rcur.inv() * Rv).as_rotvec().ravel()
        A = identity(3 * N) + lam * (J.T @ J)
        b = d_vo - lam * (J.T @ e.ravel())
        d = spsolve(A.tocsc(), b).reshape(N, 3)
        Rcur = Rcur * R.from_rotvec(d)
    return Rcur.as_quat()


def prepare(method, seq):
    ts = load_timestamps(seq)
    e, _ = match_to_reference(ts, parse_traj_file(os.path.join(OUT_DIR, method, f"{seq}.txt")))
    td, bias, _ = estimate_td_from_traj(seq, ts, e[:, 3:7])
    G, ok = gyro_relative_rotations(seq, ts, td)
    Rv = R.from_quat(e[:, 3:7])
    G[~ok] = np.nan   # no IMU coverage: fuse() drops these gyro residuals
    return ts, e[:, :3], e[:, 3:7], G, td


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_method")
    ap.add_argument("out_method", nargs="?")
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--cv", action="store_true")
    a = ap.parse_args()
    if a.cv:
        grid = [0, 1, 3, 10, 30, 100, 300, 1000, 3000]
        E = []
        for s in TRAIN_SEQS:
            ts, p, q, G, td = prepare(a.in_method, s)
            ref = load_reference(s)
            row = [orientation_error(fuse(q, G, l) if l > 0 else q, ref[:, 4:8]).mean() for l in grid]
            E.append(row)
            print(s, f"td={td:+.1f}ms", " ".join(f"{x:.4f}" for x in row), flush=True)
        E = np.array(E)
        loo = [E[i, np.delete(E, i, 0).mean(0).argmin()] for i in range(len(E))]
        print("mean per lambda:", dict(zip(grid, E.mean(0).round(4))))
        print(f"none {E[:, 0].mean():.4f} | leave-one-out {np.mean(loo):.4f} | best lambda on all {grid[E.mean(0).argmin()]}")
        return
    missing = [s for s in TEST_SEQS if not os.path.exists(os.path.join(OUT_DIR, a.in_method, f"{s}.txt"))]
    if missing:
        raise SystemExit(f"input is missing test sequences {missing}; refusing to write a partial method")
    for s in TRAIN_SEQS + TEST_SEQS:
        if not os.path.exists(os.path.join(OUT_DIR, a.in_method, f"{s}.txt")):
            continue
        ts, p, q, G, td = prepare(a.in_method, s)
        write_trajectory(os.path.join(OUT_DIR, a.out_method, f"{s}.txt"), ts, p, fuse(q, G, a.lam))
    print("wrote", os.path.join(OUT_DIR, a.out_method))


if __name__ == "__main__":
    main()
