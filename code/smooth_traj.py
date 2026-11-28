"""Post-processing smoother (motion prior) for any trajectory method.

Position: minimise ||x - y||^2 + lam * ||D2 x||^2 per axis (D2 = second difference).
Rotation: same on the rotation vectors relative to a local mean (small-angle), done in the
tangent space of each frame's neighbourhood: we smooth the relative rotations' log-map.

Usage:
    python smooth_traj.py <in_method> <out_method> --lam-pos 30 [--lam-rot 30] [--seqs ...]
    python smooth_traj.py <in_method> --cv          # leave-one-out lambda selection on seq01-10
"""
import argparse
import os

import numpy as np
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation as R

from common import OUT_DIR, TEST_SEQS, TRAIN_SEQS, load_reference, load_timestamps, write_trajectory
from evaluate import match_to_reference, orientation_error, parse_traj_file, position_error


def smoother(n, lam):
    D = diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))
    return splu((identity(n) + lam * (D.T @ D)).tocsc())


def smooth(p, q, lam_pos, lam_rot):
    n = len(p)
    ps = p if lam_pos <= 0 else np.column_stack([smoother(n, lam_pos).solve(p[:, i]) for i in range(3)])
    if lam_rot <= 0:
        return ps, q
    Rs = R.from_quat(q)
    # rotvecs of R0^-1 R_k are continuous only while all rotations stay well below pi
    v = (Rs[0].inv() * Rs).as_rotvec()
    if np.linalg.norm(v, axis=1).max() > np.deg2rad(150):
        raise ValueError("rotation smoothing needs rotations < 150 deg from the first frame")
    lu = smoother(n, lam_rot)
    vs = np.column_stack([lu.solve(v[:, i]) for i in range(3)])
    return ps, (Rs[0] * R.from_rotvec(vs)).as_quat()


def load(method, seq):
    a = parse_traj_file(os.path.join(OUT_DIR, method, f"{seq}.txt"))
    e, _ = match_to_reference(load_timestamps(seq), a)
    return e[:, :3], e[:, 3:7]


def errors(method, lam_pos, lam_rot, seqs):
    P, O = [], []
    for s in seqs:
        ref = load_reference(s)
        p, q = load(method, s)
        ps, qs = smooth(p, q, lam_pos, lam_rot)
        P.append(position_error(ps, ref[:, 1:4]).mean() * 1e3)
        O.append(orientation_error(qs, ref[:, 4:8]).mean())
    return np.array(P), np.array(O)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_method")
    ap.add_argument("out_method", nargs="?")
    ap.add_argument("--lam-pos", type=float, default=0)
    ap.add_argument("--lam-rot", type=float, default=0)
    ap.add_argument("--seqs", nargs="*", default=TRAIN_SEQS + TEST_SEQS)
    ap.add_argument("--cv", action="store_true")
    a = ap.parse_args()

    if a.cv:
        grid = [0, 1, 3, 10, 30, 100, 300, 1000]
        Ep = np.array([errors(a.in_method, l, 0, TRAIN_SEQS)[0] for l in grid]).T   # (10, G)
        Eo = np.array([errors(a.in_method, 0, l, TRAIN_SEQS)[1] for l in grid]).T
        for name, E in (("position mm", Ep), ("orientation deg", Eo)):
            loo = [E[i, np.delete(E, i, 0).mean(0).argmin()] for i in range(len(E))]
            print(f"{name}: per-lambda mean", dict(zip(grid, E.mean(0).round(4))))
            print(f"   best lambda per seq {[grid[j] for j in E.argmin(1)]}; none {E[:, 0].mean():.4f} | "
                  f"leave-one-out {np.mean(loo):.4f} | chosen on all: lambda={grid[E.mean(0).argmin()]}")
        return

    for s in a.seqs:
        if not os.path.exists(os.path.join(OUT_DIR, a.in_method, f"{s}.txt")):
            continue
        p, q = load(a.in_method, s)
        ps, qs = smooth(p, q, a.lam_pos, a.lam_rot)
        write_trajectory(os.path.join(OUT_DIR, a.out_method, f"{s}.txt"), load_timestamps(s), ps, qs)
    print("wrote", os.path.join(OUT_DIR, a.out_method))


if __name__ == "__main__":
    main()
