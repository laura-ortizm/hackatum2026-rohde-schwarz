"""Average several trajectories of the same sequences (ensemble of independent runs).

Each method is first aligned to the first one (positions: rigid Kabsch; orientations: one constant
rotation, matching how the metric aligns), then positions are averaged and orientations are averaged
by the chordal mean (projection of the mean rotation matrix onto SO(3)).

Usage:
    python ensemble.py <out_method> <method1> <method2> [<method3> ...]
"""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

from common import OUT_DIR, TEST_SEQS, TRAIN_SEQS, load_timestamps, write_trajectory
from evaluate import kabsch, match_to_reference, parse_traj_file


def rot_align(Ra, Rb):
    """Constant left rotation A with Rb ~ A Ra (least squares)."""
    M = np.einsum("nij,nkj->ik", Rb.as_matrix(), Ra.as_matrix())
    U, _, Vt = np.linalg.svd(M)
    return R.from_matrix(U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt)


def main():
    out, methods = sys.argv[1], sys.argv[2:]
    if len(methods) < 2:
        raise SystemExit("need at least two methods")
    missing = [(m, s) for m in methods for s in TEST_SEQS if not os.path.exists(os.path.join(OUT_DIR, m, f"{s}.txt"))]
    if missing:
        raise SystemExit(f"missing inputs: {missing[:5]}")
    n = 0
    for s in TRAIN_SEQS + TEST_SEQS:
        files = [os.path.join(OUT_DIR, m, f"{s}.txt") for m in methods]
        if not all(os.path.exists(f) for f in files):
            continue
        ts = load_timestamps(s)
        E = [match_to_reference(ts, parse_traj_file(f))[0] for f in files]
        P0, R0 = E[0][:, :3], R.from_quat(E[0][:, 3:7])
        Ps, Ms = [], []
        for e in E:
            Rm, t = kabsch(e[:, :3], P0)
            Ps.append(e[:, :3] @ Rm.T + t)
            Ri = R.from_quat(e[:, 3:7])
            Ms.append((rot_align(Ri, R0) * Ri).as_matrix())
        P = np.mean(Ps, axis=0)
        M = np.mean(Ms, axis=0)
        U, _, Vt = np.linalg.svd(M)
        D = np.ones((len(M), 3)); D[:, 2] = np.linalg.det(U @ Vt)
        Rmean = R.from_matrix(np.einsum("nij,nj,njk->nik", U, D, Vt))
        write_trajectory(os.path.join(OUT_DIR, out, f"{s}.txt"), ts, P, Rmean.as_quat())
        n += 1
    print(f"wrote {n} sequences to {os.path.join(OUT_DIR, out)}")


if __name__ == "__main__":
    main()
