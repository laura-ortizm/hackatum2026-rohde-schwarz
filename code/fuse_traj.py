"""Average trajectories without requiring the full test set.

Same alignment as ensemble.py (rigid Kabsch on positions, one constant rotation on
orientations, then a chordal mean). Screening runs only have a few sequences.

Usage:
    python fuse_traj.py <out_method> <method1> <method2> [...] --seqs seq10 seq01 seq04
"""
import argparse
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

from common import OUT_DIR, load_timestamps, write_trajectory
from ensemble import rot_align
from evaluate import kabsch, match_to_reference, parse_traj_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--seqs", nargs="+", required=True)
    args = ap.parse_args()
    if len(args.methods) < 2:
        ap.error("need at least two methods")
    n = 0
    for seq in args.seqs:
        files = [os.path.join(OUT_DIR, m, f"{seq}.txt") for m in args.methods]
        missing = [f for f in files if not os.path.exists(f)]
        if missing:
            raise SystemExit(f"missing {missing}")
        ts = load_timestamps(seq)
        E = [match_to_reference(ts, parse_traj_file(f))[0] for f in files]
        P0 = E[0][:, :3]
        R0 = R.from_quat(E[0][:, 3:7])
        Ps, Ms = [], []
        for e in E:
            Rm, t = kabsch(e[:, :3], P0)
            Ps.append(e[:, :3] @ Rm.T + t)
            Ri = R.from_quat(e[:, 3:7])
            Ms.append((rot_align(Ri, R0) * Ri).as_matrix())
        P = np.mean(Ps, axis=0)
        M = np.mean(Ms, axis=0)
        U, _, Vt = np.linalg.svd(M)
        D = np.ones((len(M), 3))
        D[:, 2] = np.linalg.det(U @ Vt)
        Rmean = R.from_matrix(np.einsum("nij,nj,njk->nik", U, D, Vt))
        write_trajectory(os.path.join(OUT_DIR, args.out, f"{seq}.txt"), ts, P, Rmean.as_quat())
        n += 1
    print(f"wrote {n} sequences to {os.path.join(OUT_DIR, args.out)}")


if __name__ == "__main__":
    main()
