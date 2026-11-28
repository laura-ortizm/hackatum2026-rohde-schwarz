"""Average the orientations of two methods (geodesic midpoint with weight w for method B).

Method B is first expressed in method A's world frame (one constant rotation, least squares),
then R = R_A Exp(w Log(R_A^-1 R_B)). Positions are taken from --pos-from (A or B).

Usage:
    python avg_orient.py <method_A> <method_B> <out_method> [--w 0.5] [--pos-from B]
"""
import argparse
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

from common import OUT_DIR, TEST_SEQS, TRAIN_SEQS, load_timestamps, write_trajectory
from evaluate import match_to_reference, parse_traj_file


def align(Ra, Rb):
    """Constant left rotation A minimising sum ||Rb_k - A Ra_k||_F^2."""
    M = np.einsum("nij,nkj->ik", Rb.as_matrix(), Ra.as_matrix())
    U, _, Vt = np.linalg.svd(M)
    return R.from_matrix(U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("out")
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--pos-from", choices=["A", "B"], default="B")
    x = ap.parse_args()
    missing = [s for s in TEST_SEQS for m in (x.a, x.b) if not os.path.exists(os.path.join(OUT_DIR, m, f"{s}.txt"))]
    if missing:
        raise SystemExit(f"inputs are missing test sequences {sorted(set(missing))}")
    n = 0
    for s in TRAIN_SEQS + TEST_SEQS:
        fa, fb = (os.path.join(OUT_DIR, m, f"{s}.txt") for m in (x.a, x.b))
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        ts = load_timestamps(s)
        ea, _ = match_to_reference(ts, parse_traj_file(fa))
        eb, _ = match_to_reference(ts, parse_traj_file(fb))
        Ra, Rb = R.from_quat(ea[:, 3:7]), R.from_quat(eb[:, 3:7])
        Rb = align(Rb, Ra) * Rb
        Rm = Ra * R.from_rotvec(x.w * (Ra.inv() * Rb).as_rotvec())
        p = (ea if x.pos_from == "A" else eb)[:, :3]
        write_trajectory(os.path.join(OUT_DIR, x.out, f"{s}.txt"), ts, p, Rm.as_quat())
        n += 1
    print(f"wrote {n} sequences to {os.path.join(OUT_DIR, x.out)}")


if __name__ == "__main__":
    main()
