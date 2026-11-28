"""Local replica of the R&S Task 1 metric (as described by the organisers on Discord).

- File: 8 numeric values per line, one text header tolerated, quaternions normalised.
  Malformed line / non-finite / duplicate timestamps -> invalid.
- Each reference timestamp is matched to the nearest estimate timestamp within 1 ms.
  Unmatched frames: carry last matched pose forward; frames before the first match take the first one.
- Position: one rigid transform (R, t; no scale, no reflection), least squares on positions only.
- Orientation: one constant rotation (world_est -> world_ref), least squares on orientations only.
- Per recording: mean error over frames. Overall: plain mean over recordings.

Usage:
    python evaluate.py <est_dir> [--seqs seq01 seq02 ...]
est_dir contains seqXX.txt files. Reference is read from DATA_DIR/seqXX/trajectory.txt.
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

from common import TRAIN_SEQS, load_reference


class InvalidFile(Exception):
    pass


def parse_traj_file(path):
    rows = []
    with open(path) as f:
        lines = f.read().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()  # trailing newlines are harmless
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            raise InvalidFile(f"{path}: empty line {i + 1}")
        parts = s.split()  # official format is whitespace-separated
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            if i == 0 and not rows:
                continue  # one header line tolerated
            raise InvalidFile(f"{path}: malformed line {i + 1}: {line!r}")
        if len(vals) != 8:
            raise InvalidFile(f"{path}: line {i + 1} has {len(vals)} values")
        rows.append(vals)
    if not rows:
        raise InvalidFile(f"{path}: empty")
    a = np.array(rows)
    if not np.all(np.isfinite(a)):
        raise InvalidFile(f"{path}: non-finite values")
    if len(np.unique(a[:, 0])) != len(a):
        raise InvalidFile(f"{path}: duplicate timestamps")
    q = a[:, 4:8]
    m = np.abs(q).max(axis=1, keepdims=True)
    if np.any(m == 0):
        raise InvalidFile(f"{path}: zero quaternion")
    q = q / m  # rescale first so huge values cannot overflow the norm
    a[:, 4:8] = q / np.linalg.norm(q, axis=1, keepdims=True)
    return a


def match_to_reference(ref_t, est):
    """Returns est poses (N_ref x 7) aligned to ref timestamps following the organisers' rules."""
    order = np.argsort(est[:, 0])
    est = est[order]
    et = est[:, 0]
    idx = np.searchsorted(et, ref_t)
    cand = np.stack([np.clip(idx - 1, 0, len(et) - 1), np.clip(idx, 0, len(et) - 1)], 1)
    d = np.abs(et[cand] - ref_t[:, None])
    best = cand[np.arange(len(ref_t)), d.argmin(1)]
    matched = d.min(1) <= 1.0
    if not matched.any():
        raise InvalidFile("no timestamp matches the reference")
    out_idx = np.empty(len(ref_t), int)
    first = np.argmax(matched)
    last = best[first]
    for k in range(len(ref_t)):
        if matched[k]:
            last = best[k]
        out_idx[k] = last  # carry forward; frames before first match take first match
    return est[out_idx, 1:8], matched.mean()


def kabsch(A, B):
    """R, t minimising sum ||R a_i + t - b_i||^2 (proper rotation)."""
    ma, mb = A.mean(0), B.mean(0)
    H = (A - ma).T @ (B - mb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    Rm = Vt.T @ D @ U.T
    return Rm, mb - Rm @ ma


def position_error(est_p, ref_p):
    Rm, t = kabsch(est_p, ref_p)
    e = np.linalg.norm(est_p @ Rm.T + t - ref_p, axis=1)
    return e


def orientation_error(est_q, ref_q):
    """Constant left rotation A: R_ref ≈ A R_est. Chordal least squares then angle error (deg).
    (The organisers' exact solver may differ slightly; chordal LS is the standard choice.)"""
    Re = R.from_quat(est_q).as_matrix()
    Rr = R.from_quat(ref_q).as_matrix()
    M = np.einsum("nij,nkj->ik", Rr, Re)  # sum R_ref R_est^T
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    A = U @ D @ Vt
    rel = R.from_matrix(np.einsum("ij,njk->nik", A, Re)).inv() * R.from_quat(ref_q)
    return np.rad2deg(rel.magnitude())


def evaluate_seq(est_path, ref):
    est = parse_traj_file(est_path)
    est7, match_frac = match_to_reference(ref[:, 0], est)
    pe = position_error(est7[:, :3], ref[:, 1:4])
    oe = orientation_error(est7[:, 3:7], ref[:, 4:8])
    return pe, oe, match_frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("est_dir")
    ap.add_argument("--seqs", nargs="*", default=TRAIN_SEQS)
    args = ap.parse_args()

    P, O = [], []
    print(f"{'seq':6s} {'pos_mm':>9s} {'pos_max':>9s} {'ori_deg':>9s} {'ori_max':>9s} {'match':>6s}")
    for s in args.seqs:
        ref = load_reference(s)
        path = os.path.join(args.est_dir, f"{s}.txt")
        if ref is None:
            print(f"{s}: no reference"); continue
        if not os.path.exists(path):
            print(f"{s}: MISSING"); continue
        try:
            pe, oe, mf = evaluate_seq(path, ref)
        except InvalidFile as e:
            print(f"{s}: INVALID ({e})"); continue
        P.append(pe.mean()); O.append(oe.mean())
        print(f"{s:6s} {pe.mean()*1000:9.3f} {pe.max()*1000:9.3f} {oe.mean():9.4f} {oe.max():9.4f} {mf:6.2f}")
    if P:
        print(f"{'MEAN':6s} {np.mean(P)*1000:9.3f} {'':9s} {np.mean(O):9.4f}   (over {len(P)} seqs)")


if __name__ == "__main__":
    sys.exit(main())
