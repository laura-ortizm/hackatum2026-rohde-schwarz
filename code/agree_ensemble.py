"""Add an external method (e.g. ORB-SLAM3 stereo) to our ensembles only where it agrees with us.

Rule (no reference used): compute the mean distance between
the external positions and our positions after a rigid alignment. If it is above --thresh (2 mm, just above the largest
calm training value of 1.96 mm; fast seq10 is at 4.55 mm), the recording is treated as fast and we keep our own
trajectory. Stereo-only methods have no IMU, so in fast motion they drift where our IMU terms do not.

Otherwise positions = mean of ours and the external method; orientations = chordal mean of our 4-run ensemble plus the
external method (both via ensemble.py).

Usage:
    python agree_ensemble.py orbslam3_st3 hybrid_v10 --thresh 2.0 --pos-base ens_pos_v2fb_bias
Writes out/<name>_pos, out/<name>_ori and out/<name> for all 20 recordings, and prints the decisions and the training
score per recording.
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

from common import OUT_DIR, TEST_SEQS, TRAIN_SEQS, load_reference
from evaluate import kabsch, match_to_reference, orientation_error, parse_traj_file, position_error

POS_BASE = "ens_pos_v2fb"
ORI_MEMBERS = ["esteban_v2", "esteban_v5", "ba_kf3_g0.01", "ba_v4_g0.01"]
ORI_BASE = "ens_ori_D"
HERE = os.path.dirname(os.path.abspath(__file__))


def traj(method, seq):
    return parse_traj_file(os.path.join(OUT_DIR, method, f"{seq}.txt"))


def disagreement_mm(a, b, seq):
    A, B = traj(a, seq), traj(b, seq)
    if len(A) != len(B) or not np.allclose(A[:, 0], B[:, 0]):
        raise SystemExit(f"{seq}: {a} and {b} do not share timestamps")
    Rm, t = kabsch(B[:, 1:4], A[:, 1:4])
    return np.linalg.norm(B[:, 1:4] @ Rm.T + t - A[:, 1:4], axis=1).mean() * 1e3


def run(*args):
    subprocess.run([sys.executable, *args], cwd=HERE, check=True, stdout=subprocess.DEVNULL)


def score(method):
    P, O = [], []
    for s in TRAIN_SEQS:
        ref = load_reference(s)
        e, _ = match_to_reference(ref[:, 0], traj(method, s))
        P.append(position_error(e[:, :3], ref[:, 1:4]).mean() * 1e3)
        O.append(orientation_error(e[:, 3:7], ref[:, 4:8]).mean())
    return np.array(P), np.array(O)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("name")
    ap.add_argument("--thresh", type=float, default=2.0)
    ap.add_argument("--pos-base", default=POS_BASE, help="our position method (default ens_pos_v2fb)")
    a = ap.parse_args()
    pos_base = a.pos_base
    seqs = TRAIN_SEQS + TEST_SEQS
    run("ensemble.py", f"_{a.name}_allpos", pos_base, a.method)
    run("ensemble.py", f"_{a.name}_allori", *ORI_MEMBERS, a.method)
    for kind in ("pos", "ori"):
        os.makedirs(os.path.join(OUT_DIR, f"{a.name}_{kind}"), exist_ok=True)
    print(f"{'seq':6s} {'disagree':>9s}  decision")
    for s in seqs:
        d = disagreement_mm(pos_base, a.method, s)
        use = d <= a.thresh
        src_p = f"_{a.name}_allpos" if use else pos_base
        src_o = f"_{a.name}_allori" if use else ORI_BASE
        shutil.copyfile(os.path.join(OUT_DIR, src_p, f"{s}.txt"), os.path.join(OUT_DIR, f"{a.name}_pos", f"{s}.txt"))
        shutil.copyfile(os.path.join(OUT_DIR, src_o, f"{s}.txt"), os.path.join(OUT_DIR, f"{a.name}_ori", f"{s}.txt"))
        print(f"{s:6s} {d:7.2f} mm  {'add ' + a.method if use else 'fast: keep ours'}")
    run("combine.py", f"{a.name}_pos", f"{a.name}_ori", a.name)
    pb, ob = score(pos_base)[0], score(ORI_BASE)[1]
    pn, on = score(a.name)
    print(f"\ntraining: pos {pb.mean():.3f} -> {pn.mean():.3f} mm (better {int((pn < pb - 1e-9).sum())}/10, "
          f"worse {int((pn > pb + 1e-9).sum())}/10); ori {ob.mean():.4f} -> {on.mean():.4f} deg "
          f"(better {int((on < ob - 1e-9).sum())}/10, worse {int((on > ob + 1e-9).sum())}/10)")
    for s, x, y, u, v in zip(TRAIN_SEQS, pb, pn, ob, on):
        print(f"   {s}: pos {x:6.3f} -> {y:6.3f}   ori {u:.4f} -> {v:.4f}")


if __name__ == "__main__":
    main()
