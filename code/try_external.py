"""Evaluate an external method (e.g. Laura's ORB-SLAM3) and test whether it improves our submission.

The method must already be in out/<method>/seqXX.txt for all 20 sequences (use import_traj.py for
ORB-SLAM3 output: `python import_traj.py <f_file> seqXX <method> --imu-frame --orb-frames`
for stereo-inertial).

Usage:
    python try_external.py orbslam3_si                # evaluate + test ensembles, no changes
    python try_external.py orbslam3_si --build        # also build hybrid_next + validate the zip if it helps

What it tests on seq01-10 (scored independently, like the official metric):
    positions:    current positions (ens_pos_v2fb)   vs  average of current + method
    orientation:  current ensemble (ens_ori_D)          vs  ensemble D + method
and counts in how many of the 10 sequences each candidate is better (consistency, not just the mean).
"""
import argparse
import os
import subprocess
import sys

import numpy as np

from common import OUT_DIR, TEST_SEQS, TRAIN_SEQS, load_reference
from evaluate import match_to_reference, orientation_error, parse_traj_file, position_error

POS_BASE = "ens_pos_v2fb"
ORI_MEMBERS = ["esteban_v2", "esteban_v5", "ba_kf3_g0.01", "ba_v4_g0.01"]
ORI_BASE = "ens_ori_D"
HERE = os.path.dirname(os.path.abspath(__file__))


def per_seq(method):
    P, O = [], []
    for s in TRAIN_SEQS:
        ref = load_reference(s)
        e, _ = match_to_reference(ref[:, 0], parse_traj_file(os.path.join(OUT_DIR, method, f"{s}.txt")))
        P.append(position_error(e[:, :3], ref[:, 1:4]).mean() * 1e3)
        O.append(orientation_error(e[:, 3:7], ref[:, 4:8]).mean())
    return np.array(P), np.array(O)


def run(*args):
    subprocess.run([sys.executable, *args], cwd=HERE, check=True, stdout=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--team", default="TumTumSahur")
    a = ap.parse_args()
    missing = [s for s in TRAIN_SEQS + TEST_SEQS if not os.path.exists(os.path.join(OUT_DIR, a.method, f"{s}.txt"))]
    if missing:
        raise SystemExit(f"{a.method} is missing {missing}")

    pm, om = per_seq(a.method)
    pb, _ = per_seq(POS_BASE)
    _, ob = per_seq(ORI_BASE)
    run("ensemble.py", "_try_pos", POS_BASE, a.method)
    run("ensemble.py", "_try_ori", *ORI_MEMBERS, a.method)
    pe, _ = per_seq("_try_pos")
    _, oe = per_seq("_try_ori")

    print(f"{a.method} alone:            pos {pm.mean():.3f} mm   ori {om.mean():.4f} deg")
    print(f"current submission:        pos {pb.mean():.3f} mm   ori {ob.mean():.4f} deg")
    print(f"pos: average with current  {pe.mean():.3f} mm  (better in {(pe < pb).sum()}/10 seqs)")
    print(f"ori: ensemble D + method   {oe.mean():.4f} deg (better in {(oe < ob).sum()}/10 seqs)")
    print("per seq pos (alone / current / averaged):")
    for s, x, y, z in zip(TRAIN_SEQS, pm, pb, pe):
        print(f"   {s}: {x:6.3f} {y:6.3f} {z:6.3f}")
    print("per seq orientation (alone / current / averaged):")
    for s, x, y, z in zip(TRAIN_SEQS, om, ob, oe):
        print(f"   {s}: {x:7.4f} {y:7.4f} {z:7.4f}")

    if a.build:
        pos_src = "_try_pos" if (pe.mean() < pb.mean() and (pe < pb).sum() >= 7) else POS_BASE
        ori_src = "_try_ori" if (oe.mean() < ob.mean() and (oe < ob).sum() >= 7) else ORI_BASE
        if pos_src == POS_BASE and ori_src == ORI_BASE:
            print("no consistent improvement (needs a lower mean AND >= 7/10 seqs better) -> submission unchanged")
            return
        run("combine.py", pos_src, ori_src, "hybrid_next")
        subprocess.run([sys.executable, "make_submission.py", os.path.join(OUT_DIR, "hybrid_next"), a.team], cwd=HERE, check=True)
        print(f"built hybrid_next from positions={pos_src}, orientations={ori_src}; zip updated")


if __name__ == "__main__":
    main()
