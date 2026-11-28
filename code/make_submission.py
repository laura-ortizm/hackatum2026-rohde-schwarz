"""Validate seq11..seq20 estimates against timestamps.csv and build the flat submission zip.

Usage:
    python make_submission.py <est_dir> <team_name> [--out <dir>]   (default: HACKATUM/submissions)
Fails loudly if any file would be invalid or incomplete.
"""
import argparse
import os
import sys
import zipfile

import numpy as np

from common import SUBMISSION_DIR, TEST_SEQS, load_timestamps
from evaluate import InvalidFile, parse_traj_file


def check(est_dir):
    ok = True
    for s in TEST_SEQS:
        path = os.path.join(est_dir, f"{s}.txt")
        if not os.path.exists(path):
            print(f"[FAIL] {s}: missing"); ok = False; continue
        try:
            a = parse_traj_file(path)
        except InvalidFile as e:
            print(f"[FAIL] {s}: {e}"); ok = False; continue
        ts = load_timestamps(s)
        if len(a) != len(ts):
            print(f"[FAIL] {s}: {len(a)} poses vs {len(ts)} frames"); ok = False; continue
        dt = np.abs(a[:, 0] - ts).max()
        if dt > 0.5:
            print(f"[FAIL] {s}: timestamps differ by up to {dt:.3f} ms"); ok = False; continue
        print(f"[ OK ] {s}: {len(a)} poses, max |dt| = {dt:.4f} ms")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("est_dir")
    ap.add_argument("team")
    ap.add_argument("--out", default=SUBMISSION_DIR)
    args = ap.parse_args()
    if not check(args.est_dir):
        print("NOT zipping: fix the failures above."); return 1
    os.makedirs(args.out, exist_ok=True)
    zpath = os.path.join(args.out, f"submission_task1_{args.team}.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for s in TEST_SEQS:
            z.write(os.path.join(args.est_dir, f"{s}.txt"), arcname=f"{s}.txt")
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
    assert names == [f"{s}.txt" for s in TEST_SEQS], names
    print(f"Wrote {zpath} ({len(names)} files, flat)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
