"""Combine positions from one method with orientations from another.

The official metric aligns and scores position and orientation independently, so each can come
from whichever method is best for it.

Usage:
    python combine.py <pos_method> <ori_method> <out_method>
"""
import os
import sys

from common import OUT_DIR, TEST_SEQS, TRAIN_SEQS, load_timestamps, write_trajectory
from evaluate import match_to_reference, parse_traj_file


def main():
    pos_m, ori_m, out_m = sys.argv[1:4]
    missing = [s for s in TEST_SEQS for m in (pos_m, ori_m) if not os.path.exists(os.path.join(OUT_DIR, m, f"{s}.txt"))]
    if missing:
        raise SystemExit(f"inputs are missing test sequences {sorted(set(missing))}; refusing to write a partial method")
    n = 0
    for s in TRAIN_SEQS + TEST_SEQS:
        fp, fo = (os.path.join(OUT_DIR, m, f"{s}.txt") for m in (pos_m, ori_m))
        if not (os.path.exists(fp) and os.path.exists(fo)):
            print(f"skip {s} (missing input)")
            continue
        ts = load_timestamps(s)
        p, _ = match_to_reference(ts, parse_traj_file(fp))
        o, _ = match_to_reference(ts, parse_traj_file(fo))
        write_trajectory(os.path.join(OUT_DIR, out_m, f"{s}.txt"), ts, p[:, :3], o[:, 3:7])
        n += 1
    print(f"wrote {n} sequences to {os.path.join(OUT_DIR, out_m)}")


if __name__ == "__main__":
    main()
