"""Combine the tracks of several front-end runs into ONE tracks.npz (more independent observations
for the same BA). Point ids are offset per run so landmarks from different runs never collide;
initial poses come from the first run.

Usage:
    python union_tracks.py <out_root> <tracks_root_1> <tracks_root_2> [...] [--seqs ...]
"""
import argparse
import os

import numpy as np

from common import TEST_SEQS, TRAIN_SEQS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_root")
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--seqs", nargs="*", default=TRAIN_SEQS + TEST_SEQS)
    a = ap.parse_args()
    for s in a.seqs:
        ds = [dict(np.load(os.path.join(r, s, "tracks.npz"), allow_pickle=False)) for r in a.roots]
        base = ds[0]
        for d in ds[1:]:
            if not np.allclose(d["timestamps"], base["timestamps"]) or not np.allclose(d["K"], base["K"]):
                raise SystemExit(f"{s}: runs disagree on timestamps or calibration")
        obs, offset = [], 0
        for d in ds:
            o = d["obs"].copy()
            o[:, 1] += offset
            offset = int(np.nanmax(o[:, 1])) + 1
            obs.append(o)
        out = {k: base[k] for k in ("K", "baseline", "timestamps", "poses_init")}
        out["obs"] = np.concatenate(obs)
        os.makedirs(os.path.join(a.out_root, s), exist_ok=True)
        np.savez_compressed(os.path.join(a.out_root, s, "tracks.npz"), **out)
        per = [len(o) for o in obs]
        print(f"{s}: {sum(per)} observations ({' + '.join(map(str, per))})")


if __name__ == "__main__":
    main()
