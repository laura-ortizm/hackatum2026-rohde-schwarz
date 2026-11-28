"""Merge tracks that belong to the same physical point (landmark fusion / implicit loop closures).

The front-end loses points when they leave the view or blur and re-creates them later with a NEW id.
The operator circles over the same body parts, so many "new" points are old ones. If we merge them,
the BA gets long-range constraints between distant frames, which removes drift.

Two tracks i, j are merged when (all must hold):
  - their 3D positions (triangulated with the refined poses) are closer than --radius-m
  - they are never observed in the same frame (else they are different points)
  - their SIFT descriptors (computed on the left image at one observation) are mutually nearest and
    below --max-desc (L2) with Lowe ratio < --ratio
Merging is transitive (union-find). Output: a new tracks.npz with relabelled point ids and the refined
poses as poses_init.

Usage:
    python merge_tracks.py <tracks_root> <pose_method> <out_root> [--seqs ...]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from bundle_adjust import init_points
from common import OUT_DIR, TRAIN_SEQS, load_timestamps, seq_dir
from evaluate import match_to_reference, parse_traj_file


def poses_from_method(method, seq):
    ts = load_timestamps(seq)
    e, _ = match_to_reference(ts, parse_traj_file(os.path.join(OUT_DIR, method, f"{seq}.txt")))
    T = np.tile(np.eye(4), (len(ts), 1, 1))
    T[:, :3, :3] = R.from_quat(e[:, 3:7]).as_matrix()
    T[:, :3, 3] = e[:, :3]
    return T


def read_gray_frames(seq, wanted):
    cap = cv2.VideoCapture(os.path.join(seq_dir(seq), "left.mp4"))
    out, k = {}, 0
    wanted = set(int(w) for w in wanted)
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if k in wanted:
            out[k] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        k += 1
    return out


class UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def merge(seq, a):
    d = dict(np.load(os.path.join(a.tracks_root, seq, "tracks.npz"), allow_pickle=False))
    obs = d["obs"].copy()
    T = poses_from_method(a.pose_method, seq)
    K, b = d["K"], float(d["baseline"])
    ids, X, ok = init_points(obs, T, K, b)
    idx_of = {p: i for i, p in enumerate(ids)}
    pidx = np.array([idx_of[int(p)] for p in obs[:, 1]])
    nP = len(ids)

    # frames where each point is seen (for the co-visibility test) and one representative observation
    order = np.argsort(pidx, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(pidx, minlength=nP))]
    frames = [set(obs[order[bounds[i]:bounds[i + 1]], 0].astype(int)) for i in range(nP)]
    rep = np.array([order[bounds[i] + (bounds[i + 1] - bounds[i]) // 2] for i in range(nP)])

    # SIFT descriptor of each point at its representative observation
    imgs = read_gray_frames(seq, obs[rep, 0])
    sift = cv2.SIFT_create()
    desc = np.full((nP, 128), np.nan, np.float32)
    by_frame = {}
    for i in np.where(ok)[0]:
        by_frame.setdefault(int(obs[rep[i], 0]), []).append(i)
    for f, pts in by_frame.items():
        kps = [cv2.KeyPoint(float(obs[rep[i], 2]), float(obs[rep[i], 3]), a.kp_size) for i in pts]
        kps2, D = sift.compute(imgs[f], kps)
        if D is None:
            continue
        # compute() may drop keypoints near the border; match back by position
        pos = {(round(k.pt[0], 2), round(k.pt[1], 2)): j for j, k in enumerate(kps2)}
        for i in pts:
            j = pos.get((round(float(obs[rep[i], 2]), 2), round(float(obs[rep[i], 3]), 2)))
            if j is not None:
                desc[i] = D[j]
    valid = ok & np.all(np.isfinite(desc), axis=1)

    vi = np.where(valid)[0]
    tree = cKDTree(X[vi])
    uf = UF(nP)
    n_merge = 0
    for ii, i in enumerate(vi):
        cand = [vi[j] for j in tree.query_ball_point(X[i], a.radius_m) if vi[j] != i]
        cand = [j for j in cand if not (frames[i] & frames[j])]
        if not cand:
            continue
        dist = np.linalg.norm(desc[cand] - desc[i], axis=1)
        o = np.argsort(dist)
        best = cand[o[0]]
        if dist[o[0]] > a.max_desc:
            continue
        if len(o) > 1 and dist[o[0]] > a.ratio * dist[o[1]]:
            continue
        # mutual nearest: best's nearest compatible candidate must be i
        cb = [vi[j] for j in tree.query_ball_point(X[best], a.radius_m) if vi[j] != best]
        cb = [j for j in cb if not (frames[best] & frames[j])]
        db = np.linalg.norm(desc[cb] - desc[best], axis=1)
        if cb[int(np.argmin(db))] != i:
            continue
        if uf.find(i) == uf.find(best):
            continue
        # geometric verification: the merged point must reproject well in ALL observations of both tracks
        rows = np.r_[order[bounds[i]:bounds[i + 1]], order[bounds[best]:bounds[best + 1]]]
        Xm = 0.5 * (X[i] + X[best])
        f = obs[rows, 0].astype(int)
        Xc = np.einsum("mji,mj->mi", T[f, :3, :3], Xm - T[f, :3, 3])
        if np.any(Xc[:, 2] <= 0.05):
            continue
        u = K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]
        v = K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]
        if np.max(np.hypot(u - obs[rows, 2], v - obs[rows, 3])) > a.max_reproj_px:
            continue
        uf.union(i, best)
        n_merge += 1
    roots = np.array([uf.find(i) for i in range(nP)])
    new_pid = roots[pidx]
    obs[:, 1] = new_pid
    # a merged group must not be seen twice in one frame: keep the first observation per (frame, point)
    _, first = np.unique(obs[:, :2].astype(np.int64), axis=0, return_index=True)
    obs = obs[np.sort(first)]
    out = dict(d)
    out["obs"] = obs
    out["poses_init"] = T
    os.makedirs(os.path.join(a.out_root, seq), exist_ok=True)
    np.savez_compressed(os.path.join(a.out_root, seq, "tracks.npz"), **out)
    L0 = np.bincount(pidx); L1 = np.bincount(np.unique(obs[:, :2].astype(int), axis=0)[:, 1])
    return seq, n_merge, float(np.median(L0[L0 > 0])), float(np.median(L1[L1 > 0])), float(np.percentile(L1[L1 > 0], 90))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracks_root"); ap.add_argument("pose_method"); ap.add_argument("out_root")
    ap.add_argument("--seqs", nargs="*", default=TRAIN_SEQS)
    ap.add_argument("--radius-m", type=float, default=0.02)
    ap.add_argument("--max-desc", type=float, default=200.0)
    ap.add_argument("--ratio", type=float, default=0.8)
    ap.add_argument("--kp-size", type=float, default=12.0)
    ap.add_argument("--max-reproj-px", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        for seq, n, l0, l1, p90 in ex.map(merge, a.seqs, [a] * len(a.seqs)):
            print(f"{seq}: merged {n} pairs | track length median {l0:.0f} -> {l1:.0f} (p90 {p90:.0f})", flush=True)


if __name__ == "__main__":
    main()
