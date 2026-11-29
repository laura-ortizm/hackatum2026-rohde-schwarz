"""Time-reversed stereo VO.

Frames are tracked from the last image back to the first. The gyroscope increment
fed to the tracker is R_(t+1 <- t), the inverse of the forward increment, so the
frontend still sees a causal stream. Observations and poses are then reindexed onto
the original timestamps. The bundle adjustment therefore uses the original IMU and
a completely independent set of tracks (opposite KLT drift, different births).

Usage (from the repo root):
    HACKATUM_DATA=... .venv/bin/python code/backward_vo.py --seqs seq10 seq01 seq04 \
        --out out/moonshot_bwd_v2 --workers 2
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "vo_challenge"))
sys.path.insert(0, str(REPO / "code"))

from common import write_trajectory  # noqa: E402
from config import StereoVOConfig  # noqa: E402
from data_loader import SequenceData  # noqa: E402
from imu import GyroIntegrator  # noqa: E402
from main import parse_overrides  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from vo_engine import StereoVO  # noqa: E402


def _decode_gray(path: Path, n: int, height: int, width: int, mmap_path: Path) -> np.memmap:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {path}")
    frames = np.memmap(mmap_path, dtype=np.uint8, mode="w+", shape=(n, height, width))
    try:
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"{path}: short read at frame {i}")
            if frame.shape[0] != height or frame.shape[1] != width:
                raise RuntimeError(f"{path}: frame {i} has shape {frame.shape}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            frames[i] = gray
        extra = cap.grab()
        if extra:
            raise RuntimeError(f"{path}: more frames than timestamps")
    finally:
        cap.release()
    frames.flush()
    return frames


def run_sequence(seq: str, data_dir: Path, out_root: Path, overrides: dict, cache_dir: Path) -> str:
    cv2.setNumThreads(2)
    data = SequenceData.load(data_dir / seq)
    n = len(data.timestamps)
    h, w = data.calibration.height, data.calibration.width
    cache_dir.mkdir(parents=True, exist_ok=True)
    left_path = cache_dir / f"{seq}_L.mmap"
    right_path = cache_dir / f"{seq}_R.mmap"
    t0 = perf_counter()
    try:
        left = _decode_gray(data.directory / "left.mp4", n, h, w, left_path)
        right = _decode_gray(data.directory / "right.mp4", n, h, w, right_path)
        decode_s = perf_counter() - t0
        config = StereoVOConfig.from_overrides(overrides)
        engine = StereoVO(data.calibration, config)
        gyro = GyroIntegrator(data.imu, data.calibration.imu_to_left_camera)
        poses_proc = []
        pose = np.eye(4)
        for k, orig in enumerate(range(n - 1, -1, -1)):
            imu_rotation = None
            if orig < n - 1:
                forward = gyro.relative_rotation(float(data.timestamps[orig]), float(data.timestamps[orig + 1]))
                if forward is not None:
                    imu_rotation = np.ascontiguousarray(forward.T)
            step, _ = engine.process(
                np.ascontiguousarray(left[orig]),
                np.ascontiguousarray(right[orig]),
                imu_rotation=imu_rotation,
            )
            pose = pose @ step.relative_transform
            poses_proc.append(pose.copy())
            if k == 0 or (k + 1) % 100 == 0 or k + 1 == n:
                print(f"{seq} backward {k + 1}/{n}", flush=True)
        poses_proc = np.stack(poses_proc)
        poses = poses_proc[::-1].copy()
        if engine.tracks is None or engine.tracks.observations().size == 0:
            raise RuntimeError(f"{seq}: backward VO exported no tracks")
        obs = engine.tracks.observations().copy()
        obs[:, 0] = (n - 1) - obs[:, 0]
        if obs[:, 0].min() < 0 or obs[:, 0].max() > n - 1:
            raise RuntimeError(f"{seq}: remapped frame index out of range")
        seq_dir = out_root / seq
        seq_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            seq_dir / "tracks.npz",
            K=data.calibration.camera_matrix,
            baseline=np.float64(data.calibration.baseline_m),
            timestamps=data.timestamps,
            poses_init=poses,
            obs=obs,
        )
        quats = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
        write_trajectory(str(seq_dir / "trajectory.txt"), data.timestamps, poses[:, :3, 3], quats)
        lengths = np.bincount(obs[:, 1].astype(np.int64))
        lengths = lengths[lengths > 0]
        print(
            f"{seq}: tracks={len(lengths)} obs={len(obs)} len_med={np.median(lengths):.1f} "
            f"decode={decode_s:.1f}s total={perf_counter() - t0:.1f}s",
            flush=True,
        )
    finally:
        for path in (left_path, right_path):
            if path.exists():
                path.unlink()
    return seq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("HACKATUM_DATA", "")))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", type=Path, default=REPO / "out" / "moonshot_cache")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    if not args.data_dir:
        ap.error("set HACKATUM_DATA or pass --data-dir")
    overrides = parse_overrides(args.overrides)
    args.out.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(args.workers, len(args.seqs)))
    print(f"backward VO: {args.seqs} workers={workers} -> {args.out}", flush=True)
    if workers == 1:
        for seq in args.seqs:
            run_sequence(seq, args.data_dir, args.out, overrides, args.cache)
        return
    with ProcessPoolExecutor(workers) as pool:
        futures = {
            pool.submit(run_sequence, seq, args.data_dir, args.out, overrides, args.cache): seq
            for seq in args.seqs
        }
        for fut in as_completed(futures):
            seq = futures[fut]
            fut.result()
            print(f"done {seq}", flush=True)


if __name__ == "__main__":
    main()
