"""Run pinned ORB-SLAM3 on challenge data and preserve each independent attempt."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

from common import OUT_DIR, TEST_SEQS, TRAIN_SEQS, load_reference, load_timestamps
from ensemble import rot_align
from evaluate import evaluate_seq, kabsch
from export_euroc import export_sequence
from import_traj import import_trajectory
from imu_calib import estimate_td_from_traj

ORB_COMMIT = "0df83dde1c85c7ab91a0d47de7a29685d046f637"


def validate_trajectory(path, timestamps):
    poses = np.loadtxt(path, ndmin=2)
    if (poses.shape != (len(timestamps), 8) or not np.isfinite(poses).all()
            or not np.array_equal(poses[:, 0], timestamps)
            or not np.allclose(np.linalg.norm(poses[:, 4:8], axis=1), 1, atol=2e-7, rtol=0)):
        raise ValueError(f"{path}: invalid challenge trajectory")
    return poses


def vo_path(root, seq):
    if root is None:
        return None
    flat = root / f"{seq}.txt"
    return flat if flat.is_file() else root / seq / "trajectory.txt"


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def run_attempt(args, run, seq, repetition, export, timestamps, metadata):
    run.mkdir()
    name = f"{seq}_r{repetition}"
    raw = run / f"f_{name}.txt"
    log = run / "run.log"
    start = time.monotonic()
    with log.open("w") as stream:
        result = subprocess.run(
            ["/usr/bin/time", "-f", "%M", "-o", "peak_rss_kib.txt",
             str(args.exe), str(args.vocab), str(export / "orbslam3_stereo.yaml"),
             str(export), str(export / "times.txt"), name],
            cwd=run, stdout=stream, stderr=subprocess.STDOUT, check=False,
        )
    stats = dict(metadata, status="failed", returncode=result.returncode,
                 runtime_s=round(time.monotonic() - start, 3),
                 raw_bytes=raw.stat().st_size if raw.is_file() else 0)
    (run / "settings.yaml").write_bytes((export / "orbslam3_stereo.yaml").read_bytes())
    rss = run / "peak_rss_kib.txt"
    if rss.is_file() and rss.read_text().splitlines():
        peak = rss.read_text().splitlines()[-1]
        if peak.isdigit():
            stats["peak_rss_kib"] = int(peak)
    lines = log.read_text(errors="replace").splitlines()
    stats["tracking_log_events"] = [
        line for line in lines if re.search(r"\blost\b|\breset(?:t?ing)?\b|bad imu", line, re.I)
    ]
    stats["viba_stages_completed"] = [stage for stage in (1, 2) if f"end VIBA {stage}" in lines]
    stats["raw_frames"] = 0
    stats["raw_coverage"] = 0.0
    try:
        if not raw.is_file():
            raise ValueError(f"ORB returned {result.returncode} and produced no frame trajectory")
        output = run / "trajectory.txt"
        indices = import_trajectory(raw, seq, output, imu_frame=not args.stereo, orb_frames=True)
        validate_trajectory(output, timestamps)
        gaps = np.diff(np.r_[-1, indices, len(timestamps)]) - 1
        stats.update(raw_frames=len(indices), expected_frames=len(timestamps),
                     raw_coverage=len(indices) / len(timestamps),
                     longest_gap_frames=int(gaps.max()), output_bytes=output.stat().st_size)
        stats["status"] = ("valid" if result.returncode == 0 and stats["raw_coverage"] >= 0.95
                           and stats["longest_gap_frames"] <= 15 else "tracking_failed")
        if seq in TRAIN_SEQS:
            ref = load_reference(seq)
            if ref is not None:
                pe, oe, _ = evaluate_seq(output, ref)
                stats.update(position_mm=float(pe.mean() * 1e3), orientation_deg=float(oe.mean()))
    except (ValueError, OSError) as exc:
        stats["error"] = str(exc)
    write_json(run / "result.json", stats)
    print(f"{seq} r{repetition}: {stats['status']} ({stats['raw_coverage']:.1%} raw coverage)", flush=True)
    return stats


def agreement(runs, timestamps):
    pairs = []
    for j, (rep_b, path_b) in enumerate(runs):
        b = validate_trajectory(path_b, timestamps)
        for rep_a, path_a in runs[:j]:
            a = validate_trajectory(path_a, timestamps)
            # Compare only frames both runs tracked, before any gap filling.
            rows_a = orb_indices(path_a.parent, a[:, 0], rep_a)
            rows_b = orb_indices(path_b.parent, b[:, 0], rep_b)
            common = np.intersect1d(rows_a, rows_b)
            if len(common) < 3:
                continue
            pa, pb = a[common, 1:4], b[common, 1:4]
            r, t = kabsch(pb, pa)
            ra, rb = (Rotation.from_quat(p[common, 4:8]) for p in (a, b))
            pairs.append(dict(runs=[rep_a, rep_b], common_frames=len(common),
                              mean_mm=float(np.linalg.norm(pb @ r.T + t - pa, axis=1).mean() * 1e3),
                              mean_deg=float(np.rad2deg((ra.inv() * rot_align(rb, ra) * rb).magnitude()).mean())))
    return pairs


def orb_indices(run, timestamps, repetition):
    from import_traj import load_tool_output, orb_frame_indices

    seq = run.parent.name
    raw = load_tool_output(run / f"f_{seq}_r{repetition}.txt")
    return orb_frame_indices(raw[:, 0], timestamps)


def run_sequence(args, seq):
    timestamps = load_timestamps(seq)
    source = vo_path(args.vo, seq)
    metadata = dict(orb_commit=ORB_COMMIT, sequence=seq, settings=args.settings, stereo=args.stereo)
    if not args.stereo:
        vo = np.loadtxt(source, ndmin=2)
        if (vo.shape != (len(timestamps), 8) or not np.isfinite(vo).all()
                or not np.array_equal(vo[:, 0], timestamps)):
            raise ValueError(f"{source}: expected a complete VO trajectory on the original timestamps")
        td, _, residual = estimate_td_from_traj(seq, vo[:, 0], vo[:, 4:8])
        metadata.update(td_ms=round(td, 6), offset_residual_rad_s=float(residual),
                        offset_source=str(source.resolve()))

    root = args.out / f"{args.method}_raw" / seq
    root.mkdir(parents=True, exist_ok=True)
    valid = []
    with tempfile.TemporaryDirectory(prefix=f"{seq}-", dir=args.scratch) as temp:
        export = Path(temp) / seq
        endpoint_hold_ns = 0
        for repetition in range(1, args.runs + 1):
            run = root / f"r{repetition}"
            attempt = 1
            while run.exists():
                status = run / "result.json"
                if status.is_file():
                    prior = json.loads(status.read_text())
                    if any(prior.get(key) != value for key, value in metadata.items()):
                        raise ValueError(f"{run}: settings changed; choose a new --method")
                    if prior["status"] == "valid" or not args.retry_failed:
                        break
                attempt += 1
                run = root / f"r{repetition}-attempt{attempt}"
            if run.exists():
                stats = json.loads((run / "result.json").read_text())
            else:
                if not export.exists():
                    endpoint_hold_ns = export_sequence(seq, export, metadata.get("td_ms"), **args.settings)
                stats = run_attempt(args, run, seq, repetition, export, timestamps,
                                    dict(metadata, repetition=repetition, endpoint_hold_ns=endpoint_hold_ns))
            if stats["status"] == "valid":
                valid.append((repetition, run / "trajectory.txt"))
                publish(run / "trajectory.txt", args.out / f"{args.method}_r{repetition}" / f"{seq}.txt")
    write_json(root / "agreement.json", agreement(valid, timestamps))
    if valid:
        publish(valid[0][1], args.out / args.method / f"{seq}.txt")
    return len(valid)


def publish(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orb-dir", type=Path, required=True)
    parser.add_argument("--vo", type=Path, help="VO method directory for per-recording offsets")
    parser.add_argument("--out", type=Path, default=Path(OUT_DIR))
    parser.add_argument("--scratch", type=Path, help="Writable directory for one temporary EuRoC export")
    parser.add_argument("--method", help="Output name, use a fresh name for each parameter sweep")
    parser.add_argument("--seqs", nargs="+", choices=TRAIN_SEQS + TEST_SEQS,
                        default=["seq01", "seq10", *TRAIN_SEQS[1:-1], *TEST_SEQS])
    parser.add_argument("--runs", type=int, choices=range(1, 4), default=3)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--stereo", action="store_true", help="Run the plain stereo comparison")
    parser.add_argument("--features", type=int, default=1500)
    parser.add_argument("--noise-gyro", type=float, default=1.7e-3)
    parser.add_argument("--noise-acc", type=float, default=2.0e-2)
    parser.add_argument("--gyro-walk", type=float, default=1.9e-5)
    parser.add_argument("--acc-walk", type=float, default=3.0e-3)
    args = parser.parse_args()
    if not args.stereo and args.vo is None:
        parser.error("--vo is required for stereo-inertial runs")
    args.method = args.method or ("orbslam3_stereo" if args.stereo else "orbslam3_si")
    if Path(args.method).name != args.method or args.method in (".", ".."):
        parser.error("--method must be a single directory name")
    args.settings = {name: getattr(args, name) for name in
                     ("features", "noise_gyro", "noise_acc", "gyro_walk", "acc_walk")}
    if any(not np.isfinite(value) or value <= 0 for value in args.settings.values()):
        parser.error("feature count and IMU noise parameters must be positive and finite")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    args.scratch = (args.scratch or args.out).resolve()
    args.scratch.mkdir(parents=True, exist_ok=True)
    orb = args.orb_dir.resolve()
    head = subprocess.check_output(["git", "-C", str(orb), "rev-parse", "HEAD"], text=True).strip()
    if head != ORB_COMMIT:
        parser.error(f"expected ORB-SLAM3 {ORB_COMMIT}, found {head}")
    mode = "Stereo/stereo_euroc" if args.stereo else "Stereo-Inertial/stereo_inertial_euroc"
    args.exe = orb / "Examples" / mode
    args.vocab = orb / "Vocabulary" / "ORBvoc.txt"
    if not os.access(args.exe, os.X_OK) or not args.vocab.is_file():
        parser.error("ORB executable or vocabulary missing; run code/build_orbslam3.sh")
    incomplete = []
    for seq in args.seqs:
        try:
            count = run_sequence(args, seq)
            if count != args.runs:
                incomplete.append(seq)
        except (ValueError, OSError) as exc:
            print(f"{seq}: {exc}", flush=True)
            incomplete.append(seq)
    if incomplete:
        raise SystemExit(f"Incomplete sequences ({args.runs} valid runs requested): {', '.join(incomplete)}")


if __name__ == "__main__":
    main()
