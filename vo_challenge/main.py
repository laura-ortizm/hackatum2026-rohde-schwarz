import argparse
from contextlib import closing
import csv
from dataclasses import fields
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import matplotlib
import numpy as np
from scipy.spatial.transform import Rotation

from config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, StereoVOConfig
from data_loader import SequenceData
from evaluation import evaluate
from imu import GyroIntegrator
from vo_engine import MotionStep, StereoVO

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def save_plot(path: Path, positions: np.ndarray) -> None:
    x, y, z = positions.T
    fig = plt.figure(figsize=(12, 5.2))
    try:
        top = fig.add_subplot(1, 2, 1)
        top.plot(x, z)
        top.scatter(x[0], z[0], c="green", s=24, label="Start")
        top.scatter(x[-1], z[-1], c="red", s=24, label="End")
        top.set(xlabel="X right (m)", ylabel="Z forward (m)", title="X–Z view", aspect="equal")
        top.grid(alpha=0.25)
        top.legend()

        view = fig.add_subplot(1, 2, 2, projection="3d")
        view.plot(x, z, -y)
        view.scatter(x[[0, -1]], z[[0, -1]], -y[[0, -1]], c=["green", "red"], s=24)
        view.set(xlabel="X right (m)", ylabel="Z forward (m)", zlabel="−Y up (m)", title="3D path")
        view.set_box_aspect(np.maximum(np.ptp(positions[:, [0, 2, 1]], axis=0), 0.01))
        fig.subplots_adjust(left=0.08, right=0.90, bottom=0.12, top=0.90, wspace=0.25)
        fig.savefig(path, dpi=140, bbox_inches="tight", pad_inches=0.18)
    finally:
        plt.close(fig)


def save_tracks(
    path: Path,
    data: SequenceData,
    poses: np.ndarray,
    obs: np.ndarray,
    keyframes: dict,
    obs_relaxed: np.ndarray,
) -> None:
    """Write bundle-adjustment input in the layout of code/synth_ba_data.py.

    ``obs`` columns are (frame_idx, point_id, u_left, v_left, u_right). ``u_right`` is NaN
    where the right match failed. The same rows are stored again as ``obs_frame``,
    ``obs_point_id``, ``obs_u_left``, ``obs_v_left`` and ``obs_u_right``.

    ``obs_relaxed`` is ``uint8``, one flag per observation, in the same order and with the
    same length as ``obs`` (and therefore as every ``obs_*`` array). It is 1 when that
    sighting exists only because a fast-mode relaxation kept the left track, and 0 otherwise:

    * forward-backward error above the calm gate (``track_max_forward_backward_error_px``,
      0.5 px) and at most the fast gate (``track_fast_fb_error_px``, 1.25 px), or
    * reprojection error above the calm gate (``track_max_reprojection_px``, 2 px) on a
      frame where that gate was applied (the wider fast gate, or coast grace, is what kept
      the point), or
    * the left track was coasted through blur on this frame.

    Spawns and re-identifications are 0. The flag does not add, drop, or move any
    observation. A back-end can inflate ``sigma_px`` where the flag is 1; the factor agreed
    with the bundle adjustment is 2.5 = 1.25/0.5, applied a priori and not tuned per sequence.
    """
    n = len(poses)
    relaxed = np.ascontiguousarray(obs_relaxed, dtype=np.uint8)
    if relaxed.shape != (len(obs),):
        raise ValueError(f"obs_relaxed length {relaxed.shape[0]} does not match {len(obs)} observations")
    np.savez_compressed(
        path,
        K=data.calibration.camera_matrix,
        baseline=data.calibration.baseline_m,
        timestamps=data.timestamps[:n],
        poses_init=poses,
        obs=obs,
        obs_frame=obs[:, 0].astype(np.int32),
        obs_point_id=obs[:, 1].astype(np.int32),
        obs_u_left=obs[:, 2].astype(np.float32),
        obs_v_left=obs[:, 3].astype(np.float32),
        obs_u_right=obs[:, 4].astype(np.float32),
        obs_relaxed=relaxed,
        **keyframes,
    )


def save_results(
    directory: Path,
    data: SequenceData,
    poses: np.ndarray,
    steps: list[MotionStep],
    elapsed: float,
    debug_overlay: np.ndarray | None,
    engine: StereoVO | None = None,
) -> dict:
    n = len(steps)
    diagnostics = {
        field.name: np.asarray([getattr(step, field.name) for step in steps])
        for field in fields(MotionStep)
        if field.name != "relative_transform"
    }
    keyframes = {}
    if engine is not None:
        keyframe_indices = engine.keyframe_indices
        is_keyframe = np.zeros(n, dtype=bool)
        is_keyframe[keyframe_indices] = True
        keyframes = {"keyframe_indices": keyframe_indices, "is_keyframe": is_keyframe}
    np.savez_compressed(
        directory / "vo_frontend_output.npz",
        timestamps=data.timestamps[:n],
        relative_transforms=np.stack([step.relative_transform for step in steps]),
        poses=poses,
        **diagnostics,
        **keyframes,
    )
    if engine is not None and engine.tracks is not None:
        obs, obs_relaxed = engine.tracks.exported()
        save_tracks(directory / "tracks.npz", data, poses, obs, keyframes, obs_relaxed)
    positions = poses[:, :3, 3]
    quaternions = Rotation.from_matrix(poses[:, :3, :3]).as_quat()
    # Keep neighboring quaternion signs consistent for readers that interpolate.
    for index in range(1, n):
        if quaternions[index - 1] @ quaternions[index] < 0:
            quaternions[index] *= -1

    pose_columns = ("timestamp_ms", "tx", "ty", "tz", "qx", "qy", "qz", "qw")
    with (directory / "trajectory.txt").open("w", encoding="utf-8", newline="\n") as official, (
        directory / "trajectory.csv"
    ).open("w", encoding="utf-8", newline="") as debug:
        writer = csv.writer(debug)
        writer.writerow([*pose_columns, *diagnostics])
        for index, (timestamp, position, quaternion) in enumerate(
            zip(data.timestamp_tokens, positions, quaternions)
        ):
            pose_fields = [timestamp, *(f"{value:.10f}" for value in (*position, *quaternion))]
            official.write(" ".join(pose_fields) + "\n")
            writer.writerow([*pose_fields, *(value[index] for value in diagnostics.values())])

    save_plot(directory / "trajectory_plot.png", positions)
    if debug_overlay is not None and not cv2.imwrite(str(directory / "tracking_debug.png"), debug_overlay):
        raise RuntimeError("Could not write tracking_debug.png.")

    trusted = diagnostics["trust_vo"]
    tested = n - 1
    success = int(trusted.sum())
    metrics = {
        "frames": n,
        "sequence_frames": len(data.timestamps),
        "complete_sequence": n == len(data.timestamps),
        "tracked_steps": success,
        "failed_steps": tested - success,
        "failure_rate": float((tested - success) / tested) if tested else None,
        "median_tracked_features": float(np.median(diagnostics["tracked_features"][1:])) if tested else None,
        "median_inliers": float(np.median(diagnostics["inliers"][trusted])) if success else None,
        "median_inlier_ratio": float(np.median(diagnostics["inlier_ratio"][trusted])) if success else None,
        "median_reprojection_error_px": (
            float(np.median(diagnostics["reprojection_error_px"][trusted])) if success else None
        ),
        "processing_seconds": elapsed,
        "mean_ms_per_frame": elapsed * 1000 / n,
    }
    if data.ground_truth is not None:
        metrics["evaluation"] = evaluate(poses, data.ground_truth[:n])
    if engine is not None and engine.tracks is not None:
        metrics["tracks"] = engine.tracks.stats()
    (directory / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return metrics


def run(args: argparse.Namespace) -> None:
    data_root = args.data_dir.expanduser().resolve()
    sequence_dir = (data_root / args.sequence).resolve()
    output_dir = (args.output_dir.expanduser() / args.sequence).resolve()
    if output_dir.is_relative_to(data_root) or output_dir.is_relative_to(sequence_dir):
        raise ValueError("Choose an output directory outside the dataset.")
    data = SequenceData.load(sequence_dir)
    config = StereoVOConfig.from_overrides(getattr(args, "config_overrides", None) or {})
    engine = StereoVO(data.calibration, config)
    gyro = None if getattr(args, "no_imu", False) else GyroIntegrator(data.imu, data.calibration.imu_to_left_camera)
    cv2.setNumThreads(2)

    poses, steps = [], []
    pose = np.eye(4, dtype=np.float64)
    debug_overlay = None
    start = perf_counter()
    print(
        f"{args.sequence}: {data.calibration.width}x{data.calibration.height} stereo, "
        f"{len(data.timestamps)} timestamps, {len(data.imu)} IMU samples, "
        f"baseline={data.calibration.baseline_m:.5f} m",
        flush=True,
    )
    with closing(data.stereo_frames(args.max_frames)) as frames:
        for index, left, right in frames:
            frame_start = perf_counter()
            imu_rotation = None
            if gyro is not None and index > 0:
                imu_rotation = gyro.relative_rotation(data.timestamps[index - 1], data.timestamps[index])
            step, overlay = engine.process(
                left, right, debug=args.debug and debug_overlay is None, imu_rotation=imu_rotation
            )
            if overlay is not None:
                debug_overlay = overlay
            pose = pose @ step.relative_transform
            poses.append(pose)
            steps.append(step)
            if args.log_every and (index == 0 or (index + 1) % args.log_every == 0):
                processing_ms = (perf_counter() - frame_start) * 1000
                print(
                    f"{index + 1:04d} {data.timestamp_tokens[index]} ms {step.tracking_status:>12s} "
                    f"corners={step.detected_features} stereo={step.stereo_matches} "
                    f"3D={step.valid_3d_points} tracks={step.tracked_features} "
                    f"inliers={step.inliers} ratio={step.inlier_ratio:.2f} {processing_ms:.0f} ms",
                    flush=True,
                )

    elapsed = perf_counter() - start
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".export-") as temporary:
        staged = Path(temporary)
        metrics = save_results(staged, data, np.stack(poses), steps, elapsed, debug_overlay, engine)
        for artifact in staged.iterdir():
            artifact.replace(output_dir / artifact.name)
    print(
        f"Saved {len(poses)} poses ({metrics['tracked_steps']} tracked, "
        f"{metrics['failed_steps']} failed steps) to {output_dir}",
        flush=True,
    )
    if "tracks" in metrics:
        tracks = metrics["tracks"]
        print(
            f"tracks: n={tracks['tracks']} median={tracks['length_median']:.1f} "
            f"mean={tracks['length_mean']:.1f} p90={tracks['length_p90']:.1f} "
            f"obs/frame min={tracks['obs_per_frame_min']} "
            f"drop flow/geom={tracks['dropped_flow']}/{tracks['dropped_geometry']} "
            f"reid={tracks['reid']} coast={tracks['coast']} fast_frames={tracks['fast_frames']}",
            flush=True,
        )
    if "evaluation" in metrics:
        print(f"Rigid-aligned position RMSE: {metrics['evaluation']['position_rmse_m']:.4f} m")


def parse_overrides(items: list[str]) -> dict[str, str]:
    overrides = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"Expected KEY=VALUE, got {item!r}")
        overrides[key.strip()] = value.strip()
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="Metric stereo visual odometry for the hackaTUM dataset.")
    parser.add_argument("--sequence", default="seq01", choices=[f"seq{i:02d}" for i in range(1, 21)])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory containing seq01–seq20.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Run output root.")
    parser.add_argument("--max-frames", type=int, help="Process only the first N pairs.")
    parser.add_argument("--no-gui", action="store_true", help="Run headless (the default).")
    parser.add_argument("--debug", action="store_true", help="Save one image showing successful temporal tracks.")
    parser.add_argument("--log-every", type=int, default=20, help="Log every N frames (0 disables frame logs).")
    parser.add_argument("--no-imu", action="store_true", help="Ignore the gyroscope for tracking and fallback.")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
        help="Override a StereoVOConfig field, e.g. --set use_keyframes=false (repeatable).",
    )
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive.")
    if args.log_every < 0:
        parser.error("--log-every must be nonnegative.")
    try:
        args.config_overrides = parse_overrides(args.overrides)
    except ValueError as error:
        parser.error(str(error))
    try:
        run(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
