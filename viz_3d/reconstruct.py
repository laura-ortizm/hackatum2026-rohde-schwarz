"""Build a gravity-aligned 3D cache for one stereo sequence.

Coordinate frames
-----------------
Dataset / VO / BA poses are ``T_world_from_cam`` (OpenCV camera: +X right, +Y down,
+Z forward). A camera point maps to the world with ``p_world = R @ p_cam + t``.
Trajectory files are ``timestamp_ms tx ty tz qx qy qz qw`` (scipy / Three.js xyzw).

The viewer frame is a single rigid transform of that world: gravity maps to -Y
(Three.js Y up), the scan faces +Z, and the cloud centroid sits on the XZ origin
with the floor at y = 0. The same transform is applied to predicted poses, the
ground-truth trajectory, and the point cloud.

Ground truth is first brought into the estimated world with the official metric:
Kabsch / Umeyama (no scale) on positions, and one chordal rotation on orientations
(``code/evaluate.py``). Position and orientation errors shown in the HUD are that
metric, in millimetres and degrees.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
CACHE = ROOT / "cache"
UPLOADS = ROOT / "uploads"
sys.path.insert(0, str(REPO / "vo_challenge"))

from data_loader import SequenceData  # noqa: E402

PREFERRED_METHODS = (
    "hybrid_v8",
    "hybrid_v7",
    "hybrid_v6",
    "hybrid_v5",
    "ba_acc_kf2",
    "submission_task1",
    "ba_fastb_kf2acc",
    "ba_fast_b",
    "m2_v2_bg",
    "moonshot_v2_all_bias",
    "moonshot_v2_bias",
    "m2_base_v2",
    "esteban_stereo_boost_v2",
    "esteban_v2",
)

MIN_DEPTH_M = 0.20
MAX_DEPTH_M = 1.15
NEAR_RIG_M = 1.25
TARGET_KEYFRAMES = 32
VO_DRIVER = r"""
import sys
from pathlib import Path
from main import run
max_frames = None if sys.argv[4] == "-" else int(sys.argv[4])
class Args:
    pass
args = Args()
args.sequence = sys.argv[1]
args.data_dir = Path(sys.argv[2])
args.output_dir = Path(sys.argv[3])
args.max_frames = max_frames
args.no_gui = True
args.debug = False
args.log_every = 20
args.no_imu = False
args.overrides = []
args.config_overrides = {}
run(args)
"""


def data_root() -> Path:
    env = os.environ.get("HACKATUM_DATA")
    if env and Path(env).is_dir():
        return Path(env)
    for candidate in (
        REPO / "data",
        REPO / "vo_challenge" / "data" / "dataset_extracted",
        Path("/Users/estebanochoa/Projects/dataset_extracted"),
    ):
        if candidate.is_dir():
            return candidate
    return Path(env) if env else REPO / "data"


def ensure_dirs() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    UPLOADS.mkdir(parents=True, exist_ok=True)


def cache_dir(sequence_id: str) -> Path:
    return CACHE / sequence_id


def sequence_directory(sequence_id: str) -> Path | None:
    for root in (data_root(), UPLOADS):
        candidate = root / sequence_id
        if (candidate / "calibration.json").is_file():
            return candidate
    return None


def find_sequence_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"No such path: {path}")
    matches = []
    if path.is_file() and path.suffix.lower() == ".zip":
        raise ValueError("Extract the zip before calling find_sequence_root.")
    candidates = [path]
    if path.is_dir():
        candidates += list(path.glob("*")) + list(path.glob("*/*"))
    for candidate in candidates:
        if candidate.is_dir() and (candidate / "calibration.json").is_file():
            missing = [
                name
                for name in ("timestamps.csv", "imu.csv", "left.mp4", "right.mp4")
                if not (candidate / name).is_file()
            ]
            if missing:
                raise ValueError(f"{candidate} is missing {', '.join(missing)}")
            matches.append(candidate)
    if not matches:
        raise FileNotFoundError(f"No calibration.json sequence under {path}")
    matches.sort(key=lambda item: len(item.parts))
    return matches[0]


def submission_zip() -> Path | None:
    path = REPO / "submissions" / "submission_task1_TUM_TUM_Sahur.zip"
    return path if path.is_file() else None


def submission_trajectory(sequence_id: str) -> Path | None:
    archive = submission_zip()
    if archive is None:
        return None
    name = f"{sequence_id}.txt"
    with zipfile.ZipFile(archive) as handle:
        if name not in handle.namelist():
            return None
        dest = CACHE / "_submission" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_file():
            dest.write_bytes(handle.read(name))
        return dest


def trajectory_candidates(sequence_id: str) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    out = REPO / "out"
    if out.is_dir():
        for method in sorted(out.iterdir()):
            path = method / f"{sequence_id}.txt"
            if method.is_dir() and path.is_file():
                found.append((method.name, path))
    submitted = submission_trajectory(sequence_id)
    if submitted is not None:
        found.append(("submission_task1", submitted))
    return found


def available_methods(sequence_id: str) -> list[str]:
    names = [name for name, _ in trajectory_candidates(sequence_id)]
    rank = {name: index for index, name in enumerate(PREFERRED_METHODS)}
    return sorted(names, key=lambda name: (rank.get(name, 10_000), name))


def load_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines()):
        text = raw.strip()
        if not text:
            continue
        parts = text.split()
        try:
            values = [float(part) for part in parts]
        except ValueError:
            if line_number == 0 and not rows:
                continue
            raise ValueError(f"{path}: malformed line {line_number + 1}") from None
        if len(values) < 8:
            raise ValueError(f"{path}: expected at least 8 columns")
        rows.append(values[:8])
    if not rows:
        raise ValueError(f"{path}: empty trajectory")
    array = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{path}: non-finite values")
    timestamps = array[:, 0]
    positions = array[:, 1:4]
    quaternions = array[:, 4:8]
    quaternions /= np.linalg.norm(quaternions, axis=1, keepdims=True)
    rotations = Rotation.from_quat(quaternions).as_matrix()
    poses = np.tile(np.eye(4), (len(array), 1, 1))
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = positions
    return timestamps, positions, quaternions, poses


def kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimising ||source @ R.T + t - target||. Same solver as code/evaluate.py."""
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    covariance = (source - source_mean).T @ (target - target_mean)
    left, _, vh = np.linalg.svd(covariance)
    diagonal = np.diag([1.0, 1.0, np.sign(np.linalg.det(vh.T @ left.T))])
    rotation = vh.T @ diagonal @ left.T
    translation = target_mean - rotation @ source_mean
    return rotation, translation


def orientation_alignment(estimated_q: np.ndarray, reference_q: np.ndarray) -> np.ndarray:
    """A such that R_ref ≈ A @ R_est. Same chordal fit as code/evaluate.py."""
    estimated = Rotation.from_quat(estimated_q).as_matrix()
    reference = Rotation.from_quat(reference_q).as_matrix()
    moment = np.einsum("nij,nkj->ik", reference, estimated)
    left, _, vh = np.linalg.svd(moment)
    diagonal = np.diag([1.0, 1.0, np.sign(np.linalg.det(left @ vh))])
    return left @ diagonal @ vh


def align_ground_truth(
    est_t: np.ndarray,
    est_p: np.ndarray,
    est_q: np.ndarray,
    gt_t: np.ndarray,
    gt_p: np.ndarray,
    gt_q: np.ndarray,
) -> dict:
    order = np.argsort(est_t)
    est_t = est_t[order]
    est_p = est_p[order]
    est_q = est_q[order]
    index = np.searchsorted(est_t, gt_t)
    left = np.clip(index - 1, 0, len(est_t) - 1)
    right = np.clip(index, 0, len(est_t) - 1)
    choose_right = np.abs(est_t[right] - gt_t) < np.abs(est_t[left] - gt_t)
    nearest = np.where(choose_right, right, left)
    if np.max(np.abs(est_t[nearest] - gt_t)) > 1.0:
        raise ValueError("Trajectory timestamps do not match the ground truth within 1 ms.")
    matched_p = est_p[nearest]
    matched_q = est_q[nearest]
    rotation, translation = kabsch(matched_p, gt_p)
    position_error_m = np.linalg.norm(matched_p @ rotation.T + translation - gt_p, axis=1)
    alignment = orientation_alignment(matched_q, gt_q)
    estimated_R = Rotation.from_quat(matched_q).as_matrix()
    reference_R = Rotation.from_quat(gt_q).as_matrix()
    relative = Rotation.from_matrix(np.einsum("ij,njk->nik", alignment, estimated_R)).inv() * Rotation.from_matrix(
        reference_R
    )
    orientation_error_deg = np.degrees(relative.magnitude())
    gt_in_est_p = (gt_p - translation) @ rotation
    gt_in_est_R = np.einsum("ij,njk->nik", alignment.T, reference_R)
    return {
        "indices": nearest,
        "pos_err_mm": position_error_m * 1000.0,
        "ori_err_deg": orientation_error_deg,
        "gt_p": gt_in_est_p,
        "gt_R": gt_in_est_R,
        "mean_pos_mm": float(position_error_m.mean() * 1000.0),
        "mean_ori_deg": float(orientation_error_deg.mean()),
    }


def pick_trajectory(
    sequence_id: str, method: str, gt_timestamps: np.ndarray | None, gt_poses: np.ndarray | None
) -> tuple[str, Path]:
    candidates = trajectory_candidates(sequence_id)
    if method and method != "auto":
        for name, path in candidates:
            if name == method:
                return name, path
        raise FileNotFoundError(f"No cached trajectory {method} for {sequence_id}")
    if not candidates:
        raise FileNotFoundError(f"No cached trajectory for {sequence_id}")
    if gt_poses is not None and gt_timestamps is not None:
        best: tuple[float, str, Path] | None = None
        for name, path in candidates:
            try:
                timestamps, positions, quaternions, _ = load_trajectory(path)
                score = align_ground_truth(
                    timestamps, positions, quaternions, gt_timestamps, gt_poses[:, :3], gt_poses[:, 3:]
                )["mean_pos_mm"]
            except (OSError, ValueError):
                continue
            if best is None or score < best[0]:
                best = (score, name, path)
        if best is not None:
            return best[1], best[2]
    for preferred in PREFERRED_METHODS:
        for name, path in candidates:
            if name == preferred:
                return name, path
    return candidates[0]


def find_tracks(sequence_id: str, extra: Path | None = None) -> Path | None:
    matches: list[Path] = []
    if extra is not None and extra.is_file():
        return extra
    out = REPO / "out"
    if out.is_dir():
        matches = [path for path in out.glob(f"**/{sequence_id}/tracks.npz") if path.is_file()]
        matches += [path for path in out.glob(f"**/{sequence_id}/tracks.npz".replace("//", "/"))]
    if not matches and out.is_dir():
        matches = [
            path
            for path in out.rglob("tracks.npz")
            if path.parent.name == sequence_id
        ]
    if not matches:
        return None

    def rank(path: Path) -> tuple[int, int, int]:
        parts = set(path.parts)
        preferred = 0 if "fast_b" in parts or "m2_obs_flags_check" in parts else 1
        try:
            with np.load(path) as blob:
                has_relaxed = 0 if "obs_relaxed" in blob.files else 1
                count = int(blob["obs"].shape[0]) if "obs" in blob.files else 0
        except (OSError, ValueError, KeyError):
            return (2, 1, 0)
        return (preferred, has_relaxed, -count)

    matches.sort(key=rank)
    return matches[0]


def rotation_aligning(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    cross = np.cross(source, target)
    cosine = float(np.dot(source, target))
    if cosine > 0.999999:
        return np.eye(3)
    if cosine < -0.999999:
        axis = np.array([1.0, 0.0, 0.0]) if abs(source[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        axis = np.cross(source, axis)
        axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(axis * np.pi).as_matrix()
    skew = np.array(
        [[0.0, -cross[2], cross[1]], [cross[2], 0.0, -cross[0]], [-cross[1], cross[0], 0.0]]
    )
    sine = np.linalg.norm(cross)
    return np.eye(3) + skew + skew @ skew * ((1.0 - cosine) / (sine * sine))


def yaw_about_up(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def gravity_down(data: SequenceData, poses: np.ndarray) -> np.ndarray:
    """Unit gravity in the pose world (points down). Specific force points up."""
    imu = data.imu
    rotation_cam_imu = data.calibration.imu_to_left_camera[:3, :3]
    specific_force = imu[:, 1:4] @ rotation_cam_imu.T
    sample = np.column_stack(
        [np.interp(data.timestamps[: len(poses)], imu[:, 0], specific_force[:, axis]) for axis in range(3)]
    )
    gravity = -np.einsum("nij,nj->ni", poses[:, :3, :3], sample).mean(axis=0)
    norm = float(np.linalg.norm(gravity))
    if not np.isfinite(norm) or norm < 3.0 or norm > 20.0:
        gravity = poses[0, :3, 1].copy()
        norm = float(np.linalg.norm(gravity))
    return gravity / norm


def scene_alignment(poses: np.ndarray, points: np.ndarray, data: SequenceData) -> tuple[np.ndarray, np.ndarray]:
    down = gravity_down(data, poses)
    upright = rotation_aligning(down, np.array([0.0, -1.0, 0.0]))
    points_up = points @ upright.T
    positions_up = poses[:, :3, 3] @ upright.T
    centroid = points_up.mean(axis=0)
    cameras = positions_up.mean(axis=0)
    horizontal = np.array([centroid[0] - cameras[0], centroid[2] - cameras[2]])
    if np.linalg.norm(horizontal) < 0.05:
        forwards = np.einsum("ij,nj->ni", upright, poses[:, :3, 2])
        horizontal = np.array([forwards[:, 0].mean(), forwards[:, 2].mean()])
    yaw = yaw_about_up(-np.arctan2(horizontal[0], horizontal[1]))
    align = yaw @ upright
    rotated = points @ align.T
    floor = float(np.percentile(rotated[:, 1], 1.0))
    center = rotated.mean(axis=0)
    translation = np.array([-center[0], -floor, -center[2]])
    return align, translation


def apply_alignment(points: np.ndarray, align: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return points @ align.T + translation


def align_poses(poses: np.ndarray, align: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.tile(np.eye(4), (len(poses), 1, 1))
    out[:, :3, :3] = np.einsum("ij,njk->nik", align, poses[:, :3, :3])
    out[:, :3, 3] = poses[:, :3, 3] @ align.T + translation
    return out


def continuous_quaternions(quaternions: np.ndarray) -> np.ndarray:
    out = quaternions.copy()
    for index in range(1, len(out)):
        if out[index - 1] @ out[index] < 0:
            out[index] *= -1
    return out


def select_keyframes(angular_deg_s: np.ndarray, count: int = TARGET_KEYFRAMES) -> np.ndarray:
    total = len(angular_deg_s)
    count = int(min(count, max(4, total // 8)))
    speed = angular_deg_s.copy()
    if total > 1:
        speed[0] = speed[1]
    edges = np.linspace(0, total, count + 1).astype(int)
    chosen: list[int] = []
    minimum_gap = max(2, total // (count * 3))
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop <= start:
            continue
        local = int(np.argmin(speed[start:stop])) + start
        if chosen and local - chosen[-1] < minimum_gap:
            local = min(total - 1, chosen[-1] + minimum_gap)
        chosen.append(local)
    if chosen[-1] != total - 1 and total - 1 - chosen[-1] >= minimum_gap:
        chosen.append(total - 1)
    return np.unique(np.asarray(chosen, dtype=np.int32))


def make_matchers() -> tuple[cv2.StereoSGBM, cv2.StereoSGBM]:
    window = 5
    disparities = 96
    spec = dict(
        blockSize=window,
        P1=8 * window * window,
        P2=32 * window * window,
        disp12MaxDiff=2,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    left = cv2.StereoSGBM_create(minDisparity=0, numDisparities=disparities, **spec)
    right = cv2.StereoSGBM_create(minDisparity=-disparities, numDisparities=disparities, **spec)
    return left, right


def voxel_downsample(
    points: np.ndarray, colors: np.ndarray, times: np.ndarray, voxel: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = np.floor(points / voxel).astype(np.int32)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    count = int(inverse.max()) + 1
    sum_points = np.zeros((count, 3), dtype=np.float64)
    sum_colors = np.zeros((count, 3), dtype=np.float64)
    hits = np.zeros(count, dtype=np.float64)
    first = np.full(count, np.inf, dtype=np.float64)
    np.add.at(sum_points, inverse, points)
    np.add.at(sum_colors, inverse, colors)
    np.add.at(hits, inverse, 1.0)
    np.minimum.at(first, inverse, times)
    return (sum_points / hits[:, None]).astype(np.float32), (sum_colors / hits[:, None]).astype(np.uint8), first.astype(
        np.float32
    )


def statistical_outlier_mask(points: np.ndarray, neighbors: int = 12, deviation: float = 2.2) -> np.ndarray:
    if len(points) < neighbors + 8:
        return np.ones(len(points), dtype=bool)
    distances, _ = cKDTree(points).query(points, k=neighbors + 1, workers=-1)
    mean = distances[:, 1:].mean(axis=1)
    limit = float(mean.mean() + deviation * mean.std())
    return mean <= limit


def crop_near_rig(
    points: np.ndarray, colors: np.ndarray, times: np.ndarray, cameras: np.ndarray, radius: float = NEAR_RIG_M
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop far walls and disparity flyers. The subject stays within arm's reach of the paddle."""
    if len(points) == 0:
        return points, colors, times
    distance, _ = cKDTree(cameras).query(points, k=1, workers=-1)
    keep = distance <= radius
    if int(keep.sum()) < 5_000:
        return points, colors, times
    return points[keep], colors[keep], times[keep]


def fit_cloud(
    points: np.ndarray, colors: np.ndarray, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    voxel = 0.0045
    best = None
    for _ in range(8):
        down_points, down_colors, down_times = voxel_downsample(points, colors, times, voxel)
        keep = statistical_outlier_mask(down_points)
        down_points, down_colors, down_times = down_points[keep], down_colors[keep], down_times[keep]
        best = (down_points, down_colors, down_times, voxel)
        count = len(down_points)
        if 80_000 <= count <= 150_000:
            break
        if count > 150_000:
            voxel *= 1.25
            if voxel > 0.0075:
                choice = np.random.default_rng(0).choice(count, 140_000, replace=False)
                best = (down_points[choice], down_colors[choice], down_times[choice], voxel)
                break
        elif count < 80_000 and voxel > 0.0032:
            voxel = max(0.003, voxel * 0.84)
        else:
            break
    assert best is not None
    return best


def write_cloud(path: Path, points: np.ndarray, colors: np.ndarray, times: np.ndarray) -> None:
    points = np.ascontiguousarray(points, dtype=np.float32)
    colors = np.ascontiguousarray(colors, dtype=np.uint8)
    times = np.ascontiguousarray(times, dtype=np.float32)
    count = int(points.shape[0])
    position_offset = 32
    color_offset = position_offset + count * 12
    padding = (4 - ((color_offset + count * 3) % 4)) % 4
    time_offset = color_offset + count * 3 + padding
    blob = bytearray(time_offset + count * 4)
    blob[0:4] = b"VPC1"
    struct.pack_into("<IIIIII", blob, 4, count, position_offset, color_offset, time_offset, padding, 0)
    blob[position_offset : position_offset + count * 12] = points.tobytes()
    blob[color_offset : color_offset + count * 3] = colors.tobytes()
    blob[time_offset : time_offset + count * 4] = times.tobytes()
    path.write_bytes(blob)


def read_cloud(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blob = path.read_bytes()
    if blob[:4] != b"VPC1":
        raise ValueError(f"{path} is not a VPC1 cloud")
    count, position_offset, color_offset, time_offset, _, _ = struct.unpack_from("<IIIIII", blob, 4)
    points = np.frombuffer(blob, dtype=np.float32, count=count * 3, offset=position_offset).reshape(count, 3).copy()
    colors = np.frombuffer(blob, dtype=np.uint8, count=count * 3, offset=color_offset).reshape(count, 3).copy()
    times = np.frombuffer(blob, dtype=np.float32, count=count, offset=time_offset).copy()
    return points, colors, times


def write_tracks(path: Path, observations: np.ndarray, relaxed: np.ndarray, frame_count: int) -> None:
    count = int(len(observations))
    header = struct.pack("<4sIII", b"TRK1", count, int(frame_count), 0)
    if count == 0:
        path.write_bytes(header)
        return
    packed_id = observations[:, 1].astype(np.uint32)
    flag = relaxed.astype(np.uint32) & 1
    packed_id = packed_id | (flag << 31)
    records = np.zeros(count, dtype=[("frame", "<i4"), ("id", "<u4"), ("u", "<f4"), ("v", "<f4")])
    records["frame"] = observations[:, 0].astype(np.int32)
    records["id"] = packed_id
    records["u"] = observations[:, 2].astype(np.float32)
    records["v"] = observations[:, 3].astype(np.float32)
    path.write_bytes(header + records.tobytes())


def load_track_arrays(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.is_file():
        return None
    with np.load(path) as blob:
        observations = np.asarray(blob["obs"])
        if "obs_relaxed" in blob.files and len(blob["obs_relaxed"]) == len(observations):
            relaxed = np.asarray(blob["obs_relaxed"]).astype(np.uint8)
        else:
            relaxed = np.zeros(len(observations), dtype=np.uint8)
    finite = np.isfinite(observations[:, 2]) & np.isfinite(observations[:, 3])
    return observations[finite], relaxed[finite]


def velocities(poses: np.ndarray, time_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    linear = np.zeros(len(poses), dtype=np.float64)
    angular = np.zeros(len(poses), dtype=np.float64)
    if len(poses) < 2:
        return angular, linear
    dt = np.diff(time_s)
    dt[dt <= 1e-6] = 1e-6
    linear[1:] = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) / dt
    delta = Rotation.from_matrix(poses[:-1, :3, :3]).inv() * Rotation.from_matrix(poses[1:, :3, :3])
    angular[1:] = np.degrees(delta.magnitude()) / dt
    return angular, linear


def project_points(points: np.ndarray, pose: np.ndarray, camera_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    depth = camera[:, 2]
    safe = np.where(np.abs(depth) < 1e-8, 1e-8, depth)
    pixels_u = camera_matrix[0, 0] * camera[:, 0] / safe + camera_matrix[0, 2]
    pixels_v = camera_matrix[1, 1] * camera[:, 1] / safe + camera_matrix[1, 2]
    return pixels_u, pixels_v, depth


def reconstruct_cloud(
    directory: Path,
    poses: np.ndarray,
    time_s: np.ndarray,
    keyframes: np.ndarray,
    progress,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    calibration = SequenceData.load(directory).calibration
    matrix = calibration.camera_matrix
    fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
    width, height = calibration.width, calibration.height
    baseline = calibration.baseline_m
    step = 2
    ys = np.arange(0, height, step)
    xs = np.arange(0, width, step)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    matcher_l, matcher_r = make_matchers()
    left_cap = cv2.VideoCapture(str(directory / "left.mp4"))
    right_cap = cv2.VideoCapture(str(directory / "right.mp4"))
    wanted = set(int(index) for index in keyframes)
    last = int(keyframes[-1])
    chunks_p, chunks_c, chunks_t = [], [], []
    sanity_raw = None
    try:
        for index in range(last + 1):
            left_ok, left = left_cap.read()
            right_ok, right = right_cap.read()
            if not left_ok or not right_ok:
                raise RuntimeError(f"Could not read stereo frame {index} from {directory.name}")
            if index not in wanted:
                continue
            progress("reconstruct", 70 + 18 * (len(chunks_p) / max(1, len(wanted))), f"stereo keyframe {index}")
            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            disp_l = matcher_l.compute(gray_l, gray_r).astype(np.float32) / 16.0
            disp_r = matcher_r.compute(gray_r, gray_l).astype(np.float32) / 16.0
            sampled = disp_l[grid_y, grid_x]
            right_x = np.rint(grid_x - sampled).astype(np.int32)
            valid = (sampled > 0.8) & (right_x >= 0) & (right_x < width)
            right_x = np.clip(right_x, 0, width - 1)
            valid &= np.abs(sampled + disp_r[grid_y, right_x]) < 1.5
            gradient = cv2.magnitude(
                cv2.Sobel(gray_l, cv2.CV_32F, 1, 0, ksize=3),
                cv2.Sobel(gray_l, cv2.CV_32F, 0, 1, ksize=3),
            )
            valid &= gradient[grid_y, grid_x] > 12.0
            depth = fx * baseline / np.where(sampled > 0.8, sampled, np.nan)
            valid &= np.isfinite(depth) & (depth >= MIN_DEPTH_M) & (depth <= MAX_DEPTH_M)
            if int(valid.sum()) < 400:
                continue
            pixels_u = grid_x[valid].astype(np.float64)
            pixels_v = grid_y[valid].astype(np.float64)
            depth = depth[valid]
            camera_points = np.column_stack(
                ((pixels_u - cx) * depth / fx, (pixels_v - cy) * depth / fy, depth)
            )
            world = camera_points @ poses[index, :3, :3].T + poses[index, :3, 3]
            color = left[pixels_v.astype(np.int32), pixels_u.astype(np.int32)][:, ::-1]
            chunks_p.append(world.astype(np.float32))
            chunks_c.append(color.astype(np.float32))
            chunks_t.append(np.full(len(world), time_s[index], dtype=np.float32))
            if sanity_raw is None or abs(index - len(poses) // 2) < abs(sanity_raw["frame"] - len(poses) // 2):
                sanity_raw = {
                    "frame": index,
                    "points": world.astype(np.float32),
                    "color": color.astype(np.uint8),
                    "u": pixels_u.astype(np.float32),
                    "v": pixels_v.astype(np.float32),
                    "image": left,
                }
    finally:
        left_cap.release()
        right_cap.release()
    if not chunks_p:
        raise RuntimeError("Stereo reconstruction produced no points. Check calibration and image contrast.")
    points = np.concatenate(chunks_p)
    colors = np.concatenate(chunks_c)
    times = np.concatenate(chunks_t)
    if len(points) > 2_500_000:
        choice = np.linspace(0, len(points) - 1, 2_500_000).astype(int)
        points, colors, times = points[choice], colors[choice], times[choice]
    return points, colors, times, {"calibration": calibration, "sanity_raw": sanity_raw, "matrix": matrix}


def save_sanity(
    directory: Path,
    points: np.ndarray,
    colors: np.ndarray,
    times: np.ndarray,
    poses: np.ndarray,
    time_s: np.ndarray,
    raw: dict,
    matrix: np.ndarray,
) -> dict:
    frame = int(raw["frame"])
    pose = poses[frame]
    pixels_u, pixels_v, depth = project_points(raw["points"], pose, matrix)
    roundtrip = np.hypot(pixels_u - raw["u"], pixels_v - raw["v"])
    centroid = points.mean(axis=0)
    forwards = poses[:, :3, 2]
    towards = centroid - poses[:, :3, 3]
    towards /= np.linalg.norm(towards, axis=1, keepdims=True)
    cosine = np.einsum("ij,ij->i", forwards, towards)
    fused_u, fused_v, fused_z = project_points(points, pose, matrix)
    height, width = raw["image"].shape[:2]
    inside = (fused_z > 0) & (fused_u >= 0) & (fused_v >= 0) & (fused_u < width - 1) & (fused_v < height - 1)
    near = np.linalg.norm(points - pose[:3, 3], axis=1) < 2.5
    in_front = float(np.mean(fused_z[near] > 0)) if np.any(near) else float(np.mean(fused_z > 0))
    canvas = raw["image"].copy()
    sample = np.flatnonzero(inside)
    if len(sample) > 8000:
        sample = sample[:: max(1, len(sample) // 8000)]
    for u, v, rgb in zip(
        fused_u[sample].astype(int), fused_v[sample].astype(int), colors[sample]
    ):
        cv2.circle(canvas, (int(u), int(v)), 1, (int(rgb[2]), int(rgb[1]), int(rgb[0])), -1, lineType=cv2.LINE_AA)
    image_path = directory / "sanity_view.png"
    if not cv2.imwrite(str(image_path), canvas):
        raise RuntimeError("Could not write sanity_view.png")
    report = {
        "frame": frame,
        "roundtrip_px": float(np.median(roundtrip)),
        "looks_at_cloud": float(np.median(cosine)),
        "in_front": in_front,
        "in_image": float(inside.mean()),
    }
    (directory / "sanity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["roundtrip_px"] > 1.5:
        raise RuntimeError(f"Pose reprojection roundtrip is {report['roundtrip_px']:.2f} px (expected < 1).")
    if report["looks_at_cloud"] < 0.05:
        raise RuntimeError(
            "The camera forward axis points away from the cloud. "
            f"Median cosine is {report['looks_at_cloud']:.3f}."
        )
    return report


def encode_video(source: Path, dest: Path, max_frames: int | None, progress) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    attempts = [
        (
            "libx264",
            ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"],
        ),
        (
            "h264_videotoolbox",
            ["-c:v", "h264_videotoolbox", "-b:v", "6M", "-pix_fmt", "yuv420p"],
        ),
    ]
    for name, encoder in attempts:
        progress("encode", 92, f"encoding H.264 with {name}")
        command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source)]
        if max_frames:
            command += ["-frames:v", str(max_frames)]
        command += [*encoder, "-an", "-movflags", "+faststart", str(dest)]
        if subprocess.run(command).returncode == 0 and probe_video(dest) == "h264,yuv420p":
            return name
    progress("encode", 96, "H.264 unavailable, falling back to MJPEG")
    fallback = dest.with_suffix(".avi")
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
        "-c:v", "mjpeg", "-q:v", "3", "-an", str(fallback),
    ]
    if max_frames:
        command[6:6] = ["-frames:v", str(max_frames)]
    if subprocess.run(command).returncode != 0:
        raise RuntimeError("ffmpeg could not encode the POV video.")
    return "mjpeg"


def probe_video(path: Path) -> str:
    output = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt",
            "-of", "csv=p=0", str(path),
        ],
        text=True,
    ).strip()
    return output


def run_logged(command: list[str], cwd: Path, env: dict, progress, phase: str, start: float, span: float, total_frames: int) -> None:
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    lines = []
    for line in process.stdout:
        text = line.rstrip()
        if not text:
            continue
        lines.append(text)
        percent = start
        head = text.split(" ", 1)[0]
        if head.isdigit() and total_frames:
            percent = start + span * min(1.0, int(head) / total_frames)
        progress(phase, percent, text)
    code = process.wait()
    if code != 0:
        tail = "\n".join(lines[-12:])
        raise RuntimeError(f"Command failed ({code}): {' '.join(command)}\n{tail}")


def run_frontend(sequence_dir: Path, work: Path, max_frames: int | None, progress, total_frames: int) -> Path:
    output = work / "vo"
    output.mkdir(parents=True, exist_ok=True)
    progress("vo", 6, "running stereo visual odometry")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    run_logged(
        [
            sys.executable, "-c", VO_DRIVER,
            sequence_dir.name,
            str(sequence_dir.parent),
            str(output),
            "-" if max_frames is None else str(max_frames),
        ],
        REPO / "vo_challenge",
        env,
        progress,
        "vo",
        6,
        38,
        total_frames,
    )
    produced = output / sequence_dir.name / "trajectory.txt"
    if not produced.is_file():
        raise RuntimeError(f"VO did not write {produced}")
    return produced


def run_bundle(sequence_dir: Path, tracks_root: Path, work: Path, progress) -> Path | None:
    progress("ba", 46, "running stereo-inertial bundle adjustment")
    out_root = work / "ba"
    out_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HACKATUM_DATA"] = str(sequence_dir.parent)
    env["HACKATUM_OUT"] = str(out_root)
    env["PYTHONUNBUFFERED"] = "1"
    base = [
        sys.executable, "run_ba_tracks.py", str(tracks_root), "viz_ba",
        "--seqs", sequence_dir.name,
        "--accel", "--keyframe-every", "2",
        "--sigma-gyro-deg", "0.01", "--sigma-a", "0.02",
        "--workers", "1",
    ]
    for extra in (["--use-bias"], []):
        try:
            run_logged(base + extra, REPO / "code", env, progress, "ba", 46, 22, 0)
            produced = out_root / "viz_ba" / f"{sequence_dir.name}.txt"
            if produced.is_file():
                return produced
        except RuntimeError as error:
            progress("ba", 60, f"BA attempt failed ({' '.join(extra) or 'no bias'}): {error}")
    return None


def cache_is_ready(sequence_id: str, method: str | None = None) -> bool:
    folder = cache_dir(sequence_id)
    scene_path = folder / "scene.json"
    if not (scene_path.is_file() and (folder / "cloud.bin").is_file() and (folder / "video.mp4").is_file()):
        return False
    if method and method != "auto":
        try:
            scene = json.loads(scene_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        return scene.get("method") == method
    return True


def build_scene_document(
    sequence_id: str,
    method: str,
    source: str,
    data: SequenceData,
    poses: np.ndarray,
    time_s: np.ndarray,
    angular: np.ndarray,
    linear: np.ndarray,
    gt_positions,
    gt_quaternions,
    pos_err,
    ori_err,
    mean_pos,
    mean_ori,
    cloud_points: np.ndarray,
    sanity: dict,
    encoder: str,
) -> dict:
    calibration = data.calibration
    matrix = calibration.camera_matrix
    quaternions = continuous_quaternions(Rotation.from_matrix(poses[:, :3, :3]).as_quat())
    bounds_min = cloud_points.min(axis=0)
    bounds_max = cloud_points.max(axis=0)
    document = {
        "sequence": sequence_id,
        "method": method,
        "source": source,
        "frames": int(len(poses)),
        "fps": float(calibration.fps),
        "width": int(calibration.width),
        "height": int(calibration.height),
        "fx": float(matrix[0, 0]),
        "fy": float(matrix[1, 1]),
        "cx": float(matrix[0, 2]),
        "cy": float(matrix[1, 2]),
        "baseline": float(calibration.baseline_m),
        "fov_x_deg": float(np.degrees(2 * np.arctan(calibration.width / (2 * matrix[0, 0])))),
        "fov_y_deg": float(np.degrees(2 * np.arctan(calibration.height / (2 * matrix[1, 1])))),
        "duration_s": float(time_s[-1] if len(time_s) else 0),
        "time_s": np.round(time_s, 6).tolist(),
        "position": np.round(poses[:, :3, 3], 6).tolist(),
        "quaternion": np.round(quaternions, 7).tolist(),
        "ang_deg_s": np.round(angular, 4).tolist(),
        "lin_m_s": np.round(linear, 5).tolist(),
        "has_gt": gt_positions is not None,
        "gt_position": None if gt_positions is None else np.round(gt_positions, 6).tolist(),
        "gt_quaternion": None if gt_quaternions is None else np.round(gt_quaternions, 7).tolist(),
        "pos_err_mm": None if pos_err is None else np.round(pos_err, 4).tolist(),
        "ori_err_deg": None if ori_err is None else np.round(ori_err, 5).tolist(),
        "mean_pos_mm": mean_pos,
        "mean_ori_deg": mean_ori,
        "points": int(len(cloud_points)),
        "bounds": {"min": bounds_min.tolist(), "max": bounds_max.tolist()},
        "centroid": cloud_points.mean(axis=0).tolist(),
        "sanity": sanity,
        "encoder": encoder,
        "frame": {
            "world": "Y up, gravity down, scan facing +Z, floor y=0",
            "camera_local": "OpenCV +X right, +Y down, +Z forward",
            "quaternion": "xyzw",
        },
    }
    return document


def process_sequence(
    sequence_dir: Path,
    sequence_id: str | None = None,
    mode: str = "cached",
    method: str = "auto",
    max_frames: int | None = None,
    force: bool = False,
    progress=None,
) -> dict:
    """Run VO+BA or load a cached trajectory, then write the viewer cache."""
    progress = progress or (lambda *_args: None)
    ensure_dirs()
    sequence_dir = sequence_dir.expanduser().resolve()
    sequence_id = sequence_id or sequence_dir.name
    if not force and mode == "cached" and cache_is_ready(sequence_id, None if method == "auto" else method):
        progress("done", 100, "cache hit")
        return json.loads((cache_dir(sequence_id) / "scene.json").read_text(encoding="utf-8"))

    progress("validate", 1, f"validating {sequence_dir}")
    data = SequenceData.load(sequence_dir)
    total = len(data.timestamps) if max_frames is None else min(len(data.timestamps), max_frames)
    if total < 4:
        raise ValueError("Need at least 4 frames.")
    work = CACHE / "_work" / sequence_id
    work.mkdir(parents=True, exist_ok=True)
    source = ""
    tracks_path = None

    if mode == "rerun":
        progress("vo", 5, "running Stereo VO frontend")
        vo_traj = run_frontend(sequence_dir, work, total if max_frames else None, progress, total)
        tracks_path = vo_traj.parent / "tracks.npz"
        if max_frames is not None:
            progress("ba", 60, "short clip skips bundle adjustment; using the visual-odometry trajectory")
            ba_traj = None
        else:
            progress("ba", 45, "running stereo-inertial bundle adjustment")
            ba_traj = run_bundle(sequence_dir, vo_traj.parent.parent, work, progress)
        chosen_name = "viz_ba" if ba_traj is not None else "viz_vo"
        chosen_path = ba_traj if ba_traj is not None else vo_traj
        if ba_traj is None:
            progress("ba", 68, "BA unavailable, continuing with the visual-odometry trajectory")
        source = str(chosen_path)
    else:
        gt_poses = None
        if data.ground_truth is not None:
            gt_full = np.column_stack([data.ground_truth[:total, :3], data.ground_truth[:total, 3:]])
            gt_poses = gt_full
        try:
            chosen_name, chosen_path = pick_trajectory(
                sequence_id,
                method,
                data.timestamps[:total] if gt_poses is not None else None,
                gt_poses,
            )
            source = str(chosen_path)
            progress("vo", 12, "using cached frontend tracks")
            progress("ba", 28, f"using cached trajectory {chosen_name}")
        except FileNotFoundError:
            progress("vo", 5, "no cached trajectory, running the full pipeline")
            return process_sequence(
                sequence_dir,
                sequence_id=sequence_id,
                mode="rerun",
                method=method,
                max_frames=max_frames,
                force=True,
                progress=progress,
            )

    timestamps, positions, quaternions, poses = load_trajectory(chosen_path)
    if len(poses) < total:
        total = len(poses)
    timestamps = timestamps[:total]
    positions = positions[:total]
    quaternions = quaternions[:total]
    poses = poses[:total]
    time_s = (timestamps - timestamps[0]) * 1e-3
    if tracks_path is None:
        tracks_path = find_tracks(sequence_id)
    progress("reconstruct", 70, f"reconstructing from {chosen_name}")
    angular, linear = velocities(poses, time_s)
    keyframes = select_keyframes(angular, TARGET_KEYFRAMES if total >= 80 else max(6, total // 6))
    raw_points, raw_colors, raw_times, pack = reconstruct_cloud(sequence_dir, poses, time_s, keyframes, progress)
    raw_points, raw_colors, raw_times = crop_near_rig(raw_points, raw_colors, raw_times, poses[:, :3, 3])
    progress("reconstruct", 88, f"voxel filter on {len(raw_points):,} points")
    cloud_points, cloud_colors, cloud_times, voxel = fit_cloud(raw_points, raw_colors, raw_times)
    align, translation = scene_alignment(poses, cloud_points, data)
    cloud_points = apply_alignment(cloud_points, align, translation)
    poses = align_poses(poses, align, translation)
    gt_positions = gt_quaternions = pos_err = ori_err = None
    mean_pos = mean_ori = None
    if data.ground_truth is not None and len(data.ground_truth) >= total:
        aligned = align_ground_truth(
            timestamps,
            positions,
            quaternions,
            data.timestamps[:total],
            data.ground_truth[:total, :3],
            data.ground_truth[:total, 3:],
        )
        gt_poses = align_poses(
            _poses_from_rt(aligned["gt_p"], aligned["gt_R"]),
            align,
            translation,
        )
        gt_positions = gt_poses[:, :3, 3]
        gt_quaternions = continuous_quaternions(Rotation.from_matrix(gt_poses[:, :3, :3]).as_quat())
        pos_err = aligned["pos_err_mm"]
        ori_err = aligned["ori_err_deg"]
        mean_pos = aligned["mean_pos_mm"]
        mean_ori = aligned["mean_ori_deg"]
        progress("reconstruct", 90, f"ground truth {mean_pos:.2f} mm / {mean_ori:.3f} deg")

    folder = cache_dir(sequence_id)
    folder.mkdir(parents=True, exist_ok=True)
    raw_sanity = pack["sanity_raw"]
    raw_sanity["points"] = apply_alignment(np.asarray(raw_sanity["points"], dtype=np.float64), align, translation)
    sanity = save_sanity(
        folder, cloud_points, cloud_colors, cloud_times, poses, time_s, pack["sanity_raw"], pack["matrix"]
    )
    sanity["voxel_m"] = voxel
    write_cloud(folder / "cloud.bin", cloud_points, cloud_colors, cloud_times)
    track_blob = load_track_arrays(tracks_path) if tracks_path else None
    if track_blob is not None:
        observations, relaxed = track_blob
        keep = observations[:, 0] < total
        write_tracks(folder / "tracks.bin", observations[keep], relaxed[keep], total)
    else:
        write_tracks(folder / "tracks.bin", np.zeros((0, 5)), np.zeros(0, dtype=np.uint8), total)
    encoder = encode_video(sequence_dir / "left.mp4", folder / "video.mp4", total, progress)
    document = build_scene_document(
        sequence_id, chosen_name, source, data, poses, time_s, angular, linear,
        gt_positions, gt_quaternions, pos_err, ori_err, mean_pos, mean_ori,
        cloud_points, sanity, encoder,
    )
    document["built_at"] = int(time.time())
    (folder / "scene.json").write_text(json.dumps(document) + "\n", encoding="utf-8")
    (folder / "trajectory_used.txt").write_text(chosen_path.read_text(encoding="utf-8"), encoding="utf-8")
    progress("done", 100, f"{sequence_id}: {len(cloud_points):,} points, video {encoder}")
    return document


def _poses_from_rt(positions: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    poses = np.tile(np.eye(4), (len(positions), 1, 1))
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = positions
    return poses


def list_sequences() -> list[dict]:
    ensure_dirs()
    discovered: dict[str, dict] = {}
    for root, kind in ((data_root(), "dataset"), (UPLOADS, "upload")):
        if not root.is_dir():
            continue
        for path in sorted(root.iterdir()):
            if path.is_dir() and (path / "calibration.json").is_file():
                discovered[path.name] = {"id": path.name, "kind": kind, "path": str(path)}
    if CACHE.is_dir():
        for path in sorted(CACHE.iterdir()):
            if (path / "scene.json").is_file() and path.name not in discovered:
                discovered[path.name] = {"id": path.name, "kind": "cache", "path": ""}
    archive_names: set[str] = set()
    archive = submission_zip()
    if archive is not None:
        with zipfile.ZipFile(archive) as handle:
            archive_names = {Path(name).name.removesuffix(".txt") for name in handle.namelist() if name.endswith(".txt")}
    items = []
    for sequence_id, info in discovered.items():
        directory = Path(info["path"]) if info["path"] else None
        has_gt = bool(directory and (directory / "trajectory.txt").is_file())
        methods = available_methods(sequence_id)
        if sequence_id in archive_names and "submission_task1" not in methods:
            methods.append("submission_task1")
        ready = cache_is_ready(sequence_id)
        scene = {}
        if ready:
            try:
                scene = json.loads((cache_dir(sequence_id) / "scene.json").read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                ready = False
        frames = scene.get("frames")
        if frames is None and directory and (directory / "timestamps.csv").is_file():
            with (directory / "timestamps.csv").open(encoding="utf-8") as handle:
                frames = max(0, sum(1 for _ in handle) - 1)
        items.append(
            {
                "id": sequence_id,
                "kind": info["kind"],
                "has_gt": has_gt or bool(scene.get("has_gt")),
                "cached": ready,
                "cached_method": scene.get("method"),
                "mean_pos_mm": scene.get("mean_pos_mm"),
                "mean_ori_deg": scene.get("mean_ori_deg"),
                "points": scene.get("points"),
                "frames": frames,
                "methods": methods,
                "default_method": methods[0] if methods else None,
            }
        )
    items.sort(key=lambda item: item["id"])
    return items


def safe_extract_zip(archive: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    total = 0
    limit = 2_000_000_000
    with zipfile.ZipFile(archive) as handle:
        for info in handle.infolist():
            if info.is_dir():
                continue
            relative = Path(info.filename)
            if relative.is_absolute() or ".." in relative.parts:
                continue
            total += info.file_size
            if total > limit:
                raise ValueError("Zip is larger than 2 GB.")
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with handle.open(info) as source, target.open("wb") as output:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
    return find_sequence_root(dest)


def self_test() -> None:
    rng = np.random.default_rng(0)
    source = rng.normal(size=(30, 3))
    rotation = Rotation.from_euler("xyz", [10, -20, 35], degrees=True).as_matrix()
    translation = np.array([0.2, -0.4, 0.1])
    target = source @ rotation.T + translation
    fitted_R, fitted_t = kabsch(source, target)
    residual = np.linalg.norm(source @ fitted_R.T + fitted_t - target, axis=1).max()
    if residual > 1e-8:
        raise AssertionError(f"Kabsch residual {residual}")
    down = rotation_aligning(np.array([0.2, 0.3, 0.9]), np.array([0.0, -1.0, 0.0]))
    mapped = down @ np.array([0.2, 0.3, 0.9])
    mapped /= np.linalg.norm(mapped)
    if abs(mapped[1] + 1) > 1e-8:
        raise AssertionError(f"gravity alignment failed: {mapped}")
    points = np.array([[0.0, 0.0, 1.0], [0.01, -0.02, 1.2]], dtype=np.float32)
    colors = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    times = np.array([0.1, 0.2], dtype=np.float32)
    path = CACHE / "_selftest_cloud.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_cloud(path, points, colors, times)
    got_p, got_c, got_t = read_cloud(path)
    if not (np.allclose(got_p, points) and np.array_equal(got_c, colors) and np.allclose(got_t, times)):
        raise AssertionError("cloud binary roundtrip failed")
    path.unlink()
    identity = Rotation.from_matrix(np.eye(3)).as_quat()
    if not np.allclose(identity, [0, 0, 0, 1]):
        raise AssertionError("quaternion order is not xyzw")
    print("self-test ok")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct a sequence into viz_3d/cache.")
    parser.add_argument("--sequence", help="Sequence folder name, e.g. seq10")
    parser.add_argument("--path", type=Path, help="Explicit sequence directory")
    parser.add_argument("--method", default="auto")
    parser.add_argument("--mode", choices=("cached", "rerun"), default="cached")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.path is not None:
        directory = find_sequence_root(args.path)
        sequence_id = args.sequence or directory.name
    elif args.sequence:
        directory = sequence_directory(args.sequence)
        if directory is None:
            raise SystemExit(f"Could not find {args.sequence}. Set HACKATUM_DATA.")
        sequence_id = args.sequence
    else:
        raise SystemExit("Pass --sequence or --path.")

    def report(phase: str, percent: float, message: str) -> None:
        print(f"[{percent:5.1f}%] {phase}: {message}", flush=True)

    document = process_sequence(
        directory,
        sequence_id=sequence_id,
        mode=args.mode,
        method=args.method,
        max_frames=args.max_frames,
        force=args.force,
        progress=report,
    )
    print(
        f"cached {document['sequence']} method={document['method']} "
        f"points={document['points']} video={document['encoder']}"
    )


if __name__ == "__main__":
    main()
