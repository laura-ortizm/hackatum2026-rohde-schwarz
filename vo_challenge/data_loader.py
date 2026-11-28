import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Generator

import cv2
import numpy as np


@dataclass(frozen=True)
class Calibration:
    camera_matrix: np.ndarray
    width: int
    height: int
    fps: float
    baseline_m: float
    imu_to_left_camera: np.ndarray

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        data = json.loads(path.read_text(encoding="utf-8"))
        left, right = data["left"], data["right"]
        stereo = data["stereo_transform"]
        baseline = float(data["baseline_m"])
        width, height, fps = int(left["width"]), int(left["height"]), float(data["fps"])
        intrinsics = [left[key] for key in ("fx", "fy", "cx", "cy")]
        extrinsic = np.array(data["imu_to_left_camera"]["matrix_4x4_rowmajor"]).reshape(4, 4)
        fx, fy, cx, cy = intrinsics

        # This dataset provides row-aligned images with identical left/right intrinsics.
        if (
            not data["images"].lower().startswith("rectified")
            or not np.allclose(right["distortion"], 0)
            or not np.allclose(left["distortion"], 0)
            or not np.allclose(intrinsics, [right[key] for key in ("fx", "fy", "cx", "cy")])
            or (width, height) != (right["width"], right["height"])
            or not np.allclose(stereo["rotation_matrix_3x3_rowmajor"], np.eye(3).ravel())
            or not np.allclose(stereo["translation_m"], [baseline, 0, 0])
        ):
            raise ValueError(f"{path}: expected rectified stereo with equal intrinsics and a +X baseline.")
        if not np.isfinite([fx, fy, cx, cy, baseline, fps]).all() or min(fx, fy, width, height, baseline, fps) <= 0:
            raise ValueError(f"{path}: invalid intrinsics, dimensions, frame rate, or baseline.")
        imu_rotation = extrinsic[:3, :3]
        if (
            not np.isfinite(extrinsic).all()
            or not np.allclose(extrinsic[3], [0, 0, 0, 1])
            or not np.allclose(imu_rotation.T @ imu_rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(imu_rotation), 1.0)
        ):
            raise ValueError(f"{path}: invalid IMU-to-left-camera rigid transform.")
        if data["imu_units"] != {"acceleration": "m/s^2", "angular_velocity": "deg/s"}:
            raise ValueError(f"{path}: unexpected IMU units.")

        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        return cls(matrix, width, height, fps, baseline, extrinsic)


@dataclass(frozen=True)
class SequenceData:
    directory: Path
    calibration: Calibration
    timestamp_tokens: tuple[str, ...]
    timestamps: np.ndarray
    imu: np.ndarray
    ground_truth: np.ndarray | None

    @classmethod
    def load(cls, directory: Path) -> "SequenceData":
        calibration = Calibration.load(directory / "calibration.json")
        timestamp_path = directory / "timestamps.csv"
        with timestamp_path.open(newline="", encoding="utf-8") as file:
            reader = csv.reader(file)
            if next(reader, None) != ["timestamp_ms"]:
                raise ValueError(f"{timestamp_path}: expected a timestamp_ms column.")
            rows = list(reader)
        if not rows or any(len(row) != 1 for row in rows):
            raise ValueError(f"{timestamp_path}: expected exactly one timestamp per frame.")
        timestamp_tokens = tuple(row[0].strip() for row in rows)
        timestamps = np.array(timestamp_tokens, dtype=np.float64)
        if not np.isfinite(timestamps).all() or not (np.diff(timestamps) > 0).all():
            raise ValueError(f"{timestamp_path}: expected finite, strictly increasing timestamps.")

        imu_path = directory / "imu.csv"
        with imu_path.open(encoding="utf-8") as file:
            if file.readline().strip() != "timestamp_ms,ax,ay,az,gx,gy,gz":
                raise ValueError(f"{imu_path}: unexpected IMU columns.")
            imu = np.loadtxt(file, delimiter=",", ndmin=2)
        if (
            imu.shape[1] != 7
            or not np.isfinite(imu).all()
            or not (np.diff(imu[:, 0]) > 0).all()
        ):
            raise ValueError(f"{imu_path}: expected finite samples with strictly increasing timestamps.")

        truth_path = directory / "trajectory.txt"
        ground_truth = None
        if truth_path.is_file():
            rows = [line.split() for line in truth_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if any(len(row) != 8 for row in rows) or tuple(row[0] for row in rows) != timestamp_tokens:
                raise ValueError(f"{truth_path}: expected one 8-column pose per video timestamp.")
            ground_truth = np.array([row[1:] for row in rows], dtype=np.float64)
            if not np.isfinite(ground_truth).all() or not np.allclose(
                np.linalg.norm(ground_truth[:, 3:], axis=1), 1.0, atol=1e-5
            ):
                raise ValueError(f"{truth_path}: invalid positions or quaternions.")
        return cls(directory, calibration, timestamp_tokens, timestamps, imu, ground_truth)

    def stereo_frames(
        self, max_frames: int | None = None
    ) -> Generator[tuple[int, np.ndarray, np.ndarray], None, None]:
        total = len(self.timestamps)
        limit = total if max_frames is None else min(total, max_frames)
        left = cv2.VideoCapture(str(self.directory / "left.mp4"))
        right = cv2.VideoCapture(str(self.directory / "right.mp4"))
        try:
            for side, video in (("left", left), ("right", right)):
                if not video.isOpened():
                    raise RuntimeError(f"Could not open {self.directory / (side + '.mp4')}")
                count = video.get(cv2.CAP_PROP_FRAME_COUNT)
                fps = video.get(cv2.CAP_PROP_FPS)
                if count > 0 and round(count) != total:
                    raise ValueError(f"{side}.mp4 reports {count:g} frames for {total} timestamps.")
                if fps > 0 and not np.isclose(fps, self.calibration.fps, atol=0.01):
                    raise ValueError(f"{side}.mp4 reports {fps:g} FPS, calibration says {self.calibration.fps:g}.")

            expected_size = self.calibration.height, self.calibration.width
            for index in range(limit):
                left_ok, left_frame = left.read()
                right_ok, right_frame = right.read()
                if not left_ok or not right_ok:
                    raise RuntimeError(
                        f"Could not decode stereo pair {index} at {self.timestamp_tokens[index]} ms "
                        f"(left={left_ok}, right={right_ok})."
                    )
                if left_frame.shape[:2] != expected_size or right_frame.shape[:2] != expected_size:
                    raise ValueError(f"Stereo pair {index} does not match the calibration dimensions.")
                yield index, left_frame, right_frame
            if limit == total:
                left_extra, right_extra = left.grab(), right.grab()
                if left_extra or right_extra:
                    raise ValueError("Video contains more frames than timestamps.csv.")
        finally:
            left.release()
            right.release()
