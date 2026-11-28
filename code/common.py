"""Shared helpers: paths, loading of dataset files and trajectory files."""
import json
import os

import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../HACKATUM
_DATA_CANDIDATES = [os.path.join(PROJECT_DIR, "data"),
                    os.path.join(PROJECT_DIR, "vo_challenge", "data", "dataset_extracted")]  # Laura's layout
DATA_DIR = os.environ.get("HACKATUM_DATA") or next(
    (d for d in _DATA_CANDIDATES if os.path.isdir(d)), _DATA_CANDIDATES[0])
OUT_DIR = os.environ.get("HACKATUM_OUT", os.path.join(PROJECT_DIR, "out"))
SUBMISSION_DIR = os.path.join(PROJECT_DIR, "submissions")

TRAIN_SEQS = [f"seq{i:02d}" for i in range(1, 11)]   # have trajectory.txt
TEST_SEQS = [f"seq{i:02d}" for i in range(11, 21)]   # scored


def seq_dir(seq):
    return os.path.join(DATA_DIR, seq)


def load_timestamps(seq):
    return np.loadtxt(os.path.join(seq_dir(seq), "timestamps.csv"), skiprows=1)


def load_imu(seq):
    """Returns (t_ms, acc [m/s^2], gyro [rad/s]) in the IMU frame."""
    a = np.loadtxt(os.path.join(seq_dir(seq), "imu.csv"), skiprows=1, delimiter=",")
    return a[:, 0], a[:, 1:4], np.deg2rad(a[:, 4:7])


def load_calib(seq):
    with open(os.path.join(seq_dir(seq), "calibration.json")) as f:
        c = json.load(f)
    L = c["left"]
    K = np.array([[L["fx"], 0, L["cx"]], [0, L["fy"], L["cy"]], [0, 0, 1.0]])
    T_cam_imu = np.array(c["imu_to_left_camera"]["matrix_4x4_rowmajor"]).reshape(4, 4)
    return {"K": K, "baseline": c["baseline_m"], "T_cam_imu": T_cam_imu,
            "width": L["width"], "height": L["height"], "raw": c}


def load_reference(seq):
    p = os.path.join(seq_dir(seq), "trajectory.txt")
    return np.loadtxt(p, ndmin=2) if os.path.exists(p) else None


def write_trajectory(path, t, pos, quat_xyzw):
    """One line per pose: timestamp_ms tx ty tz qx qy qz qw."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    q = np.asarray(quat_xyzw, float)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    with open(path, "w", newline="\n") as f:
        for ti, p, qi in zip(t, pos, q):
            f.write(f"{ti:.3f} {p[0]:.7f} {p[1]:.7f} {p[2]:.7f} "
                    f"{qi[0]:.7f} {qi[1]:.7f} {qi[2]:.7f} {qi[3]:.7f}\n")


def gyro_correction():
    """Optional 3x3 correction applied to the gyro in the camera frame (experiments only).
    Set HACKATUM_GYRO_CORR to a .npy file; identity otherwise."""
    path = os.environ.get("HACKATUM_GYRO_CORR")
    return np.load(path) if path else np.eye(3)
