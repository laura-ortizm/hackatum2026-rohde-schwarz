"""Convert the output of an external tool (ORB-SLAM3, Basalt, DROID, ...) into our format.

Input: text file with lines `t tx ty tz qx qy qz qw` (TUM / ORB-SLAM3 EuRoC style).
Handles: timestamps in s / ms / ns (auto-detected), keyframe-only output
(interpolated onto every frame of timestamps.csv), and poses of the IMU instead of the camera.

Usage:
    python import_traj.py <tool_output.txt> <seq> <method_name> [--imu-frame]
Writes out/<method_name>/<seq>.txt

--imu-frame: use when the tool reports the IMU (body) pose, e.g. ORB-SLAM3 stereo-inertial.
"""
import argparse
import os

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from common import OUT_DIR, load_calib, load_timestamps, write_trajectory
from export_euroc import ms_to_ns


def load_tool_output(path):
    rows = []
    with open(path) as stream:
        for line in stream:
            s = line.strip().replace(",", " ")
            if not s or s.startswith("#"):
                continue
            rows.append([float(x) for x in s.split()[:8]])
    a = np.array(rows)
    if a.ndim != 2 or a.shape[1] != 8 or not np.isfinite(a).all():
        raise ValueError(f"{path}: expected finite rows with eight columns")
    if np.any(np.linalg.norm(a[:, 4:8], axis=1) == 0):
        raise ValueError(f"{path}: zero quaternion")
    a = a[np.argsort(a[:, 0])]
    return a


def to_ms(t, ref_ms):
    """Pick the unit (s, ms, ns) that best matches the reference timestamps."""
    best = min((1e3, 1.0, 1e-6), key=lambda f: abs(np.median(t * f) - np.median(ref_ms)))
    return t * best


def resample(t_src, p_src, q_src, t_dst):
    t_c = np.clip(t_dst, t_src[0], t_src[-1])  # frames outside the range take the end pose
    p = np.stack([np.interp(t_c, t_src, p_src[:, i]) for i in range(3)], 1)
    q = Slerp(t_src, R.from_quat(q_src))(t_c).as_quat()
    return p, q


def orb_frame_indices(raw_ns, camera_ms):
    """Match EuRoC frame timestamps in ns, allowing sub-ns floating-point error."""
    camera_ns = ms_to_ns(camera_ms)
    if np.any(np.diff(camera_ns) <= 0):
        raise ValueError("camera timestamps must increase strictly")
    indices = np.searchsorted(camera_ns, np.rint(raw_ns))
    if (np.any(indices == len(camera_ns))
            or np.any(np.abs(camera_ns[indices] - raw_ns) > 0.5)
            or np.any(np.diff(indices) <= 0)):
        raise ValueError("ORB timestamps must match distinct camera frames")
    return indices


def import_trajectory(path, seq, out, imu_frame=False, orb_frames=False):
    ts = load_timestamps(seq)
    a = load_tool_output(path)
    p, q = a[:, 1:4], a[:, 4:8]

    if imu_frame:  # T_w_cam = T_w_imu * T_imu_cam
        T_imu_cam = np.linalg.inv(load_calib(seq)["T_cam_imu"])
        Rw = R.from_quat(q)
        p = p + Rw.apply(T_imu_cam[:3, 3])
        q = (Rw * R.from_matrix(T_imu_cam[:3, :3])).as_quat()

    indices = None
    if orb_frames:
        indices = orb_frame_indices(a[:, 0], ts)
        # Leading frames take the first available pose. Interior and trailing
        # gaps hold the most recent pose, as in the challenge evaluator.
        take = np.maximum(0, np.searchsorted(indices, np.arange(len(ts)), side="right") - 1)
        pi, qi = p[take], q[take]
    else:
        pi, qi = resample(to_ms(a[:, 0], ts), p, q, ts)
    write_trajectory(out, ts, pi, qi)
    print(f"{seq}: {len(a)} input poses -> {len(ts)} frames -> {out}")
    return indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tool_output")
    ap.add_argument("seq")
    ap.add_argument("method")
    ap.add_argument("--imu-frame", action="store_true")
    ap.add_argument("--orb-frames", action="store_true", help="Match ORB frame times in ns and hold gaps")
    args = ap.parse_args()

    out = os.path.join(OUT_DIR, args.method, f"{args.seq}.txt")
    import_trajectory(args.tool_output, args.seq, out, args.imu_frame, args.orb_frames)


if __name__ == "__main__":
    main()
