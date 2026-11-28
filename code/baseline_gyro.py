"""Safety-net baseline: orientation from integrated gyro, position fixed at zero.

Not a real solution - it only guarantees a valid submission and sanity-checks
the IMU -> camera transform and units. Writes OUT_DIR/gyro/seqXX.txt for all 20 seqs.
"""
import os

import numpy as np
from scipy.spatial.transform import Rotation as R

from common import OUT_DIR, TEST_SEQS, TRAIN_SEQS, load_calib, load_imu, load_timestamps, write_trajectory


def gyro_orientations(seq):
    t_img = load_timestamps(seq)
    t, acc, gyr = load_imu(seq)
    R_ci = load_calib(seq)["T_cam_imu"][:3, :3]     # IMU frame -> left camera frame
    w_cam = gyr @ R_ci.T                             # angular velocity in camera frame

    # initial attitude from gravity (world y = down, like the reference)
    a0 = R_ci @ acc[np.abs(t - t_img[0]) < 50].mean(0)   # specific force, points "up" = -y_world
    q0, _ = R.align_vectors([[0, -1, 0]], [a0 / np.linalg.norm(a0)])

    # integrate R_wc on the IMU time grid (midpoint rule), then interpolate at image times
    Rs = [q0]
    for k in range(1, len(t)):
        dt = (t[k] - t[k - 1]) * 1e-3
        w = 0.5 * (w_cam[k] + w_cam[k - 1])
        Rs.append(Rs[-1] * R.from_rotvec(w * dt))
    from scipy.spatial.transform import Slerp
    Rall = R.concatenate(Rs)
    q_img = Slerp(t, Rall)(np.clip(t_img, t[0], t[-1])).as_quat()
    return t_img, q_img


def main():
    out = os.path.join(OUT_DIR, "gyro")
    for s in TRAIN_SEQS + TEST_SEQS:
        t, q = gyro_orientations(s)
        write_trajectory(os.path.join(out, f"{s}.txt"), t, np.zeros((len(t), 3)), q)
    print("wrote", out)


if __name__ == "__main__":
    main()
