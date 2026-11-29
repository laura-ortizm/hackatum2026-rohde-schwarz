"""Finite-difference check of the preintegration gyro-bias Jacobians.

The analytic J_bg from imu_preint.preintegrate_interval must match a central
difference to better than 1e-6 (rad, m/s, m per rad/s).
"""
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from imu_preint import preintegrate_interval


def _fd_bias(t, w, f, bg, eps=1e-6):
    base = preintegrate_interval(t, w, f, t[0], t[-1], b_g=bg)
    num_R = np.zeros((3, 3))
    num_v = np.zeros((3, 3))
    num_p = np.zeros((3, 3))
    for i in range(3):
        step = np.zeros(3)
        step[i] = eps
        plus = preintegrate_interval(t, w, f, t[0], t[-1], b_g=bg + step)
        minus = preintegrate_interval(t, w, f, t[0], t[-1], b_g=bg - step)
        num_R[:, i] = R.from_matrix(base["dR"].T @ plus["dR"]).as_rotvec() - R.from_matrix(
            base["dR"].T @ minus["dR"]
        ).as_rotvec()
        num_R[:, i] /= 2 * eps
        num_v[:, i] = (plus["dv"] - minus["dv"]) / (2 * eps)
        num_p[:, i] = (plus["dp"] - minus["dp"]) / (2 * eps)
    return base, num_R, num_v, num_p


def max_error(t, w, f, bg):
    base, num_R, num_v, num_p = _fd_bias(t, w, f, bg)
    J = base["J_bg"]
    return {
        "dR": float(np.max(np.abs(J["dR"] - num_R))),
        "dv": float(np.max(np.abs(J["dv"] - num_v))),
        "dp": float(np.max(np.abs(J["dp"] - num_p))),
    }


def ba_residual_error():
    """The BA residual's derivative w.r.t. the bias correction must match J_bg, whitened."""
    from bundle_adjust import StereoBA

    t = np.linspace(0.0, 40.0, 12)
    w = np.tile([0.25, -0.15, 0.05], (len(t), 1))
    f = np.tile([0.2, 9.7, -0.3], (len(t), 1))
    pre = preintegrate_interval(t, w, f, t[0], t[-1], b_g=np.array([0.01, -0.02, 0.0]))
    pre.update(ok=True)
    obs = []
    for frame in (0, 1):
        for pid, (u, v) in enumerate(((120.0, 80.0), (200.0, 160.0), (340.0, 220.0), (420.0, 300.0))):
            obs.append((frame, pid, u, v + frame, u - 18.0))
    obs = np.asarray(obs, float)
    K = np.array([[370.0, 0.0, 320.0], [0.0, 370.0, 240.0], [0.0, 0.0, 1.0]])
    gyro = R.from_matrix(pre["dR"]).as_rotvec()[None, :]
    ba = StereoBA(
        K, 0.05, [0.0, 40.0], obs, sigma_px=0.5, gyro_dR=gyro, sigma_gyro_deg=np.array([0.01]),
        imu_pre=[pre], opt_gyro_bias=True, sigma_bg_deg_s=0.1, fixed=(0,),
    )
    pose_R = np.stack((np.eye(3), pre["dR"]))
    pose_t = np.array([[0.0, 0.0, 0.0], [0.01, -0.002, 0.02]])
    ext = np.zeros(3 * 2 + 6 + 3)
    ext[6:9] = [0.0, 9.81, 0.0]
    eps = 1e-6
    _, _, blocks = ba._imu_res(pose_R, pose_t, ext, jac=True)
    numeric = np.zeros((6, 3))
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = eps
        plus = ext.copy()
        minus = ext.copy()
        plus[-3:] += step
        minus[-3:] += -step
        ep, _ = ba._imu_res(pose_R, pose_t, plus)
        em, _ = ba._imu_res(pose_R, pose_t, minus)
        numeric[:, axis] = (ep[0] - em[0]) / (2 * eps)
    imu_err = float(np.max(np.abs(blocks["b_g"][0] - numeric)))
    # The gyro correction is exactly linear in db: dr = -J_bg db / sigma.
    _, Jg = ba._gyro_biased(pose_R, ext)
    gyro_err = float(np.max(np.abs(Jg[0] - (-pre["J_bg"]["dR"] / ba.sigma_gyro[0]))))
    return imu_err, gyro_err


def main():
    rng = np.random.default_rng(0)
    cases = []
    t = np.linspace(0.0, 66.0, 15)
    w = np.tile([0.4, -0.2, 0.15], (len(t), 1))
    f = np.tile([0.3, 9.7, -0.4], (len(t), 1))
    cases.append(("constant", t, w, f, np.array([0.01, -0.02, 0.004])))
    t = np.linspace(0.0, 100.0, 40)
    w = rng.normal(scale=0.3, size=(len(t), 3))
    f = np.tile([0.0, 9.81, 0.0], (len(t), 1)) + rng.normal(scale=0.2, size=(len(t), 3))
    cases.append(("random", t, w, f, np.zeros(3)))
    worst = 0.0
    for name, t, w, f, bg in cases:
        err = max_error(t, w, f, bg)
        worst = max(worst, max(err.values()))
        print(f"{name}: max |analytic-fd| dR={err['dR']:.3e} dv={err['dv']:.3e} dp={err['dp']:.3e}")
    imu_err, gyro_err = ba_residual_error()
    print(f"ba residual: imu {imu_err:.3e} gyro {gyro_err:.3e}")
    worst = max(worst, imu_err, gyro_err)
    if worst >= 1e-6:
        raise SystemExit(f"bias Jacobian finite-difference error {worst:.3e} >= 1e-6")
    print(f"ok, worst {worst:.3e}")


if __name__ == "__main__":
    main()
