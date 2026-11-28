"""Estimate gyro bias and camera-IMU time offset on seq01..seq10 (sequences with a reference).

Idea: between two consecutive frames k, k+1 the reference gives the relative rotation
    dR_ref = R_k^T R_{k+1}                       (camera frame, R = world-from-camera)
and the gyro gives, integrating (w - b) over [t_k + td, t_{k+1} + td],
    dR_gyro(b, td) ~= dR_gyro(0, td) * Exp(-b * dt)   (small bias)
For each candidate time offset td we solve the bias in closed form,
    b = -mean_k( Log(dR_gyro(0,td)^T dR_ref) / dt ),
and keep the td with the smallest residual.
td > 0 means: the IMU sample stamped t+td belongs to the image stamped t.

Usage:
    python imu_calib.py            # prints per-sequence td [ms], bias [deg/s], residual [deg/s]
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from common import TRAIN_SEQS, load_calib, load_imu, load_reference


def integrate_gyro(t_ms, w_cam, bias=np.zeros(3)):
    """Orientation (camera frame) on the IMU time grid, midpoint rule. Returns a Slerp in ms."""
    Rs = [R.identity()]
    for k in range(1, len(t_ms)):
        dt = (t_ms[k] - t_ms[k - 1]) * 1e-3
        w = 0.5 * (w_cam[k] + w_cam[k - 1]) - bias
        Rs.append(Rs[-1] * R.from_rotvec(w * dt))
    return Slerp(t_ms, R.concatenate(Rs))


def gyro_in_cam(seq):
    t, _, gyr = load_imu(seq)
    R_ci = load_calib(seq)["T_cam_imu"][:3, :3]
    return t, gyr @ R_ci.T


_cache = {}


def rotation_residuals(seq, td_ms, bias=np.zeros(3)):
    """Per-interval Log(dR_gyro^T dR_ref)/dt [rad/s] for frames fully covered by IMU."""
    key = (seq, tuple(bias))
    if key not in _cache:
        ref = load_reference(seq)
        t, w = gyro_in_cam(seq)
        _cache[key] = (ref[:, 0], R.from_quat(ref[:, 4:8]), t, integrate_gyro(t, w, bias))
    t_img, Rref, t, interp = _cache[key]
    ts = t_img + td_ms
    ok = (ts[:-1] >= t[0]) & (ts[1:] <= t[-1])
    idx = np.where(ok)[0]
    Rg = interp(np.clip(ts, t[0], t[-1]))
    dR_ref = Rref[idx].inv() * Rref[idx + 1]
    dR_gyr = Rg[idx].inv() * Rg[idx + 1]
    dt = np.diff(t_img)[idx][:, None] * 1e-3
    return (dR_gyr.inv() * dR_ref).as_rotvec() / dt


def calibrate(seq, td_grid=np.arange(-40, 40.01, 0.5)):
    costs, biases = [], []
    for td in td_grid:
        r = rotation_residuals(seq, td)
        b = -r.mean(0)
        costs.append(np.sqrt(np.mean(np.sum((r + b) ** 2, 1))))
        biases.append(b)
    i = int(np.argmin(costs))
    # refine td on a fine grid around the coarse optimum
    fine = np.arange(td_grid[i] - 0.5, td_grid[i] + 0.501, 0.05)
    best = None
    for td in fine:
        r = rotation_residuals(seq, td)
        b = -r.mean(0)
        c = np.sqrt(np.mean(np.sum((r + b) ** 2, 1)))
        if best is None or c < best[0]:
            best = (c, td, b)
    c0 = np.sqrt(np.mean(np.sum(rotation_residuals(seq, 0.0) ** 2, 1)))
    return {"td_ms": best[1], "bias_rad_s": best[2], "resid_rad_s": best[0], "resid_raw_rad_s": c0}


def main():
    print(f"{'seq':6s} {'td_ms':>7s} {'bias_x':>8s} {'bias_y':>8s} {'bias_z':>8s}  (deg/s)  "
          f"{'resid':>7s} {'raw':>7s} (deg/s)")
    tds, bs = [], []
    for s in TRAIN_SEQS:
        c = calibrate(s)
        b = np.rad2deg(c["bias_rad_s"])
        tds.append(c["td_ms"]); bs.append(b)
        print(f"{s:6s} {c['td_ms']:7.2f} {b[0]:8.4f} {b[1]:8.4f} {b[2]:8.4f}           "
              f"{np.rad2deg(c['resid_rad_s']):7.3f} {np.rad2deg(c['resid_raw_rad_s']):7.3f}")
    tds, bs = np.array(tds), np.array(bs)
    print(f"{'mean':6s} {tds.mean():7.2f} {bs[:, 0].mean():8.4f} {bs[:, 1].mean():8.4f} {bs[:, 2].mean():8.4f}")
    print(f"{'std':6s} {tds.std():7.2f} {bs[:, 0].std():8.4f} {bs[:, 1].std():8.4f} {bs[:, 2].std():8.4f}")


if __name__ == "__main__":
    main()
