"""Anisotropic pixel covariance along optical-flow blur.

During a fast frame the corner is smeared along its image motion, so the along-track
pixel is a weak measurement while the perpendicular edge and the stereo disparity stay
sharp. Disparity is the common mode of u_left and u_right: horizontal smear is correlated
across the two cameras and is given that correlation, which leaves the disparity tight.

`blur_frac` is the fraction of the per-frame flow (pixels) taken as the 1-sigma
uncertainty. Flow below `gate` pixels/frame is treated as sharp (isotropic sigma_px).
Nothing here is chosen per sequence.
"""
import numpy as np


def measurement_white(obs, K, sigma, blur_frac, gate, gyro_dR=None, mode="track"):
    """Return (M,3,3) whitening matrices for residuals (u_l, v_l, u_r)."""
    obs = np.asarray(obs)
    M = len(obs)
    if M == 0:
        return np.zeros((0, 3, 3))
    if mode == "track":
        du, dv = _track_flow(obs)
    elif mode == "gyro":
        if gyro_dR is None:
            raise ValueError("gyro mode needs gyro_dR")
        du, dv = _gyro_flow(obs, gyro_dR, K)
    else:
        raise ValueError(f"unknown aniso mode {mode}")
    speed = np.hypot(du, dv)
    scale = np.maximum(speed - gate, 0.0) / np.maximum(speed, 1e-12)
    du = du * scale
    dv = dv * scale
    su2 = (blur_frac * du) ** 2
    sv2 = (blur_frac * dv) ** 2
    s2 = float(sigma) ** 2
    has_r = np.isfinite(obs[:, 4])
    Sigma = np.zeros((M, 3, 3))
    Sigma[:, 0, 0] = s2 + su2
    Sigma[:, 1, 1] = s2 + sv2
    Sigma[:, 2, 2] = np.where(has_r, s2 + su2, s2)
    corr = np.where(has_r, su2, 0.0)
    Sigma[:, 0, 2] = corr
    Sigma[:, 2, 0] = corr
    chol = np.linalg.cholesky(Sigma)
    white = np.linalg.inv(chol)
    return white


def _track_flow(obs):
    """Per-observation image velocity (px/frame) from the track itself."""
    fr = obs[:, 0].astype(np.int32)
    pid = obs[:, 1].astype(np.int64)
    u, v = obs[:, 2], obs[:, 3]
    M = len(obs)
    order = np.lexsort((fr, pid))
    if M < 2:
        return np.zeros(M), np.zeros(M)
    same = pid[order][1:] == pid[order][:-1]
    gap = fr[order][1:] - fr[order][:-1]
    ok = same & (gap > 0) & (gap <= 4)
    if not np.any(ok):
        return np.zeros(M), np.zeros(M)
    ia = order[:-1][ok]
    ib = order[1:][ok]
    g = gap[ok].astype(np.float64)
    iu = (u[ib] - u[ia]) / g
    iv = (v[ib] - v[ia]) / g
    sp = iu * iu + iv * iv
    best = np.zeros(M)
    np.maximum.at(best, ia, sp)
    np.maximum.at(best, ib, sp)
    du = np.zeros(M)
    dv = np.zeros(M)
    take_b = sp >= best[ib] - 1e-12
    du[ib[take_b]] = iu[take_b]
    dv[ib[take_b]] = iv[take_b]
    take_a = sp >= best[ia] - 1e-12
    du[ia[take_a]] = iu[take_a]
    dv[ia[take_a]] = iv[take_a]
    return du, dv


def _gyro_flow(obs, gyro_dR, K):
    """Rotational optical flow (px/frame) from the gyro increment at each frame."""
    fr = obs[:, 0].astype(np.int32)
    M = len(obs)
    N = len(gyro_dR) + 1
    fu, fv = K[0, 0], K[1, 1]
    x = (obs[:, 2] - K[0, 2]) / fu
    y = (obs[:, 3] - K[1, 2]) / fv
    du = np.zeros(M)
    dv = np.zeros(M)

    def accumulate(valid, rv):
        if not np.any(valid):
            return
        finite = np.all(np.isfinite(rv), axis=1)
        valid = valid & finite
        if not np.any(valid):
            return
        wx, wy, wz = rv[valid, 0], rv[valid, 1], rv[valid, 2]
        xv, yv = x[valid], y[valid]
        du[valid] = fu * (-wy + wz * yv + wx * xv * yv - wy * xv * xv)
        dv[valid] = fv * (wx - wz * xv - wy * xv * yv + wx * yv * yv)

    # Incoming and outgoing frame increments; keep the larger one below.
    du1, dv1 = np.zeros(M), np.zeros(M)
    du2, dv2 = np.zeros(M), np.zeros(M)
    prev = (fr > 0) & (fr < N)
    nxt = (fr >= 0) & (fr < N - 1)
    # write into du/dv via a local then compare
    buf_u, buf_v = du, dv
    accumulate(prev, gyro_dR[np.clip(fr - 1, 0, N - 2)])
    du1, dv1 = buf_u.copy(), buf_v.copy()
    buf_u[:] = 0
    buf_v[:] = 0
    accumulate(nxt, gyro_dR[np.clip(fr, 0, N - 2)])
    du2, dv2 = buf_u.copy(), buf_v.copy()
    use2 = np.hypot(du2, dv2) > np.hypot(du1, dv1)
    return np.where(use2, du2, du1), np.where(use2, dv2, dv1)
