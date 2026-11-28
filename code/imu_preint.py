"""A1 - IMU preintegration between keyframes, noise model and validation (owner: Carles).

Conventions
    Poses T_world_from_cam (R, p). Camera frame: x right, y down, z forward.
    IMU samples are rotated into the camera frame with R_ci (calibration "imu_to_left_camera").
    Gravity vector g in the world frame (in the reference world, y points down, so g = (0, +9.81, 0)).
    Accelerometer measures specific force f = R^T (a - g) (+ bias + noise).
    Time offset td [ms]: the IMU sample stamped t + td belongs to the image stamped t
    (same convention as imu_calib.py).

Lever arm
    The IMU sits at r = t_ci (camera frame, ~3.5 cm) from the left camera. The specific force at the
    camera origin is  f_cam = R_ci f_imu - (dw/dt x r + w x (w x r))   (rigid body, w in camera frame).

Preintegration (Forster et al. 2017; Sola 2017 sec. 5), between image times t_i and t_j:
    dR = prod Exp((w - b_g) dt)
    dv = sum dR_k (f_k - b_a) dt
    dp = sum [dv_k dt + 1/2 dR_k (f_k - b_a) dt^2]
    so that  R_j = R_i dR,  v_j = v_i + g dt_ij + R_i dv,  p_j = p_i + v_i dt_ij + 1/2 g dt_ij^2 + R_i dp
Residuals for the BA (A2):
    r_R = Log(dR^T R_i^T R_j)
    r_v = R_i^T (v_j - v_i - g dt_ij) - dv
    r_p = R_i^T (p_j - p_i - v_i dt_ij - 1/2 g dt_ij^2) - dp
Covariance of (dtheta, dv, dp) propagated with the continuous noise densities
    sigma_g [rad/s/sqrt(Hz)], sigma_a [m/s^2/sqrt(Hz)]  (discrete per-sample var = sigma^2 / dt).

Usage
    python imu_preint.py --validate            # seq01-10: how well the IMU explains the reference
"""
import argparse

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import lsqr
from scipy.spatial.transform import Rotation as R

from common import gyro_correction, TRAIN_SEQS, load_calib, load_imu, load_reference

G_NORM = 9.81

# default noise densities (continuous); A1 estimates sigma_a from the data, see validate()
SIGMA_G = np.deg2rad(0.01) * np.sqrt(30.0)   # = 0.01 deg per 1/30 s frame, as tuned in the BA
SIGMA_A = 0.038                               # m/s^2/sqrt(Hz), estimated on seq01-10 (chi2/dof = 1)


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def right_jacobian(phi):
    th = np.linalg.norm(phi)
    if th < 1e-8:
        return np.eye(3) - 0.5 * skew(phi)
    K = skew(phi / th)
    return np.eye(3) - (1 - np.cos(th)) / th * K + (th - np.sin(th)) / th * K @ K


def imu_in_camera(seq, lever_arm=True):
    """IMU time [ms], angular velocity w_c [rad/s] and specific force at the camera f_c [m/s^2],
    both in the camera frame. The lever-arm term uses the raw gyro: the gyro bias is < 0.1 deg/s on this
    device (imu_calib.py), so its effect on w x (w x r) is ~1e-5 m/s^2 and is neglected, as is the
    small noise that differentiating w adds to f (not modelled in the covariance)."""
    t, acc, gyr = load_imu(seq)
    T_ci = load_calib(seq)["T_cam_imu"]
    R_ci, r = T_ci[:3, :3], T_ci[:3, 3]
    w = gyr @ R_ci.T @ gyro_correction().T
    f = acc @ R_ci.T
    if lever_arm:
        wdot = np.gradient(w, t * 1e-3, axis=0)
        f = f - (np.cross(wdot, r) + np.cross(w, np.cross(w, r)))
    return t, w, f


def _resample(t, x, t_a, t_b):
    """IMU samples strictly inside (t_a, t_b) plus linearly interpolated values at both ends."""
    inside = (t > t_a) & (t < t_b)
    ts = np.r_[t_a, t[inside], t_b]
    xs = np.column_stack([np.interp(ts, t, x[:, i]) for i in range(x.shape[1])])
    return ts, xs


def preintegrate_interval(t, w, f, t_a, t_b, b_g=np.zeros(3), b_a=np.zeros(3),
                          sigma_g=SIGMA_G, sigma_a=SIGMA_A):
    """Preintegrate IMU data between IMU times t_a and t_b [ms] (midpoint rule)."""
    ts, W = _resample(t, w, t_a, t_b)
    _, F = _resample(t, f, t_a, t_b)
    dR = np.eye(3); dv = np.zeros(3); dp = np.zeros(3)
    cov = np.zeros((9, 9))
    JR_bg = np.zeros((3, 3)); Jv_bg = np.zeros((3, 3)); Jp_bg = np.zeros((3, 3))
    Jv_ba = np.zeros((3, 3)); Jp_ba = np.zeros((3, 3))
    for k in range(len(ts) - 1):
        dt = (ts[k + 1] - ts[k]) * 1e-3
        if dt <= 0:
            continue
        wm = 0.5 * (W[k] + W[k + 1]) - b_g
        fm = 0.5 * (F[k] + F[k + 1]) - b_a
        phi = wm * dt
        dRk = R.from_rotvec(phi).as_matrix()
        Jr = right_jacobian(phi)
        H = R.from_rotvec(0.5 * phi).as_matrix()
        Jr_h = right_jacobian(0.5 * phi)
        dR_mid = dR @ H                                          # midpoint attitude (used by the state)
        a = dR_mid @ fm
        fx = skew(fm)
        # covariance propagation (error state dtheta, dv, dp), linearised at the midpoint attitude:
        # d(a)/d(dtheta_k) = -dR_mid [f]x H^T ; d(a)/d(gyro noise) = -dR_mid [f]x Jr(phi/2) dt/2
        Aa = -dR_mid @ fx @ H.T
        Ga = -dR_mid @ fx @ Jr_h * (0.5 * dt)
        A = np.eye(9)
        A[0:3, 0:3] = dRk.T
        A[3:6, 0:3] = Aa * dt
        A[6:9, 0:3] = 0.5 * Aa * dt * dt
        A[6:9, 3:6] = np.eye(3) * dt
        Bg = np.zeros((9, 3)); Bg[0:3] = Jr * dt; Bg[3:6] = Ga * dt; Bg[6:9] = 0.5 * Ga * dt * dt
        Ba = np.zeros((9, 3)); Ba[3:6] = dR_mid * dt; Ba[6:9] = 0.5 * dR_mid * dt * dt
        # discrete per-step variance sigma^2/dt (continuous white noise; boundary sub-steps are short,
        # their contribution still scales with dt, so the total is consistent with the continuous model)
        cov = A @ cov @ A.T + Bg @ Bg.T * (sigma_g**2 / dt) + Ba @ Ba.T * (sigma_a**2 / dt)
        # bias Jacobians at the midpoint (p before v before R: each uses the previous values)
        J_mid = H.T @ JR_bg - Jr_h * (0.5 * dt)                 # d(midpoint attitude)/d b_g
        da_dbg = -dR_mid @ fx @ J_mid
        Jp_ba = Jp_ba + Jv_ba * dt - 0.5 * dR_mid * dt * dt
        Jp_bg = Jp_bg + Jv_bg * dt + 0.5 * da_dbg * dt * dt
        Jv_ba = Jv_ba - dR_mid * dt
        Jv_bg = Jv_bg + da_dbg * dt
        JR_bg = dRk.T @ JR_bg - Jr * dt
        # state
        dp = dp + dv * dt + 0.5 * a * dt * dt
        dv = dv + a * dt
        dR = dR @ dRk
    return {"dt": (t_b - t_a) * 1e-3, "dR": dR, "dv": dv, "dp": dp, "cov": cov,
            "J_bg": {"dR": JR_bg, "dv": Jv_bg, "dp": Jp_bg}, "J_ba": {"dv": Jv_ba, "dp": Jp_ba}}


def preintegrate(seq, t_img_ms, kf_idx, td_ms, b_g=np.zeros(3), b_a=np.zeros(3),
                 sigma_g=SIGMA_G, sigma_a=SIGMA_A, lever_arm=True):
    """One dict per consecutive keyframe pair (interface agreed with A2, see docs/NEXT_TASKS.md)."""
    t, w, f = imu_in_camera(seq, lever_arm)
    out = []
    for i, j in zip(kf_idx[:-1], kf_idx[1:]):
        ta, tb = t_img_ms[i] + td_ms, t_img_ms[j] + td_ms
        ok = bool(ta >= t[0] and tb <= t[-1])
        d = preintegrate_interval(t, w, f, max(ta, t[0]), min(tb, t[-1]), b_g, b_a, sigma_g, sigma_a)
        d["dt"] = (t_img_ms[j] - t_img_ms[i]) * 1e-3
        d.update(i=int(i), j=int(j), ok=ok, b_g_lin=np.asarray(b_g, float), b_a_lin=np.asarray(b_a, float))
        out.append(d)
    return out


def gravity_init(seq, t_img_ms, R_world_cam, td_ms=0.0):
    """Gravity vector in OUR world frame: g = -mean(R_k f_k) (hand accelerations average out), |g| = 9.81."""
    t, w, f = imu_in_camera(seq)
    fk = np.column_stack([np.interp(t_img_ms + td_ms, t, f[:, i]) for i in range(3)])
    m = -np.einsum("nij,nj->ni", R_world_cam, fk).mean(0)
    return G_NORM * m / np.linalg.norm(m)


# ----------------------------------------------------------------------------- validation (seq01-10)
def solve_velocities(pre, Rk, pk, g0, est_bias=True, est_g=True):
    """Given FIXED poses at the keyframes, find velocities v_k (+ accel bias, + gravity vector) that best
    explain the preintegrated IMU (linear least squares). Returns residuals r_v, r_p and the estimates."""
    K = len(Rk)
    nv = 3 * K
    ib = nv                       # 3 bias unknowns
    ig = nv + (3 if est_bias else 0)
    n = ig + (3 if est_g else 0)
    rows, cols, vals, rhs = [], [], [], []
    r0 = 0

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)

    for m, d in enumerate(pre):
        if not d["ok"]:
            continue
        i, j, dt = m, m + 1, d["dt"]
        RiT = Rk[i].T
        # r_v = RiT (v_j - v_i - g dt) - (dv + Jv_ba b_a)
        # r_p = RiT (p_j - p_i - v_i dt - 0.5 g dt^2) - (dp + Jp_ba b_a)
        for a in range(3):
            for c in range(3):
                add(r0 + a, 3 * j + c, RiT[a, c]); add(r0 + a, 3 * i + c, -RiT[a, c])
                add(r0 + 3 + a, 3 * i + c, -RiT[a, c] * dt)
                if est_bias:
                    add(r0 + a, ib + c, -d["J_ba"]["dv"][a, c]); add(r0 + 3 + a, ib + c, -d["J_ba"]["dp"][a, c])
                if est_g:
                    add(r0 + a, ig + c, -RiT[a, c] * dt); add(r0 + 3 + a, ig + c, -0.5 * RiT[a, c] * dt * dt)
        gv = np.zeros(3) if est_g else g0
        rhs += list(d["dv"] + RiT @ gv * dt)
        rhs += list(d["dp"] - RiT @ (pk[j] - pk[i]) + 0.5 * RiT @ gv * dt * dt)
        r0 += 6
    A = coo_matrix((vals, (rows, cols)), shape=(r0, n)).tocsr()
    b = np.array(rhs)
    # whiten each 6-row block with the (dv, dp) covariance from the preintegration (maximum likelihood)
    Wb = []
    for d in pre:
        if not d["ok"]:
            continue
        C = d["cov"][3:9, 3:9] + 1e-18 * np.eye(6)
        Wb.append(np.linalg.inv(np.linalg.cholesky(C)))
    from scipy.sparse import block_diag
    W = block_diag(Wb, format="csr")
    x = lsqr(W @ A, W @ b, atol=1e-14, btol=1e-14, iter_lim=50000)[0]
    res = (A @ x - b).reshape(-1, 6)
    # the system solves for a bias INCREMENT around the bias used in the preintegration (b_a_lin)
    b_lin = pre[0].get("b_a_lin", np.zeros(3)) if pre else np.zeros(3)
    return {"r_v": res[:, :3], "r_p": res[:, 3:], "v": x[:nv].reshape(-1, 3),
            "b_a": b_lin + (x[ib:ib + 3] if est_bias else np.zeros(3)), "g": x[ig:ig + 3] if est_g else g0}


def validate(kf_every=3, lever_arm=True):
    from imu_calib import calibrate
    print(f"keyframe span {kf_every} frames ({kf_every / 30 * 1000:.0f} ms), lever arm {'on' if lever_arm else 'off'}")
    print(f"{'seq':6s} {'td_ms':>6s} {'|g|':>6s} {'b_a (m/s^2)':>24s} {'rms r_p [mm]':>13s} {'rms r_v [mm/s]':>15s}")
    allp, allv = [], []
    for s in TRAIN_SEQS:
        ref = load_reference(s)
        t_img = ref[:, 0]
        kf = np.arange(0, len(t_img), kf_every)
        td = calibrate(s)["td_ms"]
        pre = preintegrate(s, t_img, kf, td, lever_arm=lever_arm)
        Rk = R.from_quat(ref[kf, 4:8]).as_matrix()
        pk = ref[kf, 1:4]
        sol = solve_velocities(pre, Rk, pk, np.array([0, G_NORM, 0]))
        rp = np.linalg.norm(sol["r_p"], axis=1) * 1e3
        rv = np.linalg.norm(sol["r_v"], axis=1) * 1e3
        allp.append(rp); allv.append(rv)
        print(f"{s:6s} {td:6.1f} {np.linalg.norm(sol['g']):6.3f} {np.array2string(sol['b_a'], precision=3):>24s} "
              f"{np.sqrt(np.mean(rp**2)):13.3f} {np.sqrt(np.mean(rv**2)):15.2f}")
    rp = np.concatenate(allp); rv = np.concatenate(allv)
    print(f"ALL    rms r_p {np.sqrt(np.mean(rp**2)):.3f} mm, median {np.median(rp):.3f} mm | rms r_v {np.sqrt(np.mean(rv**2)):.2f} mm/s")
    return rp, rv


def camera_span_error(method, kf_every=3):
    """RMS error of our method's relative displacement over a keyframe span (camera frame of i), in mm."""
    import os
    from common import OUT_DIR
    from evaluate import match_to_reference, parse_traj_file
    errs = []
    for s in TRAIN_SEQS:
        ref = load_reference(s)
        e, _ = match_to_reference(ref[:, 0], parse_traj_file(os.path.join(OUT_DIR, method, f"{s}.txt")))
        kf = np.arange(0, len(ref), kf_every)
        Rr = R.from_quat(ref[kf, 4:8]).as_matrix(); pr = ref[kf, 1:4]
        Re = R.from_quat(e[kf, 3:7]).as_matrix(); pe = e[kf, :3]
        d_ref = np.einsum("nji,nj->ni", Rr[:-1], pr[1:] - pr[:-1])
        d_est = np.einsum("nji,nj->ni", Re[:-1], pe[1:] - pe[:-1])
        errs.append(np.linalg.norm(d_est - d_ref, axis=1) * 1e3)
    e = np.concatenate(errs)
    return np.sqrt(np.mean(e**2)), np.median(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--kf-every", type=int, default=3)
    ap.add_argument("--no-lever-arm", action="store_true")
    ap.add_argument("--compare-method", default="hybrid_v3")
    a = ap.parse_args()
    if a.validate:
        validate(a.kf_every, not a.no_lever_arm)
        rms, med = camera_span_error(a.compare_method, a.kf_every)
        print(f"camera ({a.compare_method}) relative displacement error over the same span: rms {rms:.3f} mm, median {med:.3f} mm")


if __name__ == "__main__":
    main()
