"""GLOBAL STEREO BUNDLE ADJUSTMENT (+ optional gyro terms and motion prior).

Levenberg-Marquardt with analytic Jacobians and Schur complement (points eliminated),
robust Huber loss via iteratively reweighted least squares.

Input: an .npz with the "track" interface (see synth_ba_data.py):
    K, baseline, timestamps, poses_init (N,4,4 T_world_from_cam),
    obs (M,5): frame_idx, point_id, u_left, v_left, u_right
Optional: gyro_dR (N-1,3) relative rotations between consecutive frames measured by the gyro
          (rotation vectors, camera frame).

Cost (every residual whitened = divided by its std):
    sum_obs  rho_huber( || (g(X_i, C_k) - p_obs) / sigma_px || )        stereo reprojection
  + sum_k    || Log(dR_gyro^T R_k^T R_{k+1}) / sigma_gyro ||^2          gyro (optional)
  + sum_k    || (t_{k+1} - 2 t_k + t_{k-1}) / (sigma_acc dt^2) ||^2      motion prior (optional)
Pose update: R <- R Exp(dtheta), t <- t + dt. First pose fixed (gauge); calibration fixed (scale).

Usage:
    python bundle_adjust.py ../out/synthetic/seq01.npz --out-method synth_ba
"""
import argparse
import os
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation as Rot

from common import OUT_DIR, write_trajectory


def skew(v):
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


MIN_DISP = 0.5   # px; below this a stereo triangulation is meaningless
MIN_Z = 0.05     # m; candidate solutions with points closer/behind the camera are rejected


def init_points(obs, T, K, b):
    """Each point = median of its valid per-observation stereo triangulations.
    Returns (ids, X, ok) with ok=False for points without any valid stereo observation."""
    d = obs[:, 2] - obs[:, 4]
    valid = np.isfinite(d) & (d > MIN_DISP)
    Z = np.where(valid, K[0, 0] * b / np.where(valid, d, 1.0), np.nan)
    Xc = np.c_[(obs[:, 2] - K[0, 2]) * Z / K[0, 0], (obs[:, 3] - K[1, 2]) * Z / K[1, 1], Z]
    f = obs[:, 0].astype(int)
    Xw = np.einsum("mij,mj->mi", T[f, :3, :3], Xc) + T[f, :3, 3]
    ids, inv = np.unique(obs[:, 1].astype(int), return_inverse=True)
    X = np.zeros((len(ids), 3))
    ok = np.zeros(len(ids), bool)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv))]
    for p in range(len(ids)):
        sel = order[bounds[p]:bounds[p + 1]]
        sel = sel[valid[sel]]
        if len(sel):
            X[p] = np.median(Xw[sel], axis=0)
            ok[p] = True
    return ids, X, ok


class StereoBA:
    def __init__(self, K, b, t_ms, obs, *, sigma_px=0.5, huber=1.0, gyro_dR=None, sigma_gyro_deg=None,
                 sigma_acc=None, fixed=(0,), imu_pre=None, sigma_ba=0.3, g_norm=None, sigma_gnorm=0.005,
                 sigma_per_obs=None, loss="huber", opt_gyro_bias=False, sigma_bg_deg_s=0.1):
        self.K, self.b = K, float(b)
        self.t = np.asarray(t_ms) * 1e-3
        self.N = len(t_ms)
        self.obs = obs
        self.f = obs[:, 0].astype(int)
        self.has_right = np.isfinite(obs[:, 4])           # NaN u_right = monocular observation
        self.obs_filled = np.where(np.isfinite(obs[:, 2:5]), obs[:, 2:5], 0.0)
        self.point_ids, self.pid = np.unique(obs[:, 1].astype(int), return_inverse=True)
        self.P = len(self.point_ids)
        self.sigma_px, self.huber = sigma_px, huber
        self.sigma_per_obs = None if sigma_per_obs is None else np.asarray(sigma_per_obs, float)
        if self.sigma_per_obs is not None and self.sigma_per_obs.shape != (len(obs),):
            raise ValueError("sigma_per_obs must have one std per observation")
        if loss not in ("huber", "cauchy", "student"):
            raise ValueError(f"unknown robust loss {loss!r}")
        self.loss = loss
        self.gyro = None
        if gyro_dR is not None and sigma_gyro_deg is not None:
            self.gyro_ok = np.all(np.isfinite(gyro_dR), axis=1)        # NaN row = no IMU coverage
            self.gyro = Rot.from_rotvec(np.where(self.gyro_ok[:, None], gyro_dR, 0.0))
            sg = np.deg2rad(np.asarray(sigma_gyro_deg, float))
            self.sigma_gyro = np.broadcast_to(sg, (len(gyro_dR),)).copy()   # per-interval std
        self.sigma_acc = sigma_acc
        # accelerometer (A2): preintegrated dv, dp between consecutive keyframes (imu_preint.preintegrate)
        # extra unknowns appended after the 6N pose block: v_k (3N), gravity vector g (3), accel bias b_a (3)
        self.imu = None
        if imu_pre is not None:
            assert len(imu_pre) == self.N - 1, "one preintegrated interval per consecutive keyframe pair"
            ok = np.array([d["ok"] for d in imu_pre])
            Wm = np.zeros((self.N - 1, 6, 6))
            for m, d in enumerate(imu_pre):
                C = d["cov"][3:9, 3:9] + 1e-18 * np.eye(6)
                Wm[m] = np.linalg.inv(np.linalg.cholesky(C))           # whitening: W C W^T = I
            self.imu = dict(ok=ok, W=Wm, dt=np.array([d["dt"] for d in imu_pre]),
                            dv=np.array([d["dv"] for d in imu_pre]), dp=np.array([d["dp"] for d in imu_pre]),
                            Jv=np.array([d["J_ba"]["dv"] for d in imu_pre]),
                            Jp=np.array([d["J_ba"]["dp"] for d in imu_pre]), sigma_ba=sigma_ba,
                            g_norm=g_norm, sigma_gnorm=sigma_gnorm, opt_bg=False)
            if opt_gyro_bias:
                self.imu.update(
                    opt_bg=True,
                    Jv_bg=np.array([d["J_bg"]["dv"] for d in imu_pre]),
                    Jp_bg=np.array([d["J_bg"]["dp"] for d in imu_pre]),
                    JR_bg=np.array([d["J_bg"]["dR"] for d in imu_pre]),
                    sigma_bg=np.deg2rad(float(sigma_bg_deg_s)),
                )
        self.n_extra = 0 if self.imu is None else 3 * self.N + 6 + (3 if self.imu["opt_bg"] else 0)
        self.iv = 6 * self.N                      # first velocity column
        self.ig = 6 * self.N + 3 * self.N         # gravity columns
        self.iba = self.ig + 3                    # accel-bias columns
        self.ibg = self.iba + 3                   # gyro-bias correction, only when opt_bg
        self.free = np.setdiff1d(np.arange(self.N), list(fixed))
        # observations grouped by point (for the Schur complement)
        self.order = np.argsort(self.pid, kind="stable")
        self.bounds = np.r_[0, np.cumsum(np.bincount(self.pid, minlength=self.P))]

    # ------------------------------------------------------------------ residuals
    def _reproj(self, Rm, t, X, jac):
        Rk = Rm[self.f]
        Xc = np.einsum("mji,mj->mi", Rk, X[self.pid] - t[self.f])
        x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
        K, b = self.K, self.b
        s = self.sigma_px if self.sigma_per_obs is None else self.sigma_per_obs[:, None]
        pred = np.c_[K[0, 0] * x / z + K[0, 2], K[1, 1] * y / z + K[1, 2], K[0, 0] * (x - b) / z + K[0, 2]]
        r = (pred - self.obs_filled) / s
        r[~self.has_right, 2] = 0.0
        if not jac:
            return r, z
        Jp = np.zeros((len(x), 3, 3))
        Jp[:, 0, 0] = K[0, 0] / z; Jp[:, 0, 2] = -K[0, 0] * x / z**2
        Jp[:, 1, 1] = K[1, 1] / z; Jp[:, 1, 2] = -K[1, 1] * y / z**2
        Jp[:, 2, 0] = K[0, 0] / z; Jp[:, 2, 2] = -K[0, 0] * (x - b) / z**2
        Jp /= s if self.sigma_per_obs is None else self.sigma_per_obs[:, None, None]
        Jp[~self.has_right, 2, :] = 0.0
        RkT = np.transpose(Rk, (0, 2, 1))
        J_pose = np.concatenate([Jp @ skew(Xc), -Jp @ RkT], axis=2)  # (M,3,6) wrt (dtheta, dt)
        J_pt = Jp @ RkT                                               # (M,3,3)
        return r, z, J_pose, J_pt

    def _weights(self, r):
        n = np.linalg.norm(r, axis=1)
        if self.loss == "huber":
            w = np.ones_like(n)
            big = n > self.huber
            w[big] = self.huber / n[big]
            return w, n
        c = self.huber
        if self.loss == "cauchy":
            return 1.0 / (1.0 + (n / c) ** 2), n
        # Student-t, nu = 5, normalised so the weight is 1 at the origin.
        nu = 5.0
        return (nu * c * c) / (nu * c * c + n * n), n

    def cost(self, Rm, t, X, ext=None):
        """Robust cost; +inf if any observed point is behind/too close to its camera or non-finite."""
        r, z = self._reproj(Rm, t, X, jac=False)
        if not (np.all(np.isfinite(r)) and np.all(z > MIN_Z)):
            return np.inf
        _, n = self._weights(r)
        if self.loss == "huber":
            c = np.where(n <= self.huber, n**2, 2 * self.huber * n - self.huber**2).sum()
        elif self.loss == "cauchy":
            c = (self.huber ** 2 * np.log1p((n / self.huber) ** 2)).sum()
        else:
            nu = 5.0
            c = (nu * self.huber ** 2 * np.log1p((n ** 2) / (nu * self.huber ** 2))).sum()
        if self.gyro is not None:
            e, _J = self._gyro_biased(Rm, ext)
            c += np.sum(e**2)
        if self.sigma_acc is not None:
            c += np.sum(self._acc_res(t) ** 2)
        if self.imu is not None:
            e, eb = self._imu_res(Rm, t, ext)
            c += np.sum(e**2) + np.sum(eb**2)
            if self._bias_on():
                c += np.sum((self._db(ext) / self.imu["sigma_bg"]) ** 2)
        return 0.5 * c

    def _bias_on(self):
        return self.imu is not None and self.imu.get("opt_bg", False)

    def _db(self, ext):
        return ext[3 * self.N + 6:3 * self.N + 9]

    def _gyro_bias_jac(self):
        """Whitened dr_gyro / d(b_g). dR(b) ≈ dR(b_lin) Exp(J_bg db), so dr ≈ -J_bg db / sigma."""
        return -self.imu["JR_bg"] / self.sigma_gyro[:, None, None]

    def _unpack_ext(self, ext):
        N = self.N
        return ext[:3 * N].reshape(N, 3), ext[3 * N:3 * N + 3], ext[3 * N + 3:3 * N + 6]

    def _imu_res(self, Rm, t, ext, jac=False):
        """Whitened accelerometer residuals per keyframe pair (m -> m+1):
            r_v = R_i^T (v_j - v_i - g dt) - (dv + Jv b_a)
            r_p = R_i^T (p_j - p_i - v_i dt - 1/2 g dt^2) - (dp + Jp b_a)
        plus a weak prior b_a / sigma_ba. With jac=True also returns the whitened Jacobian blocks
        w.r.t. (theta_i, t_i, t_j, v_i, v_j, g, b_a), each (M-1, 6, 3)."""
        I = self.imu
        V, gv, ba = self._unpack_ext(ext)
        dt = I["dt"][:, None]
        RiT = np.transpose(Rm[:-1], (0, 2, 1))
        xv = np.einsum("nij,nj->ni", RiT, V[1:] - V[:-1] - gv * dt)
        xp = np.einsum("nij,nj->ni", RiT, t[1:] - t[:-1] - V[:-1] * dt - 0.5 * gv * dt**2)
        rv = xv - I["dv"] - np.einsum("nij,j->ni", I["Jv"], ba)
        rp = xp - I["dp"] - np.einsum("nij,j->ni", I["Jp"], ba)
        if I.get("opt_bg"):
            db = self._db(ext)
            rv = rv - np.einsum("nij,j->ni", I["Jv_bg"], db)
            rp = rp - np.einsum("nij,j->ni", I["Jp_bg"], db)
        e = np.einsum("nij,nj->ni", I["W"], np.c_[rv, rp])
        e[~I["ok"]] = 0.0
        eb = ba / I["sigma_ba"]
        if I["g_norm"] is not None:     # physical prior: known magnitude of gravity
            eb = np.r_[eb, (np.linalg.norm(gv) - I["g_norm"]) / I["sigma_gnorm"]]
        if not jac:
            return e, eb
        n = len(dt); Z = np.zeros((n, 3, 3)); dtt = dt[:, :, None]
        blocks = {
            "th_i": np.concatenate([skew(xv), skew(xp)], 1),              # right perturbation of R_i
            "t_i": np.concatenate([Z, -RiT], 1),
            "t_j": np.concatenate([Z, RiT], 1),
            "v_i": np.concatenate([-RiT, -RiT * dtt], 1),
            "v_j": np.concatenate([RiT, Z], 1),
            "g": np.concatenate([-RiT * dtt, -0.5 * RiT * dtt**2], 1),
            "b_a": np.concatenate([-I["Jv"], -I["Jp"]], 1),
        }
        if I.get("opt_bg"):
            blocks["b_g"] = np.concatenate([-I["Jv_bg"], -I["Jp_bg"]], 1)
        for k in blocks:
            blocks[k] = np.einsum("nij,njk->nik", I["W"], blocks[k])
            blocks[k][~I["ok"]] = 0.0
        return e, eb, blocks

    def _gyro_res(self, Rm):
        Rk = Rot.from_matrix(Rm[:-1]); Rk1 = Rot.from_matrix(Rm[1:])
        e = (self.gyro.inv() * Rk.inv() * Rk1).as_rotvec() / self.sigma_gyro[:, None]
        e[~self.gyro_ok] = 0.0
        return e

    def _gyro_biased(self, Rm, ext):
        """Gyro residual, plus its Jacobian w.r.t. the bias correction when that state is on.

        Intervals without IMU coverage stay exactly zero, including the bias column.
        """
        e = self._gyro_res(Rm)
        if not self._bias_on():
            return e, None
        J = self._gyro_bias_jac().copy()
        J[~self.gyro_ok] = 0.0
        e = e + np.einsum("nij,j->ni", J, self._db(ext))
        e[~self.gyro_ok] = 0.0
        return e, J

    def _acc_coeffs(self):
        """Coefficients (c_prev, c_cur, c_next) of the physical acceleration for unequal steps:
        a_k = ((t_{k+1}-t_k)/h1 - (t_k-t_{k-1})/h0) / hm, hm = (h0+h1)/2."""
        h = np.diff(self.t); h0, h1 = h[:-1], h[1:]; hm = 0.5 * (h0 + h1)
        return np.c_[1 / (h0 * hm), -(1 / h0 + 1 / h1) / hm, 1 / (h1 * hm)] / self.sigma_acc

    def _acc_res(self, t):
        c = self._acc_coeffs()
        return c[:, :1] * t[:-2] + c[:, 1:2] * t[1:-1] + c[:, 2:] * t[2:]

    # ------------------------------------------------------------------ one LM step
    def _normal_equations(self, Rm, t, X, ext=None):
        N, P = self.N, self.P
        r, z, Jc, Jl = self._reproj(Rm, t, X, jac=True)
        w, _ = self._weights(r)
        wJc = Jc * w[:, None, None]
        Hcc = np.zeros((N, 6, 6)); np.add.at(Hcc, self.f, np.einsum("mri,mrj->mij", wJc, Jc))
        gc = np.zeros((N, 6)); np.add.at(gc, self.f, np.einsum("mri,mr->mi", wJc, r))
        Hll = np.zeros((P, 3, 3)); np.add.at(Hll, self.pid, np.einsum("mri,mrj->mij", Jl * w[:, None, None], Jl))
        gl = np.zeros((P, 3)); np.add.at(gl, self.pid, np.einsum("mri,mr->mi", Jl * w[:, None, None], r))
        Hcl = np.einsum("mri,mrj->mij", wJc, Jl)  # (M,6,3)

        nt = 6 * N + self.n_extra
        H = np.zeros((nt, nt))
        for k in range(N):
            H[6 * k:6 * k + 6, 6 * k:6 * k + 6] += Hcc[k]
        g = np.zeros(nt); g[:6 * N] = gc.ravel()

        if self.imu is not None:
            e, eb, Jb = self._imu_res(Rm, t, ext, jac=True)
            for m in range(N - 1):
                if not self.imu["ok"][m]:
                    continue
                i, j = m, m + 1
                cols = {"th_i": 6 * i, "t_i": 6 * i + 3, "t_j": 6 * j + 3, "v_i": self.iv + 3 * i,
                        "v_j": self.iv + 3 * j, "g": self.ig, "b_a": self.iba}
                if self.imu.get("opt_bg"):
                    cols["b_g"] = self.ibg
                names = list(cols)
                Jm = np.concatenate([Jb[k][m] for k in names], 1)                       # (6, 21)
                idx = np.concatenate([np.arange(cols[k], cols[k] + 3) for k in names])
                np.add.at(H, (idx[:, None], idx[None, :]), Jm.T @ Jm)
                np.add.at(g, idx, Jm.T @ e[m])
            sb = self.imu["sigma_ba"]
            H[self.iba:self.iba + 3, self.iba:self.iba + 3] += np.eye(3) / sb**2
            g[self.iba:self.iba + 3] += eb[:3] / sb
            if self.imu["g_norm"] is not None:
                gv = self._unpack_ext(ext)[1]
                Jg = (gv / np.linalg.norm(gv)) / self.imu["sigma_gnorm"]          # d|g|/dg / sigma
                H[self.ig:self.ig + 3, self.ig:self.ig + 3] += np.outer(Jg, Jg)
                g[self.ig:self.ig + 3] += Jg * eb[3]
            if self.imu.get("opt_bg"):
                sb = self.imu["sigma_bg"]
                H[self.ibg:self.ibg + 3, self.ibg:self.ibg + 3] += np.eye(3) / sb ** 2
                g[self.ibg:self.ibg + 3] += self._db(ext) / sb ** 2

        if self.gyro is not None:  # e = Log(G^T R_k^T R_k1); de/dth_k1 ~ I, de/dth_k ~ -R_k1^T R_k
            e, Jbg = self._gyro_biased(Rm, ext)
            for k in range(N - 1):
                if not self.gyro_ok[k]:
                    continue
                A = -(Rm[k + 1].T @ Rm[k]) / self.sigma_gyro[k]
                B = np.eye(3) / self.sigma_gyro[k]
                ik, ik1 = 6 * k, 6 * (k + 1)
                H[ik:ik + 3, ik:ik + 3] += A.T @ A; H[ik1:ik1 + 3, ik1:ik1 + 3] += B.T @ B
                H[ik:ik + 3, ik1:ik1 + 3] += A.T @ B; H[ik1:ik1 + 3, ik:ik + 3] += B.T @ A
                g[ik:ik + 3] += A.T @ e[k]; g[ik1:ik1 + 3] += B.T @ e[k]
                if Jbg is not None:
                    Jb = Jbg[k]
                    ib = self.ibg
                    H[ib:ib + 3, ib:ib + 3] += Jb.T @ Jb
                    H[ik:ik + 3, ib:ib + 3] += A.T @ Jb
                    H[ib:ib + 3, ik:ik + 3] += Jb.T @ A
                    H[ik1:ik1 + 3, ib:ib + 3] += B.T @ Jb
                    H[ib:ib + 3, ik1:ik1 + 3] += Jb.T @ B
                    g[ib:ib + 3] += Jb.T @ e[k]
        if self.sigma_acc is not None:
            a = self._acc_res(t)
            C = self._acc_coeffs()
            for k in range(N - 2):
                c = C[k]
                idx = [6 * (k + j) + 3 for j in range(3)]
                for i1 in range(3):
                    g[idx[i1]:idx[i1] + 3] += c[i1] * a[k]
                    for i2 in range(3):
                        H[idx[i1]:idx[i1] + 3, idx[i2]:idx[i2] + 3] += c[i1] * c[i2] * np.eye(3)
        return H, g, Hll, gl, Hcl

    def _sparse_E(self, blocks):
        """(M,6,3) per-observation blocks -> sparse (6N, 3P) matrix."""
        if not hasattr(self, "_E_rc"):
            M = len(self.f)
            rows = (6 * self.f[:, None, None] + np.arange(6)[None, :, None]).repeat(3, 2)
            cols = (3 * self.pid[:, None, None] + np.arange(3)[None, None, :]).repeat(6, 1)
            self._E_rc = (rows.ravel(), cols.ravel())
        return csr_matrix((blocks.ravel(), self._E_rc), shape=(6 * self.N, 3 * self.P))

    def solve(self, T_init, X0, ext0=None, max_iter=30, mu=1e-3, tol=1e-8, verbose=False):
        Rm = T_init[:, :3, :3].copy(); t = T_init[:, :3, 3].copy(); X = X0.copy()
        ext = None if self.imu is None else np.asarray(ext0, float).copy()
        cost = self.cost(Rm, t, X, ext)
        if not np.isfinite(cost):
            raise ValueError("initial solution has points behind the camera or non-finite residuals")
        n6 = 6 * self.N
        free_idx = np.r_[(6 * self.free[:, None] + np.arange(6)).ravel(), np.arange(n6, n6 + self.n_extra)]
        hist = [cost]
        stop = False
        for it in range(max_iter):
            H, g, Hll, gl, Hcl = self._normal_equations(Rm, t, X, ext)
            # scale-aware LM damping: mu * max(diag, floor) so unconstrained variables stay solvable
            dH = np.diag(H).copy(); fl = 1e-6 * max(dH.max(), 1.0)
            dL = Hll[:, [0, 1, 2], [0, 1, 2]]; flL = 1e-6 * max(dL.max(), 1.0)
            for _retry in range(25):
                Hd = H.copy(); Hd[np.diag_indices_from(Hd)] += mu * np.maximum(dH, fl)
                Hll_d = Hll.copy()
                Hll_d[:, [0, 1, 2], [0, 1, 2]] += mu * np.maximum(dL, flL) + 1e-9 * flL
                try:
                    Hll_inv = np.linalg.inv(Hll_d)
                except np.linalg.LinAlgError:
                    mu *= 10; continue
                # Schur complement: S = Hcc - sum Hcl Hll^-1 Hcl^T ; rhs = g_c - sum Hcl Hll^-1 g_l
                B = np.einsum("mij,mjk->mik", Hcl, Hll_inv[self.pid])          # (M,6,3)
                rhs = g.copy()
                np.add.at(rhs[:n6].reshape(-1, 6), self.f, -np.einsum("mij,mj->mi", B, gl[self.pid]))
                # S = Hd - E Hll^-1 E^T with E (6N x 3P) sparse: one 6x3 block per observation.
                # Points only couple to the pose block; the IMU extras (v, g, b_a) are not touched.
                S = Hd.copy()
                S[:n6, :n6] -= (self._sparse_E(B) @ self._sparse_E(Hcl).T).toarray()
                Sf = S[np.ix_(free_idx, free_idx)]
                try:
                    dx = np.zeros(n6 + self.n_extra)
                    dx[free_idx] = cho_solve(cho_factor(Sf), -rhs[free_idx])
                except np.linalg.LinAlgError:
                    mu *= 10; continue
                dxc = dx[:n6].reshape(-1, 6)
                extn = None if ext is None else ext + dx[n6:]
                # back-substitute points: dl = Hll^-1 (-g_l - sum Hcl^T dc)
                tmp = -gl.copy()
                np.add.at(tmp, self.pid, -np.einsum("mji,mj->mi", Hcl, dxc[self.f]))
                dl = np.einsum("pij,pj->pi", Hll_inv, tmp)
                Rn = Rm @ Rot.from_rotvec(dxc[:, :3]).as_matrix()
                tn = t + dxc[:, 3:]
                Xn = X + dl
                new = self.cost(Rn, tn, Xn, extn)
                if new < cost:
                    Rm, t, X, cost, ext = Rn, tn, Xn, new, extn
                    mu = max(mu / 3, 1e-9)
                    break
                mu *= 4
                if mu > 1e8:
                    stop = True
                    break
            else:
                stop = True
            hist.append(cost)
            if verbose:
                print(f"  iter {it:2d} cost {cost:.6e} mu {mu:.1e}")
            if stop or cost == 0 or (hist[-2] - hist[-1]) / max(hist[-2], 1e-300) < tol:
                break
        T = np.tile(np.eye(4), (self.N, 1, 1)); T[:, :3, :3] = Rm; T[:, :3, 3] = t
        self.ext = ext
        return T, X, hist

    def reprojection_errors(self, T, X):
        r, z = self._reproj(T[:, :3, :3], T[:, :3, 3], X, jac=False)
        if self.sigma_per_obs is None:
            return np.linalg.norm(r * self.sigma_px, axis=1), z
        return np.linalg.norm(r * self.sigma_per_obs[:, None], axis=1), z


def motion_only(K, b, T0, X, obs_uvu, sigma_px=0.5, huber=1.0, iters=15, sigma_per_obs=None, loss="huber"):
    """Refine one pose with points fixed (iterative stereo PnP): LM + Huber IRLS, keeps the
    last pose that lowered the robust cost; returns T0 unchanged if nothing improves."""
    o = np.c_[np.zeros(len(X)), np.arange(len(X)), obs_uvu]
    ba = StereoBA(K, b, [0.0], o, sigma_px=sigma_px, huber=huber, fixed=(),
                  sigma_per_obs=sigma_per_obs, loss=loss)
    Rm = T0[None, :3, :3].copy(); t = T0[None, :3, 3].copy()
    cost = ba.cost(Rm, t, X)
    if not np.isfinite(cost):
        return T0
    mu = 1e-3
    for _ in range(iters):
        r, z, Jc, _ = ba._reproj(Rm, t, X, jac=True)
        w, _ = ba._weights(r)
        H = np.einsum("mri,mrj->ij", Jc * w[:, None, None], Jc)
        g = np.einsum("mri,mr->i", Jc * w[:, None, None], r)
        improved = False
        for _retry in range(10):
            try:
                dx = np.linalg.solve(H + mu * np.diag(np.maximum(np.diag(H), 1e-9)), -g)
            except np.linalg.LinAlgError:
                mu *= 10; continue
            Rn = Rm @ Rot.from_rotvec(dx[:3]).as_matrix()[None]; tn = t + dx[3:]
            new = ba.cost(Rn, tn, X)
            if new < cost:
                Rm, t, cost, mu, improved = Rn, tn, new, mu / 3, True
                break
            mu *= 10
        if not improved or np.linalg.norm(dx) < 1e-10:
            break
    T = np.eye(4); T[:3, :3] = Rm[0]; T[:3, 3] = t[0]
    return T


def _whiten_accel(pre):
    if pre is None or not pre.get("ok", False):
        return None
    cov = np.asarray(pre["cov"][3:9, 3:9], float) + 1e-18 * np.eye(6)
    try:
        return np.linalg.inv(np.linalg.cholesky(cov))
    except np.linalg.LinAlgError:
        return None


def refine_nonkeyframe(
    K, b, T_prev, T_next, T0, v_prev, v_next, g, b_a,
    X, obs_uvu, gyro_prev, gyro_next, sigma_gyro_rad,
    pre_prev, pre_next, sigma_px=0.5, huber=1.0, sigma_per_obs=None, loss="huber", iters=12,
):
    """Refine one frame that sits between two solved keyframes.

    Visual reprojection with the landmarks fixed, plus the gyro increment and the
    accelerometer preintegration on each one-frame gap. Keyframe poses, their
    velocities, gravity and the accelerometer bias stay fixed. Returns the 4x4 pose,
    or None when the initial cost is not finite (the caller keeps the visual fallback).
    """
    use_vis = X is not None and len(X) >= 6
    ba = None
    if use_vis:
        rows = np.c_[np.zeros(len(X)), np.arange(len(X)), obs_uvu]
        ba = StereoBA(
            K, b, [0.0], rows, sigma_px=sigma_px, huber=huber, fixed=(),
            sigma_per_obs=sigma_per_obs, loss=loss,
        )
    Rm = np.array(T0[:3, :3], dtype=float, copy=True)
    pos = np.array(T0[:3, 3], dtype=float, copy=True)
    vel = 0.5 * (np.asarray(v_prev, float) + np.asarray(v_next, float))
    g = np.asarray(g, float)
    b_a = np.asarray(b_a, float)
    R_prev, R_next = T_prev[:3, :3], T_next[:3, :3]
    p_prev, p_next = T_prev[:3, 3], T_next[:3, 3]
    W_prev, W_next = _whiten_accel(pre_prev), _whiten_accel(pre_next)

    def factors(Rm, pos, vel, include_visual):
        chunks, jacs = [], []

        def add(residual, jac):
            chunks.append(np.asarray(residual, float).ravel())
            if jac is not None:
                jacs.append(jac)

        if gyro_prev is not None and sigma_gyro_rad > 0 and np.all(np.isfinite(gyro_prev)):
            error = (
                Rot.from_rotvec(gyro_prev).inv() * Rot.from_matrix(R_prev).inv() * Rot.from_matrix(Rm)
            ).as_rotvec() / sigma_gyro_rad
            jac = np.zeros((3, 9))
            jac[:, :3] = np.eye(3) / sigma_gyro_rad
            add(error, jac)
        if gyro_next is not None and sigma_gyro_rad > 0 and np.all(np.isfinite(gyro_next)):
            error = (
                Rot.from_rotvec(gyro_next).inv() * Rot.from_matrix(Rm).inv() * Rot.from_matrix(R_next)
            ).as_rotvec() / sigma_gyro_rad
            jac = np.zeros((3, 9))
            jac[:, :3] = -(R_next.T @ Rm) / sigma_gyro_rad
            add(error, jac)
        if W_prev is not None:
            dt = float(pre_prev["dt"])
            RiT = R_prev.T
            dv = pre_prev["dv"] + pre_prev["J_ba"]["dv"] @ b_a
            dp = pre_prev["dp"] + pre_prev["J_ba"]["dp"] @ b_a
            rv = RiT @ (vel - v_prev - g * dt) - dv
            rp = RiT @ (pos - p_prev - v_prev * dt - 0.5 * g * dt * dt) - dp
            jac = np.zeros((6, 9))
            jac[0:3, 6:9] = RiT
            jac[3:6, 3:6] = RiT
            raw = np.r_[rv, rp]
            add(W_prev @ raw, W_prev @ jac)
        if W_next is not None:
            dt = float(pre_next["dt"])
            RiT = Rm.T
            dv = pre_next["dv"] + pre_next["J_ba"]["dv"] @ b_a
            dp = pre_next["dp"] + pre_next["J_ba"]["dp"] @ b_a
            xv = RiT @ (v_next - vel - g * dt)
            xp = RiT @ (p_next - pos - vel * dt - 0.5 * g * dt * dt)
            jac = np.zeros((6, 9))
            jac[0:3, 0:3] = skew(xv)
            jac[3:6, 0:3] = skew(xp)
            jac[3:6, 3:6] = -RiT
            jac[0:3, 6:9] = -RiT
            jac[3:6, 6:9] = -RiT * dt
            raw = np.r_[xv - dv, xp - dp]
            add(W_next @ raw, W_next @ jac)
        if include_visual and ba is not None:
            r, z, Jc, _ = ba._reproj(Rm[None], pos[None], X, jac=True)
            if not (np.all(np.isfinite(r)) and np.all(z > MIN_Z)):
                return None, None
            weight, _ = ba._weights(r)
            scale = np.sqrt(np.maximum(weight, 0.0))
            residual = (r * scale[:, None]).reshape(-1)
            jac = np.zeros((len(residual), 9))
            jac[:, :6] = (Jc * scale[:, None, None]).reshape(-1, 6)
            add(residual, jac)
        if not chunks:
            return np.zeros(0), np.zeros((0, 9))
        return np.concatenate(chunks), np.vstack(jacs)

    def total(Rm, pos, vel):
        visual = 0.0
        if ba is not None:
            visual = ba.cost(Rm[None], pos[None], X)
            if not np.isfinite(visual):
                return np.inf
        residual, _jac = factors(Rm, pos, vel, include_visual=False)
        if residual is None:
            return np.inf
        return visual + 0.5 * float(residual @ residual)

    # The IMU/gyro Jacobians are always wanted; the flag above is only the visual block.
    cost = total(Rm, pos, vel)
    if not np.isfinite(cost):
        return None
    mu = 1e-3
    for _ in range(iters):
        residual, jac = factors(Rm, pos, vel, include_visual=True)
        if residual is None or jac is None or len(residual) < 9:
            break
        H = jac.T @ jac
        grad = jac.T @ residual
        improved = False
        for _retry in range(10):
            try:
                dx = np.linalg.solve(H + mu * np.diag(np.maximum(np.diag(H), 1e-9)), -grad)
            except np.linalg.LinAlgError:
                mu *= 10
                continue
            Rn = Rm @ Rot.from_rotvec(dx[:3]).as_matrix()
            pn = pos + dx[3:6]
            vn = vel + dx[6:9]
            new = total(Rn, pn, vn)
            if new < cost:
                Rm, pos, vel, cost, mu = Rn, pn, vn, new, max(mu / 3, 1e-9)
                improved = True
                break
            mu *= 10
        if not improved or np.linalg.norm(dx) < 1e-10:
            break
    pose = np.eye(4)
    pose[:3, :3] = Rm
    pose[:3, 3] = pos
    return pose


def run_ba(d, *, keyframe_every=1, min_track=2, sigma_px=0.5, huber=1.0, outlier_px=None,
           gyro_dR=None, sigma_gyro_deg=None, sigma_acc=None, max_iter=30, verbose=False, imu=None,
           relaxed_sigma_mult=1.0, opt_gyro_bias=False, sigma_bg_deg_s=0.1, imu_nonkf=False, loss="huber"):
    """imu: None, or dict(seq=..., td_ms=..., sigma_a=..., sigma_ba=...) to add accelerometer terms (A2);
    alternatively dict(pre=<list from imu_preint.preintegrate over the keyframes>, g0=(3,), ...) for tests."""
    """BA on an npz-like dict. Returns T (N,4,4) for ALL frames and an info dict."""
    if opt_gyro_bias and imu is None:
        raise ValueError("opt_gyro_bias needs the accelerometer preintegration (imu=)")
    if imu_nonkf and (imu is None or "seq" not in imu):
        raise ValueError("imu_nonkf needs accelerometer preintegration loaded from a sequence")
    K, b, t = d["K"], float(d["baseline"]), d["timestamps"]
    T_init, obs = d["poses_init"], d["obs"]
    sigma_gyro_frame = None if sigma_gyro_deg is None else float(np.asarray(sigma_gyro_deg).reshape(-1)[0])
    N = len(T_init)
    info = {}
    t0 = time.time()

    sigma = None
    if relaxed_sigma_mult != 1.0:
        if "obs_relaxed" not in d:
            raise ValueError("relaxed_sigma_mult needs obs_relaxed aligned with obs")
        flags = np.asarray(d["obs_relaxed"])
        if flags.shape != (len(obs),):
            raise ValueError("obs_relaxed is not aligned with obs")
        sigma = np.full(len(obs), float(sigma_px))
        sigma[flags.astype(np.uint8) == 1] *= float(relaxed_sigma_mult)

    # basic sanity: finite left pixels; a right pixel only if its disparity is meaningful (else monocular)
    finite = np.all(np.isfinite(obs[:, :4]), axis=1)
    obs = obs[finite].copy()
    if sigma is not None:
        sigma = sigma[finite]
    bad_r = ~(np.isfinite(obs[:, 4]) & ((obs[:, 2] - obs[:, 4]) > MIN_DISP))
    obs[bad_r, 4] = np.nan

    def filter_tracks(o, min_frames, sig=None):
        """Keep points seen in >= min_frames distinct frames and with >= 1 valid stereo observation."""
        while True:
            if len(o) == 0:
                return o, sig
            key = np.unique(o[:, :2].astype(int), axis=0)          # distinct (frame, point)
            nfr = np.bincount(key[:, 1], minlength=int(o[:, 1].max()) + 1)
            has_st = np.zeros_like(nfr, bool); has_st[o[np.isfinite(o[:, 4]), 1].astype(int)] = True
            keep = (nfr[o[:, 1].astype(int)] >= min_frames) & has_st[o[:, 1].astype(int)]
            if keep.all():
                return o, sig
            o = o[keep]
            if sig is not None:
                sig = sig[keep]
            if len(o) == 0:
                return o, sig

    obs, sigma = filter_tracks(obs, max(min_track, 2), sigma)
    if len(obs) == 0:
        raise ValueError("no observations left after track filtering")

    kf = np.arange(0, N, keyframe_every)
    if kf[-1] != N - 1:
        kf = np.r_[kf, N - 1]
    is_kf = np.zeros(N, bool); is_kf[kf] = True
    remap = -np.ones(N, int); remap[kf] = np.arange(len(kf))
    on_kf = is_kf[obs[:, 0].astype(int)]
    obs_ba = obs[on_kf].copy()
    obs_ba[:, 0] = remap[obs_ba[:, 0].astype(int)]
    sigma_ba = None if sigma is None else sigma[on_kf]
    obs_ba, sigma_ba = filter_tracks(obs_ba, 2, sigma_ba)
    if len(obs_ba) == 0:
        raise ValueError("no keyframe observations left after filtering")

    use_gyro = gyro_dR is not None and sigma_gyro_deg is not None
    use_acc = sigma_acc is not None and keyframe_every == 1
    if sigma_acc is not None and keyframe_every > 1:
        info["warning"] = "motion prior disabled with keyframe_every > 1"
    gyro_kf, sg = None, None
    if use_gyro:
        # compose the per-frame gyro increments between consecutive keyframes; NaN if any gap is uncovered
        rows = []
        for a, c in zip(kf[:-1], kf[1:]):
            seg = gyro_dR[a:c]
            if not np.all(np.isfinite(seg)):
                rows.append(np.full(3, np.nan)); continue
            Rc = Rot.identity()
            for v in seg:
                Rc = Rc * Rot.from_rotvec(v)
            rows.append(Rc.as_rotvec())
        gyro_kf = np.array(rows)
        sg = sigma_gyro_deg * np.sqrt(np.diff(kf))          # random-walk growth over each span
    kw = dict(sigma_px=sigma_px, huber=huber, gyro_dR=gyro_kf, sigma_gyro_deg=sg,
              sigma_acc=sigma_acc if use_acc else None)
    nobs_kf = np.bincount(obs_ba[:, 0].astype(int), minlength=len(kf))
    info["frames_without_obs"] = int((nobs_kf == 0).sum())
    # gauge: fix the best-observed keyframe (a poorly observed anchor drags the whole solution)
    anchor = int(np.argmax(nobs_kf))
    kw["fixed"] = (anchor,)
    info["anchor_frame"] = int(kf[anchor])
    ids, X0, ok = init_points(obs_ba, T_init[kf], K, b)
    ext0 = None
    if imu is not None:
        from imu_preint import SIGMA_A, gravity_init, preintegrate
        if "pre" in imu:
            pre, g0 = imu["pre"], np.asarray(imu["g0"], float)
        else:
            pre = preintegrate(imu["seq"], t, kf, imu["td_ms"], b_g=np.asarray(imu.get("b_g", np.zeros(3)), float),
                               sigma_a=imu.get("sigma_a", SIGMA_A))
            g0 = gravity_init(imu["seq"], t[kf], T_init[kf, :3, :3], imu["td_ms"])
        tk = t[kf] * 1e-3
        V0 = np.gradient(T_init[kf, :3, 3], tk, axis=0)           # finite-difference velocities
        if imu.get("g_norm") is not None:            # start the optimiser at the known magnitude
            g0 = g0 / np.linalg.norm(g0) * imu["g_norm"]
        ext0 = np.r_[V0.ravel(), g0, np.zeros(3)]
        if opt_gyro_bias:
            ext0 = np.r_[ext0, np.zeros(3)]
        kw.update(imu_pre=pre, sigma_ba=imu.get("sigma_ba", 0.3), g_norm=imu.get("g_norm"),
                  sigma_gnorm=imu.get("sigma_gnorm", 0.005),
                  opt_gyro_bias=opt_gyro_bias, sigma_bg_deg_s=sigma_bg_deg_s)
        info["imu_intervals_ok"] = int(sum(p_["ok"] for p_ in pre))
    ba = StereoBA(K, b, t[kf], obs_ba, sigma_per_obs=sigma_ba, loss=loss, **kw)
    T_kf, X, hist = ba.solve(T_init[kf], X0, ext0, max_iter=max_iter, verbose=verbose)
    info["iters"] = len(hist) - 1

    ext_prev = getattr(ba, "ext", None)
    if outlier_px is not None:  # 6 <-> 7 loop: drop gross outliers and re-solve
        err, z = ba.reprojection_errors(T_kf, X)
        keep = (err < outlier_px) & (z > MIN_Z)
        info["removed_obs"] = int((~keep).sum())
        old = dict(zip(ba.point_ids, X))
        obs_ba2, sigma_ba2 = filter_tracks(obs_ba[keep], 2, None if sigma_ba is None else sigma_ba[keep])
        if len(obs_ba2) > 0:  # otherwise keep the first-pass solution
            obs_ba, sigma_ba = obs_ba2, sigma_ba2
            kw["fixed"] = (int(np.argmax(np.bincount(obs_ba[:, 0].astype(int), minlength=len(kf)))),)
            ba = StereoBA(K, b, t[kf], obs_ba, sigma_per_obs=sigma_ba, loss=loss, **kw)
            X0 = np.array([old[p] for p in ba.point_ids])
            T_kf, X, hist2 = ba.solve(T_kf, X0, None if imu is None else ext_prev, max_iter=max_iter, verbose=verbose)
            info["iters2"] = len(hist2) - 1
            info["anchor_frame"] = int(kf[kw["fixed"][0]])
            info["frames_without_obs"] = int((np.bincount(obs_ba[:, 0].astype(int), minlength=len(kf)) == 0).sum())

    if imu is not None:   # report the IMU estimates of the final pass
        Vh, gh, bh = ba._unpack_ext(ba.ext)
        info.update(g_est=gh.round(4).tolist(), g_norm=float(np.linalg.norm(gh)), b_a_est=bh.round(4).tolist())
        if ba.imu is not None and ba.imu.get("opt_bg"):
            info["b_g_corr_deg_s"] = np.rad2deg(ba._db(ba.ext)).round(5).tolist()
    if sigma is not None:
        info["relaxed_obs"] = int(np.sum(sigma > float(sigma_px) * (1.0 + 1e-12)))
    err, _ = ba.reprojection_errors(T_kf, X)
    info["reproj_median_px"] = float(np.median(err))
    info["final_cost"] = float(ba.cost(T_kf[:, :3, :3], T_kf[:, :3, 3], X, getattr(ba, "ext", None)))
    if ba.gyro is not None:
        info["gyro_cost"] = float(0.5 * np.sum(ba._gyro_res(T_kf[:, :3, :3]) ** 2))
    T = T_init.copy()
    T[kf] = T_kf
    if keyframe_every > 1:  # non-keyframes: motion-only refinement against the optimised points
        pt = {p: i for i, p in enumerate(ba.point_ids)}
        f_all = obs[:, 0].astype(int)
        pre_frames = v_of = g_sol = ba_sol = gyro_frame = None
        if imu_nonkf:
            from imu_calib import gyro_relative_rotations
            from imu_preint import SIGMA_A, preintegrate
            bias = np.asarray(imu.get("b_g", np.zeros(3)), float)
            if opt_gyro_bias and ba.imu is not None and ba.imu.get("opt_bg"):
                bias = bias + ba._db(ba.ext)
            pre_frames = preintegrate(
                imu["seq"], t, np.arange(N), imu["td_ms"], b_g=bias, sigma_a=imu.get("sigma_a", SIGMA_A),
            )
            gyro_frame, _covered = gyro_relative_rotations(imu["seq"], t, imu["td_ms"], bias)
            Vh, g_sol, ba_sol = ba._unpack_ext(ba.ext)
            v_of = np.zeros((N, 3))
            for slot, frame in enumerate(kf):
                v_of[int(frame)] = Vh[slot]
            info["imu_nonkf_frames"] = 0
        for k in np.where(~is_kf)[0]:
            kprev = kf[kf < k].max()
            T_guess = T[kprev] @ np.linalg.inv(T_init[kprev]) @ T_init[k]
            o = obs[f_all == k]
            sel = np.array([int(p) in pt for p in o[:, 1]], bool) if len(o) else np.zeros(0, bool)
            Xk = o_uv = sig_k = None
            if sel.sum() >= 6:
                Xk = X[[pt[int(p)] for p in o[sel, 1]]]
                o_uv = o[sel, 2:5]
                sig_k = None if sigma is None else sigma[f_all == k][sel]
            solved = None
            if (
                imu_nonkf and is_kf[k - 1] and k + 1 < N and is_kf[k + 1]
                and pre_frames is not None and v_of is not None
            ):
                solved = refine_nonkeyframe(
                    K, b, T[k - 1], T[k + 1], T_guess, v_of[k - 1], v_of[k + 1], g_sol, ba_sol,
                    Xk, o_uv,
                    None if gyro_frame is None else gyro_frame[k - 1],
                    None if gyro_frame is None else gyro_frame[k],
                    0.0 if sigma_gyro_frame is None else np.deg2rad(sigma_gyro_frame),
                    pre_frames[k - 1], pre_frames[k],
                    sigma_px, huber, sig_k, loss,
                )
                if solved is not None:
                    info["imu_nonkf_frames"] += 1
            if solved is not None:
                T[k] = solved
            elif Xk is not None and sigma is None and loss == "huber":
                T[k] = motion_only(K, b, T_guess, Xk, o_uv, sigma_px, huber)
            elif Xk is not None:
                T[k] = motion_only(K, b, T_guess, Xk, o_uv, sigma_px, huber, sigma_per_obs=sig_k, loss=loss)
            else:
                T[k] = T_guess
    info.update(seconds=round(time.time() - t0, 1), n_obs=len(obs_ba), n_points=ba.P)
    return T, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out-method", default="ba")
    ap.add_argument("--keyframe-every", type=int, default=1)
    ap.add_argument("--min-track", type=int, default=2)
    ap.add_argument("--sigma-px", type=float, default=0.5)
    ap.add_argument("--huber", type=float, default=1.0, help="Huber threshold in sigma units")
    ap.add_argument("--outlier-px", type=float, default=None)
    ap.add_argument("--max-iter", type=int, default=30)
    args = ap.parse_args()

    d = dict(np.load(args.npz))
    seq = os.path.splitext(os.path.basename(args.npz))[0]
    T, info = run_ba(d, keyframe_every=args.keyframe_every, min_track=args.min_track, sigma_px=args.sigma_px,
                     huber=args.huber, outlier_px=args.outlier_px, max_iter=args.max_iter, verbose=True)
    out = os.path.join(OUT_DIR, args.out_method, f"{seq}.txt")
    write_trajectory(out, d["timestamps"], T[:, :3, 3], Rot.from_matrix(T[:, :3, :3]).as_quat())
    print(info)
    print("wrote", out)


if __name__ == "__main__":
    main()
