from dataclasses import dataclass

import cv2
import numpy as np

from config import StereoVOConfig
from data_loader import Calibration

PNP_METHODS = {
    "EPNP": cv2.SOLVEPNP_EPNP,
    "SQPNP": cv2.SOLVEPNP_SQPNP,
    "AP3P": cv2.SOLVEPNP_AP3P,
    "ITERATIVE": cv2.SOLVEPNP_ITERATIVE,
}


@dataclass
class StereoFeatures:
    gray: np.ndarray
    pixels: np.ndarray
    points_3d: np.ndarray
    detected: int
    stereo_matches: int
    disparities: np.ndarray


@dataclass
class Keyframe:
    features: StereoFeatures
    # Rays with unit Z, so a point is rays[i] / inverse_depths[i] in keyframe coordinates.
    rays: np.ndarray
    inverse_depths: np.ndarray
    alive: np.ndarray
    last_pixels: np.ndarray
    # Fixed transform into the active (newest) keyframe of the local map.
    active_from_keyframe: np.ndarray
    frame_index: int = 0
    age: int = 0
    # False when the frame was forced in during blur / track loss; prefer keeping healthier ones.
    healthy: bool = True


@dataclass
class LocalMapTracks:
    """Current-frame observations of local-map features, expressed relative to the active keyframe."""

    slots: np.ndarray
    indices: np.ndarray
    pixels: np.ndarray
    rays: np.ndarray
    offsets: np.ndarray
    inverse_depths: np.ndarray
    disparities: np.ndarray

    def subset(self, selection: np.ndarray) -> "LocalMapTracks":
        return LocalMapTracks(*(getattr(self, name)[selection] for name in self.__dataclass_fields__))


@dataclass
class MotionStep:
    # Maps coordinates in the current left camera into the previous left camera.
    relative_transform: np.ndarray
    tracking_status: str = "INIT"
    trust_vo: bool = False
    detected_features: int = 0
    stereo_matches: int = 0
    valid_3d_points: int = 0
    tracked_features: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    reprojection_error_px: float = -1.0


def invert_rigid(transform: np.ndarray) -> np.ndarray:
    inverse = np.eye(4, dtype=np.float64)
    rotation, translation = transform[:3, :3], transform[:3, 3]
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def rotation_angle_deg(rotation: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))))


def refine_two_view_stereo(
    K: np.ndarray,
    baseline_m: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    rays: np.ndarray,
    inverse_depths: np.ndarray,
    keyframe_disparities: np.ndarray,
    current_left: np.ndarray,
    current_right_u: np.ndarray,
    *,
    anchor_offsets: np.ndarray | None = None,
    iterations: int = 10,
    huber_px: float = 1.0,
    gyro_rotation: np.ndarray | None = None,
    gyro_sigma_rad: float = np.deg2rad(0.15),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Jointly refine T_current_from_keyframe and per-point inverse depths with Levenberg–Marquardt.

    Each point is anchored on the left pixel of the keyframe that observed it, so in the reference
    keyframe X = rays / rho + anchor_offsets, where rays are the anchor's unit-Z rays rotated into the
    reference and anchor_offsets is the anchor origin (zero for points of the reference itself).
    Residuals in pixels are the anchor disparity, the current left pixel, and the current right column
    where available (NaN otherwise). Distant points have small, weakly constrained inverse depths, so
    they mostly inform rotation. Optional gyro_rotation is R_current_from_keyframe with residual
    log(R_gyro^T R_est) / sigma; a small sigma_rot lets vision dominate when inliers are plentiful.
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    fb = fx * baseline_m
    has_right = np.isfinite(current_right_u)
    right_obs = np.where(has_right, current_right_u, 0.0)
    offsets = np.zeros_like(rays) if anchor_offsets is None else anchor_offsets
    sigma = max(float(gyro_sigma_rad), 1e-6)

    def rotation_prior(R):
        if gyro_rotation is None:
            return np.zeros(3)
        residual, _ = cv2.Rodrigues(gyro_rotation.T @ R)
        return residual.ravel() / sigma

    def residuals(R, t, rho):
        h = (rays + rho[:, None] * offsets) @ R.T + rho[:, None] * t
        z = h[:, 2]
        u = fx * h[:, 0] / z + cx
        v = fy * h[:, 1] / z + cy
        ur = fx * (h[:, 0] - rho * baseline_m) / z + cx
        return h, np.column_stack((
            fb * rho - keyframe_disparities,
            u - current_left[:, 0],
            v - current_left[:, 1],
            np.where(has_right, ur - right_obs, 0.0),
        ))

    def robust_cost(res, R):
        a = np.abs(res)
        visual = float(np.sum(np.where(a <= huber_px, 0.5 * a**2, huber_px * a - 0.5 * huber_px**2)))
        prior = rotation_prior(R)
        return visual + 0.5 * float(prior @ prior)

    R, t, rho = rotation.copy(), translation.copy(), inverse_depths.copy()
    h, res = residuals(R, t, rho)
    if np.any(h[:, 2] <= 0):
        return R, t, rho
    cost = robust_cost(res, R)
    damping = 1e-3
    n = len(rays)
    for _ in range(iterations):
        hx, hy, hz = h[:, 0], h[:, 1], h[:, 2]
        inv_z = 1.0 / hz
        # Derivatives of each projection with respect to the scaled point h = rho * X_current.
        zeros = np.zeros(n)
        d_u = np.column_stack((fx * inv_z, zeros, -fx * hx * inv_z**2))
        d_v = np.column_stack((zeros, fy * inv_z, -fy * hy * inv_z**2))
        d_ur = np.column_stack((fx * inv_z, zeros, -fx * (hx - rho * baseline_m) * inv_z**2))

        # Left perturbation T <- exp(delta) T gives dh = omega x h + rho * dt and dh/drho = R s + t.
        dh_drho = offsets @ R.T + t
        jac_pose = np.zeros((n, 4, 6))
        jac_rho = np.zeros((n, 4))
        jac_rho[:, 0] = fb
        for row, d in ((1, d_u), (2, d_v), (3, d_ur)):
            jac_pose[:, row, :3] = np.cross(h, d)
            jac_pose[:, row, 3:] = rho[:, None] * d
            jac_rho[:, row] = np.sum(d * dh_drho, axis=1)
        jac_rho[:, 3] -= fb * inv_z
        jac_pose[~has_right, 3] = 0.0
        jac_rho[~has_right, 3] = 0.0

        magnitude = np.abs(res)
        weights = np.where(magnitude <= huber_px, 1.0, huber_px / np.maximum(magnitude, 1e-12))
        weights[~has_right, 3] = 0.0

        weighted_pose = jac_pose * weights[:, :, None]
        H_pp = np.einsum("nri,nrj->ij", weighted_pose, jac_pose)
        H_pr = np.einsum("nri,nr->ni", weighted_pose, jac_rho)
        h_rr = np.sum(weights * jac_rho**2, axis=1)
        b_p = np.einsum("nri,nr->i", weighted_pose, res)
        b_r = np.sum(weights * jac_rho * res, axis=1)
        if gyro_rotation is not None:
            # Left perturbation yields d log(R_gyro^T R) / d omega ≈ I near the prior.
            prior = rotation_prior(R)
            H_pp[:3, :3] += np.eye(3) / (sigma ** 2)
            b_p[:3] += prior / sigma

        improved = False
        for _attempt in range(6):
            h_rr_damped = h_rr * (1.0 + damping)
            schur = H_pp + damping * np.diag(np.diag(H_pp)) - (H_pr / h_rr_damped[:, None]).T @ H_pr
            gradient = b_p - H_pr.T @ (b_r / h_rr_damped)
            try:
                delta = np.linalg.solve(schur, -gradient)
            except np.linalg.LinAlgError:
                return R, t, rho
            delta_rho = -(b_r + H_pr @ delta) / h_rr_damped
            increment, _ = cv2.Rodrigues(delta[:3])
            R_new = increment @ R
            t_new = increment @ t + delta[3:]
            rho_new = np.maximum(rho + delta_rho, 1e-6)
            h_new, res_new = residuals(R_new, t_new, rho_new)
            if np.all(h_new[:, 2] > 0):
                cost_new = robust_cost(res_new, R_new)
                if cost_new < cost:
                    R, t, rho, h, res, cost = R_new, t_new, rho_new, h_new, res_new, cost_new
                    damping = max(damping / 3.0, 1e-7)
                    improved = True
                    break
            damping *= 4.0
        if not improved or np.linalg.norm(delta) < 1e-9:
            break
    return R, t, rho


@dataclass(frozen=True)
class _TrackGates:
    fast: bool
    fb: float
    reproj: float
    right_shift: float


class PersistentTracks:
    """Frame-to-frame feature tracks with persistent ids, exported as observations for bundle adjustment.

    They never feed the pose estimate. Every frame, live tracks are followed from the previous frame,
    rejected when they stop agreeing with their running world point under the estimated pose, matched
    along the rectified row in the right image, and grid cells below quota are refilled with new
    stereo corners. A lost landmark can come back with its old point id when its patch and stereo
    depth agree.     Observations are rows (frame, point_id, u_left, v_left, u_right), u_right NaN when
    the right match failed in that frame. ``exported`` also returns ``obs_relaxed``, a
    uint8 flag per row (1 when the sighting exists only because a fast-mode gate was relaxed).
    """

    def __init__(self, vo: "StereoVO"):
        self.vo = vo
        self.next_id = 0
        self.ids = np.empty(0, dtype=np.int32)
        self.pixels = np.empty((0, 2), dtype=np.float32)
        # Running world point per track and how many stereo triangulations it currently averages.
        self.points = np.empty((0, 3))
        self.weights = np.empty(0)
        patch = 2 * vo.config.track_patch_radius + 1
        self.patches = np.empty((0, patch, patch), dtype=np.float32)
        self.patch_ok = np.empty(0, dtype=bool)
        # Frames of geometry immunity after a re-id or a blur coast, and how many coasts in a row.
        self.grace = np.empty(0, dtype=np.int16)
        self.coast = np.empty(0, dtype=np.int16)
        self.previous_gray: np.ndarray | None = None
        self.world_from_current = np.eye(4)
        self.frames = 0
        self.fast_frames = 0
        self._sharpness: list[float] = []
        self.dropped = {"flow": 0, "geometry": 0, "reid": 0, "coast": 0}
        self._chunks: list[np.ndarray] = []
        # One uint8 flag per row of _chunks: 1 when that sighting exists only because a fast-mode gate was relaxed.
        self._relaxed_chunks: list[np.ndarray] = []
        self.bank_ids = np.empty(0, dtype=np.int32)
        self.bank_points = np.empty((0, 3))
        self.bank_patches = np.empty((0, patch, patch), dtype=np.float32)
        self.bank_weights = np.empty(0)
        self.bank_seen = np.empty(0, dtype=np.int32)

    def _keep(self, selection: np.ndarray) -> None:
        self.ids, self.pixels = self.ids[selection], self.pixels[selection]
        self.points, self.weights = self.points[selection], self.weights[selection]
        self.patches, self.patch_ok = self.patches[selection], self.patch_ok[selection]
        self.grace, self.coast = self.grace[selection], self.coast[selection]

    def _bank_keep(self, selection: np.ndarray) -> None:
        self.bank_ids = self.bank_ids[selection]
        self.bank_points = self.bank_points[selection]
        self.bank_patches = self.bank_patches[selection]
        self.bank_weights = self.bank_weights[selection]
        self.bank_seen = self.bank_seen[selection]

    def _world_points(self, pixels: np.ndarray, disparities: np.ndarray) -> np.ndarray:
        K = self.vo.K
        z = self.vo.focal_baseline / disparities
        camera = np.column_stack(((pixels[:, 0] - K[0, 2]) * z / K[0, 0], (pixels[:, 1] - K[1, 2]) * z / K[1, 1], z))
        return camera @ self.world_from_current[:3, :3].T + self.world_from_current[:3, 3]

    def _project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world points with the current pose. Returns pixels and camera-frame depth."""
        current_from_world = invert_rigid(self.world_from_current)
        camera = points @ current_from_world[:3, :3].T + current_from_world[:3, 3]
        depth = camera[:, 2]
        safe = np.where(depth > 1e-3, depth, 1.0)
        K = self.vo.K
        pixels = np.column_stack((
            K[0, 0] * camera[:, 0] / safe + K[0, 2],
            K[1, 1] * camera[:, 1] / safe + K[1, 2],
        )).astype(np.float32)
        return pixels, depth

    def _record(
        self,
        frame: int,
        ids: np.ndarray,
        pixels: np.ndarray,
        right_u: np.ndarray,
        relaxed: np.ndarray | None = None,
    ) -> None:
        if len(ids) == 0:
            return
        self._chunks.append(np.column_stack((np.full(len(ids), frame), ids, pixels, right_u)))
        if relaxed is None:
            flags = np.zeros(len(ids), dtype=np.uint8)
        else:
            flags = np.ascontiguousarray(relaxed, dtype=np.uint8)
            if flags.shape != (len(ids),):
                raise ValueError(f"obs_relaxed length {flags.shape[0]} does not match {len(ids)} observations")
        self._relaxed_chunks.append(flags)

    def _lk_params(self, fast: bool) -> dict:
        """Pose KLT, unless a fast frame or a track-only pyramid override needs its own dict."""
        config = self.vo.config
        if not (config.track_lk_window or config.track_lk_levels or (fast and config.track_fast_min_eig > 0)):
            return self.vo.lk_params
        params = dict(self.vo.lk_params)
        if config.track_lk_window:
            params["winSize"] = (config.track_lk_window, config.track_lk_window)
        if config.track_lk_levels:
            params["maxLevel"] = config.track_lk_levels
        if fast and config.track_fast_min_eig > 0:
            params["minEigThreshold"] = config.track_fast_min_eig
        return params

    def _gates(self, guide_rotation: np.ndarray, left: np.ndarray, sharpness: float | None) -> _TrackGates:
        """Relax the left-track gates when the gyro is spinning or the raw image goes soft."""
        config = self.vo.config
        angle = rotation_angle_deg(guide_rotation) if guide_rotation is not None else 0.0
        rate = angle * 30.0
        if sharpness is None:
            sharpness = float(cv2.Laplacian(left, cv2.CV_32F).var())
        baseline = float(np.median(self._sharpness)) if self._sharpness else sharpness
        self._sharpness.append(sharpness)
        if len(self._sharpness) > 45:
            del self._sharpness[:-45]
        blur = (
            config.track_blur_sharpness_ratio > 0
            and baseline > 1.0
            and sharpness < config.track_blur_sharpness_ratio * baseline
        )
        fast = rate >= config.track_fast_gyro_deg_s or blur
        fb = config.track_max_forward_backward_error_px
        reproj = config.track_max_reprojection_px
        right_shift = config.track_right_max_shift_px
        if fast:
            fb = max(fb, config.track_fast_fb_error_px)
            reproj = max(reproj, config.track_fast_reproj_px)
            right_shift = max(right_shift, config.track_fast_right_shift_px)
        return _TrackGates(fast, fb, reproj, right_shift)

    def _extract_patch(self, gray: np.ndarray, x: float, y: float) -> np.ndarray | None:
        radius = self.vo.config.track_patch_radius
        height, width = gray.shape
        if not (radius + 1 <= x < width - radius - 1 and radius + 1 <= y < height - radius - 1):
            return None
        patch = cv2.getRectSubPix(gray, (2 * radius + 1, 2 * radius + 1), (float(x), float(y)))
        patch = np.asarray(patch, dtype=np.float32)
        patch -= patch.mean()
        norm = float(np.linalg.norm(patch))
        if norm < 15.0:
            return None
        patch /= norm
        return patch

    def _refresh_patches(self, gray: np.ndarray, selection: np.ndarray) -> None:
        for index in np.flatnonzero(selection):
            patch = self._extract_patch(gray, float(self.pixels[index, 0]), float(self.pixels[index, 1]))
            if patch is not None:
                self.patches[index] = patch
                self.patch_ok[index] = True

    def _search_patch(
        self, gray: np.ndarray, patch: np.ndarray, u: float, v: float, radius: int
    ) -> tuple[float, float, float, float] | None:
        """Best NCC of a normalized patch inside a box around (u, v). Returns peak, second, x, y."""
        radius = int(radius)
        half = patch.shape[0] // 2
        height, width = gray.shape
        x0 = int(round(u)) - radius
        y0 = int(round(v)) - radius
        x1 = int(round(u)) + radius
        y1 = int(round(v)) + radius
        if x0 - half < 0 or y0 - half < 0 or x1 + half >= width or y1 + half >= height:
            return None
        roi = gray[y0 - half:y1 + half + 1, x0 - half:x1 + half + 1].astype(np.float32)
        response = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
        iy, ix = np.unravel_index(int(np.argmax(response)), response.shape)
        peak = float(response[iy, ix])
        if not np.isfinite(peak):
            return None
        suppressed = response.copy()
        suppressed[max(0, iy - 2):iy + 3, max(0, ix - 2):ix + 3] = -1.0
        second = float(suppressed.max()) if suppressed.size else -1.0
        shift_x = shift_y = 0.0
        if 0 < ix < response.shape[1] - 1:
            before, after = float(response[iy, ix - 1]), float(response[iy, ix + 1])
            curvature = before - 2.0 * peak + after
            if curvature < -1e-6:
                shift_x = float(np.clip(0.5 * (before - after) / curvature, -1.0, 1.0))
        if 0 < iy < response.shape[0] - 1:
            before, after = float(response[iy - 1, ix]), float(response[iy + 1, ix])
            curvature = before - 2.0 * peak + after
            if curvature < -1e-6:
                shift_y = float(np.clip(0.5 * (before - after) / curvature, -1.0, 1.0))
        return peak, second, x0 + ix + shift_x, y0 + iy + shift_y

    def _bank(self, indices: np.ndarray) -> None:
        """Remember established landmarks so a later detection can keep their point id."""
        config = self.vo.config
        if not config.track_reid or len(indices) == 0:
            return
        keep = [int(index) for index in indices if self.weights[index] >= config.track_reid_min_weight and self.patch_ok[index]]
        if not keep:
            return
        keep_arr = np.asarray(keep, dtype=int)
        if len(self.bank_ids):
            self._bank_keep(~np.isin(self.bank_ids, self.ids[keep_arr]))
        count = len(keep_arr)
        self.bank_ids = np.concatenate((self.bank_ids, self.ids[keep_arr]))
        self.bank_points = np.concatenate((self.bank_points, self.points[keep_arr]))
        self.bank_patches = np.concatenate((self.bank_patches, self.patches[keep_arr]))
        self.bank_weights = np.concatenate((self.bank_weights, self.weights[keep_arr]))
        self.bank_seen = np.concatenate((self.bank_seen, np.full(count, self.frames, dtype=np.int32)))

    def _expire_bank(self) -> None:
        config = self.vo.config
        if len(self.bank_ids) == 0:
            return
        fresh = (self.frames - self.bank_seen) <= config.track_reid_memory_frames
        if len(self.ids):
            fresh &= ~np.isin(self.bank_ids, self.ids)
        self._bank_keep(fresh)
        extra = len(self.bank_ids) - config.track_reid_max_landmarks
        if extra > 0:
            oldest = np.argsort(self.bank_seen, kind="stable")[:extra]
            mask = np.ones(len(self.bank_ids), dtype=bool)
            mask[oldest] = False
            self._bank_keep(mask)

    def _coast(self, gray: np.ndarray, centers: np.ndarray, failed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keep a fast-motion track that KLT dropped when its patch is still next to the prediction."""
        config = self.vo.config
        ok = np.zeros(len(failed), dtype=bool)
        radius = max(1, int(round(config.track_coast_radius_px)))
        limit = config.track_coast_radius_px ** 2
        for index in np.flatnonzero(failed):
            if self.coast[index] >= config.track_coast_frames or not self.patch_ok[index]:
                continue
            found = self._search_patch(
                gray, self.patches[index], float(centers[index, 0]), float(centers[index, 1]), radius
            )
            if found is None:
                continue
            peak, _second, px, py = found
            if peak < config.track_coast_min_ncc:
                continue
            if (px - centers[index, 0]) ** 2 + (py - centers[index, 1]) ** 2 > limit:
                continue
            ok[index] = True
            centers[index, 0] = px
            centers[index, 1] = py
        return ok, centers

    def _reidentify(self, left: np.ndarray, right: np.ndarray, fast: bool, right_u: np.ndarray) -> np.ndarray:
        """Project lost landmarks and reuse the old point id when the patch and the disparity agree."""
        config = self.vo.config
        if not config.track_reid or len(self.bank_ids) == 0:
            return right_u
        self._expire_bank()
        if len(self.bank_ids) == 0:
            return right_u
        projected, depth = self._project(self.bank_points)
        radius = config.track_reid_fast_radius_px if fast else config.track_reid_radius_px
        margin = config.track_patch_radius + radius + 2
        height, width = left.shape
        inside = (
            (depth > 1e-3)
            & (projected[:, 0] >= margin) & (projected[:, 0] < width - margin)
            & (projected[:, 1] >= margin) & (projected[:, 1] < height - margin)
        )
        live = set(int(point_id) for point_id in self.ids)
        hits = []
        search = max(1, int(round(radius)))
        for index in np.flatnonzero(inside):
            point_id = int(self.bank_ids[index])
            if point_id in live:
                continue
            found = self._search_patch(
                left, self.bank_patches[index], float(projected[index, 0]), float(projected[index, 1]), search
            )
            if found is None:
                continue
            peak, second, px, py = found
            if peak < config.track_reid_min_ncc or peak - second < config.track_reid_peak_gap:
                continue
            if (px - projected[index, 0]) ** 2 + (py - projected[index, 1]) ** 2 > radius ** 2:
                continue
            hits.append((peak, int(index), px, py, float(depth[index])))
        if not hits:
            return right_u
        hits.sort(key=lambda item: -item[0])
        separation = config.track_reid_separation_px
        chosen = []
        taken: list[tuple[float, float]] = []
        for peak, index, px, py, point_depth in hits:
            if len(self.pixels) and np.min(np.linalg.norm(self.pixels - np.array([px, py]), axis=1)) < separation:
                continue
            if any((px - ox) ** 2 + (py - oy) ** 2 < separation ** 2 for ox, oy in taken):
                continue
            taken.append((px, py))
            chosen.append((index, px, py, point_depth))
        if not chosen:
            return right_u
        pixels = np.array([[px, py] for _index, px, py, _depth in chosen], dtype=np.float32)
        disparities = self.vo.focal_baseline / np.array([point_depth for *_rest, point_depth in chosen])
        min_ncc = config.track_min_right_ncc if config.track_min_right_ncc > 0 else None
        refined = self.vo._refine_right(
            left, right, pixels, disparities, config.track_reid_max_disp_px, min_ncc=min_ncc
        )
        measured = pixels[:, 0] - refined
        stereo_ok = (
            np.isfinite(refined)
            & (measured >= self.vo.min_disparity)
            & (measured <= self.vo.max_disparity)
        )
        if not stereo_ok.any():
            return right_u
        picked = [item for item, ok in zip(chosen, stereo_ok) if ok]
        indices = np.array([item[0] for item in picked], dtype=int)
        new_pixels = np.array([[item[1], item[2]] for item in picked], dtype=np.float32)
        new_right = refined[stereo_ok]
        self.ids = np.concatenate((self.ids, self.bank_ids[indices]))
        self.pixels = np.concatenate((self.pixels, new_pixels))
        self.points = np.concatenate((self.points, self.bank_points[indices]))
        self.weights = np.concatenate((self.weights, self.bank_weights[indices]))
        self.patches = np.concatenate((self.patches, self.bank_patches[indices]))
        self.patch_ok = np.concatenate((self.patch_ok, np.ones(len(indices), dtype=bool)))
        self.grace = np.concatenate((
            self.grace, np.full(len(indices), config.track_reid_grace_frames, dtype=np.int16)
        ))
        self.coast = np.concatenate((self.coast, np.zeros(len(indices), dtype=np.int16)))
        self.dropped["reid"] += int(len(indices))
        drop = np.ones(len(self.bank_ids), dtype=bool)
        drop[indices] = False
        self._bank_keep(drop)
        if len(right_u) == 0:
            return new_right
        return np.concatenate((right_u, new_right))

    def update(
        self,
        left: np.ndarray,
        right: np.ndarray,
        step: MotionStep,
        guide_rotation: np.ndarray,
        sharpness: float | None = None,
    ) -> None:
        vo, config = self.vo, self.vo.config
        frame = self.frames
        self.frames += 1
        self.world_from_current = self.world_from_current @ step.relative_transform
        gates = self._gates(guide_rotation, left, sharpness)
        if gates.fast:
            self.fast_frames += 1
        right_u = np.empty(0)
        relaxed_live = np.zeros(len(self.ids), dtype=np.uint8)
        if self.previous_gray is not None and len(self.ids):
            guess = vo._predict(self.pixels, guide_rotation) if config.track_use_gyro_init else None
            valid, target, fb_err = vo._track(
                self.previous_gray, left, self.pixels, guess, gates.fb, lk_params=self._lk_params(gates.fast)
            )
            coasted = np.zeros(len(self.ids), dtype=bool)
            if gates.fast and config.track_coast_frames > 0 and (~valid).any():
                centers = guess if guess is not None else self._project(self.points)[0]
                coasted, coast_pixels = self._coast(left, np.array(centers, dtype=np.float32, copy=True), ~valid)
                if coasted.any():
                    target = np.array(target, copy=True)
                    target[coasted] = coast_pixels[coasted]
                    valid = valid | coasted
                    self.grace[coasted] = np.maximum(
                        self.grace[coasted], np.int16(config.track_coast_grace_frames)
                    )
            self.dropped["coast"] += int(coasted.sum())
            survived = valid & ~coasted
            self.coast[coasted] += 1
            self.coast[survived] = 0
            self.dropped["flow"] += int((~valid).sum())
            # Fast-mode only: FB above the calm gate (still inside the fast gate), or a coasted left track.
            # The mask of kept tracks is unchanged; this only labels rows for the back-end.
            tracked = valid & ~coasted
            fb_relaxed = np.zeros(len(self.ids), dtype=bool)
            if tracked.any():
                err = fb_err[tracked]
                fb_relaxed[tracked] = (err > config.track_max_forward_backward_error_px) & (
                    err <= config.track_fast_fb_error_px
                )
            relaxed_live[coasted | fb_relaxed] = np.uint8(1)
            self._bank(np.flatnonzero(~valid))
            self._keep(valid)
            relaxed_live = relaxed_live[valid]
            self.pixels = np.ascontiguousarray(target[valid], dtype=np.float32)

            projected, depth = self._project(self.points)
            reproj_err = np.linalg.norm(projected - self.pixels, axis=1)
            consistent = depth > 1e-3
            if step.trust_vo:
                consistent &= (reproj_err <= gates.reproj) | (self.grace > 0)
                # Above the calm reprojection gate: kept by the wider fast gate or by coast grace.
                relaxed_live[(reproj_err > config.track_max_reprojection_px) & consistent] = np.uint8(1)
            self.dropped["geometry"] += int((~consistent).sum())
            self._bank(np.flatnonzero(~consistent))
            self._keep(consistent)
            relaxed_live = relaxed_live[consistent]
            self.grace = np.maximum(self.grace - 1, 0).astype(np.int16)
            depth = depth[consistent]

            # The predicted disparity seeds the 1D search, so the max shift is also the consistency gate.
            # A failed right match does not end the track: u_right stays NaN until the next sharp frame.
            min_ncc = config.track_min_right_ncc if config.track_min_right_ncc > 0 else None
            right_u = vo._refine_right(
                left, right, self.pixels, vo.focal_baseline / np.maximum(depth, 1e-6), gates.right_shift,
                min_ncc=min_ncc,
            )
            disparities = self.pixels[:, 0] - right_u
            stereo = np.isfinite(right_u)
            stereo[stereo] = (disparities[stereo] >= vo.min_disparity) & (disparities[stereo] <= vo.max_disparity)
            right_u[~stereo] = np.nan
            # A blurry triangulation walks the landmark off the rigid point, so the point and the
            # patch stay put. The sighting still counts, otherwise a track born into a spin can
            # never be re-identified.
            if step.trust_vo and stereo.any():
                if not gates.fast:
                    fresh = self._world_points(self.pixels[stereo], disparities[stereo])
                    weights = self.weights[stereo]
                    self.points[stereo] = (self.points[stereo] * weights[:, None] + fresh) / (weights[:, None] + 1.0)
                    self.weights[stereo] = np.minimum(weights + 1.0, config.track_point_memory)
                    self._refresh_patches(left, stereo)
                else:
                    self.weights[stereo] = np.minimum(self.weights[stereo] + 1.0, config.track_point_memory)
        right_u = self._reidentify(left, right, gates.fast, right_u)
        extra = len(self.ids) - len(relaxed_live)
        if extra > 0:
            # Re-identified landmarks are not a fast-mode gate relaxation.
            relaxed_live = np.concatenate((relaxed_live, np.zeros(extra, dtype=np.uint8)))
        self._record(frame, self.ids, self.pixels, right_u, relaxed_live)
        self._spawn(frame, left, right)
        self.previous_gray = left

    def _spawn(self, frame: int, left: np.ndarray, right: np.ndarray) -> None:
        """Detect new stereo corners in grid cells below quota, away from the live tracks."""
        vo, config = self.vo, self.vo.config
        h, w = left.shape
        xs = np.linspace(0, w, config.grid_columns + 1, dtype=int)
        ys = np.linspace(0, h, config.grid_rows + 1, dtype=int)
        columns = np.clip(np.searchsorted(xs, self.pixels[:, 0], side="right") - 1, 0, config.grid_columns - 1)
        rows = np.clip(np.searchsorted(ys, self.pixels[:, 1], side="right") - 1, 0, config.grid_rows - 1)
        counts = np.bincount(rows * config.grid_columns + columns, minlength=config.grid_rows * config.grid_columns)
        # Per-cell quality levels accept weak corners in textureless cells (smooth skin, highlights),
        # which drift within a few frames, so births also need a fraction of the global corner response.
        response = cv2.cornerMinEigenVal(left, blockSize=5)
        mask = np.where(response >= config.track_spawn_min_quality * response.max(), 255, 0).astype(np.uint8)
        for x, y in np.rint(self.pixels).astype(int):
            cv2.circle(mask, (int(x), int(y)), config.track_min_distance_px, 0, -1)

        found = []
        for row, (top, bottom) in enumerate(zip(ys[:-1], ys[1:])):
            for column, (start, stop) in enumerate(zip(xs[:-1], xs[1:])):
                missing = config.track_cell_quota - counts[row * config.grid_columns + column]
                if missing <= 0:
                    continue
                corners = cv2.goodFeaturesToTrack(
                    left[top:bottom, start:stop],
                    maxCorners=int(missing),
                    qualityLevel=config.corner_quality,
                    minDistance=config.track_min_distance_px,
                    mask=mask[top:bottom, start:stop],
                    blockSize=5,
                )
                if corners is not None:
                    found.append(corners.reshape(-1, 2) + np.array([start, top], dtype=np.float32))
        if not found:
            return
        corners = vo._subpixel(left, np.concatenate(found).astype(np.float32))
        pixels, disparities, _ = vo._match_stereo(left, right, corners)
        if not len(pixels):
            return
        ids = np.arange(self.next_id, self.next_id + len(pixels), dtype=np.int32)
        self.next_id += len(pixels)
        self._record(frame, ids, pixels, pixels[:, 0] - disparities)
        patches = np.zeros((len(pixels), *self.patches.shape[1:]), dtype=np.float32)
        patch_ok = np.zeros(len(pixels), dtype=bool)
        for index, (x, y) in enumerate(pixels):
            patch = self._extract_patch(left, float(x), float(y))
            if patch is not None:
                patches[index] = patch
                patch_ok[index] = True
        self.ids = np.concatenate((self.ids, ids))
        self.pixels = np.concatenate((self.pixels, pixels.astype(np.float32)))
        self.points = np.concatenate((self.points, self._world_points(pixels, disparities)))
        self.weights = np.concatenate((self.weights, np.ones(len(pixels))))
        self.patches = np.concatenate((self.patches, patches))
        self.patch_ok = np.concatenate((self.patch_ok, patch_ok))
        self.grace = np.concatenate((self.grace, np.zeros(len(pixels), dtype=np.int16)))
        self.coast = np.concatenate((self.coast, np.zeros(len(pixels), dtype=np.int16)))

    def exported(self) -> tuple[np.ndarray, np.ndarray]:
        """Observations of points seen at least twice, plus the aligned ``obs_relaxed`` flags.

        Observations are ``(frame, point_id, u_left, v_left, u_right)``. ``obs_relaxed`` is
        ``uint8`` and the same length: 1 when that sighting exists only because a fast-mode
        relaxation kept it, 0 otherwise. See ``save_tracks`` for the three conditions.
        """
        if not self._chunks:
            return np.empty((0, 5)), np.empty((0,), dtype=np.uint8)
        obs = np.concatenate(self._chunks)
        if len(self._relaxed_chunks) != len(self._chunks):
            raise RuntimeError("obs_relaxed chunks are out of sync with observations")
        flags = np.concatenate(self._relaxed_chunks)
        if len(flags) != len(obs):
            raise RuntimeError("obs_relaxed is not aligned with observations")
        ids = obs[:, 1].astype(np.int64)
        keep = np.bincount(ids)[ids] >= 2
        return obs[keep], np.ascontiguousarray(flags[keep], dtype=np.uint8)

    def observations(self) -> np.ndarray:
        """All (frame, point_id, u_left, v_left, u_right) rows of points observed in at least two frames."""
        obs, _relaxed = self.exported()
        return obs

    def stats(self) -> dict:
        """Track-length summary of the observations exported to the bundle adjustment."""
        summary = {
            "tracks": 0,
            "length_median": 0.0,
            "length_mean": 0.0,
            "length_p90": 0.0,
            "obs_per_frame_min": 0,
            "obs": 0,
            "dropped_flow": int(self.dropped["flow"]),
            "dropped_geometry": int(self.dropped["geometry"]),
            "reid": int(self.dropped["reid"]),
            "coast": int(self.dropped["coast"]),
            "fast_frames": int(self.fast_frames),
            "bank": int(len(self.bank_ids)),
        }
        if not self._chunks:
            return summary
        obs = self.observations()
        if len(obs) == 0:
            return summary
        lengths = np.bincount(obs[:, 1].astype(np.int64))
        lengths = lengths[lengths > 0]
        counts = np.bincount(obs[:, 0].astype(int), minlength=self.frames)
        summary.update(
            tracks=int(len(lengths)),
            length_median=float(np.median(lengths)),
            length_mean=float(lengths.mean()),
            length_p90=float(np.percentile(lengths, 90)),
            obs_per_frame_min=int(counts.min()) if self.frames else 0,
            obs=int(len(obs)),
        )
        return summary


class StereoVO:
    def __init__(self, calibration: Calibration, config: StereoVOConfig):
        self.config = config
        self.K = calibration.camera_matrix
        self.K_inv = np.linalg.inv(self.K)
        self.baseline_m = calibration.baseline_m
        self.focal_baseline = self.K[0, 0] * calibration.baseline_m
        self.min_disparity = self.focal_baseline / config.max_depth_m
        self.max_disparity = self.focal_baseline / config.min_depth_m
        self.pnp_flag = PNP_METHODS[config.pnp_method.upper()]
        self.clahe = (
            cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=(config.clahe_tile_grid,) * 2)
            if config.use_clahe
            else None
        )
        # Local map, newest (active) keyframe first.
        self.keyframes: list[Keyframe] = []
        self.active_from_last = np.eye(4)
        self.last_frame: tuple[np.ndarray, np.ndarray] | None = None
        self.last_healthy_frame: tuple[np.ndarray, np.ndarray, int] | None = None
        self.velocity = np.eye(4)
        self.lk_params = {
            "winSize": (config.lk_window, config.lk_window),
            "maxLevel": config.lk_levels,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        }
        self.frame_index = -1
        self.frames_since_keyframe = 0
        self.fail_streak = 0
        self.keyframe_frames: set[int] = set()
        self._recent_inlier_ratio: list[float] = []
        self.tracks = PersistentTracks(self) if config.export_tracks else None

    @property
    def keyframe_indices(self) -> np.ndarray:
        return np.array(sorted(self.keyframe_frames), dtype=np.int32)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return self.clahe.apply(gray) if self.clahe is not None else gray

    def detect(self, gray: np.ndarray) -> np.ndarray:
        """Pick a fixed number of strong corners per grid cell and refine them to subpixel accuracy."""
        h, w = gray.shape
        xs = np.linspace(0, w, self.config.grid_columns + 1, dtype=int)
        ys = np.linspace(0, h, self.config.grid_rows + 1, dtype=int)
        points = []
        for top, bottom in zip(ys[:-1], ys[1:]):
            for left, right in zip(xs[:-1], xs[1:]):
                corners = cv2.goodFeaturesToTrack(
                    gray[top:bottom, left:right],
                    maxCorners=self.config.corners_per_cell,
                    qualityLevel=self.config.corner_quality,
                    minDistance=self.config.corner_min_distance,
                    blockSize=5,
                )
                if corners is not None:
                    points.append(corners.reshape(-1, 2) + np.array([left, top], dtype=np.float32))
        if not points:
            return np.empty((0, 2), dtype=np.float32)
        return self._subpixel(gray, np.concatenate(points).astype(np.float32))

    def _subpixel(self, gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
        if self.config.corner_subpix_window > 0 and len(corners):
            window = (self.config.corner_subpix_window,) * 2
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01)
            refined = cv2.cornerSubPix(gray, corners.reshape(-1, 1, 2).copy(), window, (-1, -1), criteria)
            refined = refined.reshape(-1, 2)
            # Keep the original corner where the refinement wandered off.
            stable = np.linalg.norm(refined - corners, axis=1) <= self.config.corner_subpix_window
            corners = np.where(stable[:, None], refined, corners)
        return corners

    def _match_row(self, left: np.ndarray, right: np.ndarray, x: float, y: float) -> float | None:
        """Return the subpixel disparity of the left pixel (x, y) from normalized cross-correlation."""
        radius = self.config.stereo_patch_radius
        tolerance = self.config.stereo_row_tolerance
        size = 2 * radius + 1
        d_min = int(np.floor(self.min_disparity))
        d_max = min(int(np.ceil(self.max_disparity)), int(np.floor(x - radius - 1)))
        if d_max - d_min < 3:
            return None
        patch = cv2.getRectSubPix(left, (size, size), (float(x), float(y)), patchType=cv2.CV_32F)
        if patch.std() < 6:
            return None
        # Column j of the score map is the template centered at right x = x - d_max + j.
        strip_size = (d_max - d_min + 1 + 2 * radius, 2 * tolerance + size)
        strip_center = (float(x) - 0.5 * (d_max + d_min), float(y))
        strip = cv2.getRectSubPix(right, strip_size, strip_center, patchType=cv2.CV_32F)
        scores = cv2.matchTemplate(strip, patch, cv2.TM_CCOEFF_NORMED)
        row, col = np.unravel_index(np.argmax(scores), scores.shape)
        peak = scores[row, col]
        if peak < self.config.stereo_min_correlation:
            return None

        # Distinct horizontal peaks indicate ambiguous depth, even on neighboring rows.
        left_peak = np.max(scores[:, :max(0, col - 2)], initial=-1.0)
        right_peak = np.max(scores[:, col + 3:], initial=-1.0)
        if peak - max(left_peak, right_peak) < self.config.stereo_min_peak_gap:
            return None

        shift = 0.0
        if 0 < col < scores.shape[1] - 1:
            before, after = scores[row, col - 1], scores[row, col + 1]
            curvature = before - 2.0 * peak + after
            if curvature < -1e-6:
                shift = 0.5 * (before - after) / curvature
        return d_max - (col + shift)

    def _refine_right(
        self,
        left: np.ndarray,
        right: np.ndarray,
        pixels: np.ndarray,
        disparities: np.ndarray,
        max_shift_px: float,
        min_ncc: float | None = None,
    ) -> np.ndarray:
        """Refine right-image columns by 1D Lucas–Kanade along the rectified row; NaN marks rejections.

        A 2D tracker slides along edges (the aperture problem), whereas rectified matches share a row.
        """
        result = np.full(len(pixels), np.nan)
        if len(pixels) == 0:
            return result
        h, w = left.shape
        radius = self.config.stereo_lk_window // 2
        offsets = np.arange(-radius, radius + 1, dtype=np.float32)
        offset_x, offset_y = (grid.ravel() for grid in np.meshgrid(offsets, offsets))
        x_left = pixels[:, :1].astype(np.float32)
        rows = pixels[:, 1:2].astype(np.float32) + offset_y
        start = x_left[:, 0] - disparities.astype(np.float32)
        inside = (
            (start - radius - max_shift_px >= 0)
            & (start + radius + max_shift_px < w - 1)
            & (x_left[:, 0] - radius >= 0) & (x_left[:, 0] + radius < w - 1)
            & (pixels[:, 1] - radius >= 0) & (pixels[:, 1] + radius < h - 1)
        )
        if not inside.any():
            return result
        x_left, rows, start = x_left[inside], rows[inside], start[inside]

        left_f = left.astype(np.float32)
        right_f = right.astype(np.float32)
        right_dx = cv2.Scharr(right_f, cv2.CV_32F, 1, 0, scale=1.0 / 32.0)
        template = cv2.remap(left_f, x_left + offset_x, rows, cv2.INTER_LINEAR)
        template -= template.mean(axis=1, keepdims=True)
        template_norm = np.linalg.norm(template, axis=1)

        column = start.copy()
        step = np.zeros_like(column)
        for _ in range(10):
            sample_x = column[:, None] + offset_x
            patch = cv2.remap(right_f, sample_x, rows, cv2.INTER_LINEAR)
            gradient = cv2.remap(right_dx, sample_x, rows, cv2.INTER_LINEAR)
            patch -= patch.mean(axis=1, keepdims=True)
            gradient -= gradient.mean(axis=1, keepdims=True)
            # Match the template's contrast to the patch so left/right gain differences cancel.
            gain = np.linalg.norm(patch, axis=1) / np.maximum(template_norm, 1e-6)
            error = patch - gain[:, None] * template
            curvature = np.sum(gradient**2, axis=1)
            step = np.clip(-np.sum(gradient * error, axis=1) / np.maximum(curvature, 1e-6), -1.0, 1.0)
            column += step
            if np.all(np.abs(step) < 1e-3):
                break
        ok = (
            (np.abs(step) < 0.05)
            & (np.abs(column - start) <= max_shift_px)
            & (template_norm > 1e-3)
        )
        if min_ncc is not None:
            agreement = np.sum(patch * template, axis=1) / (
                np.maximum(np.linalg.norm(patch, axis=1), 1e-6) * np.maximum(template_norm, 1e-6)
            )
            ok &= agreement >= min_ncc
        columns = np.full(len(column), np.nan)
        columns[ok] = column[ok]
        result[inside] = columns
        return result

    def _stereo_features(self, left: np.ndarray, right: np.ndarray) -> StereoFeatures:
        corners = self.detect(left)
        valid_pixels, valid_disparities, stereo_matches = self._match_stereo(left, right, corners)
        z = self.focal_baseline / valid_disparities
        # Unproject the left pixel along its ray to the depth derived from stereo.
        x = (valid_pixels[:, 0] - self.K[0, 2]) * z / self.K[0, 0]
        y = (valid_pixels[:, 1] - self.K[1, 2]) * z / self.K[1, 1]
        points = np.column_stack((x, y, z))
        return StereoFeatures(left, valid_pixels, points, len(corners), stereo_matches, valid_disparities)

    def _match_stereo(
        self, left: np.ndarray, right: np.ndarray, corners: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Return the corners with a valid subpixel disparity, those disparities, and the raw match count."""
        radius = self.config.stereo_patch_radius
        tolerance = self.config.stereo_row_tolerance
        h, w = left.shape
        pixels, disparities = [], []
        for corner in corners:
            x, y = float(corner[0]), float(corner[1])
            if not (radius + 1 <= x < w - radius - 1 and radius + tolerance + 1 <= y < h - radius - tolerance - 1):
                continue
            disparity = self._match_row(left, right, x, y)
            if disparity is not None:
                pixels.append(corner)
                disparities.append(disparity)

        pixels = np.asarray(pixels, dtype=np.float32).reshape(-1, 2)
        disparities = np.asarray(disparities, dtype=np.float64)
        stereo_matches = len(pixels)
        if self.config.stereo_lk_refinement and stereo_matches:
            right_columns = self._refine_right(
                left, right, pixels, disparities, self.config.stereo_max_lk_shift_px
            )
            keep = np.isfinite(right_columns)
            pixels, disparities = pixels[keep], pixels[keep, 0] - right_columns[keep]
        valid = (disparities >= self.min_disparity) & (disparities <= self.max_disparity)
        return pixels[valid], disparities[valid], stereo_matches

    def _make_keyframe(self, left: np.ndarray, right: np.ndarray, frame_index: int) -> Keyframe:
        features = self._stereo_features(left, right)
        pixels = features.pixels.astype(np.float64)
        rays = np.column_stack((
            (pixels[:, 0] - self.K[0, 2]) / self.K[0, 0],
            (pixels[:, 1] - self.K[1, 2]) / self.K[1, 1],
            np.ones(len(pixels)),
        ))
        return Keyframe(
            features=features,
            rays=rays,
            inverse_depths=features.disparities / self.focal_baseline,
            alive=np.ones(len(pixels), dtype=bool),
            last_pixels=features.pixels.copy(),
            active_from_keyframe=np.eye(4),
            frame_index=frame_index,
        )

    def _predict(self, pixels: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """Map last-frame pixels through the pure-rotation homography K R^T K^-1 (R = R_last_from_current)."""
        homography = self.K @ rotation.T @ self.K_inv
        projected = np.column_stack((pixels, np.ones(len(pixels)))) @ homography.T
        return (projected[:, :2] / projected[:, 2:]).astype(np.float32)

    def _track(
        self,
        source_gray: np.ndarray,
        gray: np.ndarray,
        source: np.ndarray,
        guess: np.ndarray | None = None,
        max_forward_backward_error_px: float | None = None,
        lk_params: dict | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Track source pixels into gray.

        Returns the validity mask, the tracked pixels, and the forward-backward error
        in pixels (NaN where the reverse flow was not computed). The mask is unchanged
        by reporting that error.
        """
        if max_forward_backward_error_px is None:
            max_forward_backward_error_px = self.config.max_forward_backward_error_px
        empty = np.zeros(len(source), dtype=bool)
        fb_error = np.full(len(source), np.nan, dtype=np.float64)
        if len(source) == 0:
            return empty, source, fb_error
        source = np.ascontiguousarray(source, dtype=np.float32)
        params = self.lk_params if lk_params is None else lk_params
        if guess is None:
            target, status, _ = cv2.calcOpticalFlowPyrLK(source_gray, gray, source, None, **params)
        else:
            target, status, _ = cv2.calcOpticalFlowPyrLK(
                source_gray, gray, source, np.ascontiguousarray(guess, dtype=np.float32).copy(),
                None, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **params,
            )
        if target is None or status is None:
            return empty, source, fb_error
        h, w = gray.shape
        valid = (
            (status.ravel() == 1)
            & (target[:, 0] >= 0) & (target[:, 0] < w)
            & (target[:, 1] >= 0) & (target[:, 1] < h)
        )
        if not valid.any():
            return valid, target, fb_error

        # A reliable track should come back to the original pixel in the reverse direction.
        back, status, _ = cv2.calcOpticalFlowPyrLK(
            gray, source_gray, target[valid], source[valid].copy(), None,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **params,
        )
        if back is None or status is None:
            return empty, target, fb_error
        err = np.linalg.norm(back - source[valid], axis=1)
        fb_error[valid] = err
        consistent = (status.ravel() == 1) & (err <= max_forward_backward_error_px)
        valid[np.flatnonzero(valid)[~consistent]] = False
        return valid, target, fb_error

    def estimate_motion(self, points: np.ndarray, pixels: np.ndarray, step: MotionStep) -> np.ndarray:
        """Fit metric motion and return the indices of RANSAC inliers for debugging."""
        step.tracked_features = len(pixels)
        if step.tracked_features < self.config.min_inliers:
            step.tracking_status = "LOW_TRACKS"
            return np.empty(0, dtype=int)

        points = np.ascontiguousarray(points, dtype=np.float64)
        pixels = np.ascontiguousarray(pixels, dtype=np.float64)
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                points, pixels, self.K, None,
                iterationsCount=self.config.ransac_iterations,
                reprojectionError=self.config.ransac_threshold_px,
                confidence=0.999,
                flags=self.pnp_flag,
            )
        except cv2.error:
            step.tracking_status = "PNP_FAILED"
            return np.empty(0, dtype=int)
        if not ok or inliers is None:
            step.tracking_status = "PNP_FAILED"
            return np.empty(0, dtype=int)

        inliers = inliers.ravel()
        step.inliers = len(inliers)
        step.inlier_ratio = step.inliers / step.tracked_features
        if step.inliers < self.config.min_inliers or step.inlier_ratio < self.config.min_inlier_ratio:
            step.tracking_status = "LOW_INLIERS"
            return inliers

        rvec, tvec = cv2.solvePnPRefineLM(points[inliers], pixels[inliers], self.K, None, rvec, tvec)
        rotation, _ = cv2.Rodrigues(rvec)
        translation = tvec.ravel()
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3], transform[:3, 3] = rotation, translation
        if (
            not np.isfinite(transform).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1.0)
            or np.any((points[inliers] @ rotation[2]) + translation[2] <= 0)
        ):
            step.tracking_status = "INVALID_POSE"
            return inliers

        projected, _ = cv2.projectPoints(points[inliers], rvec, tvec, self.K, None)
        error = np.linalg.norm(projected.reshape(-1, 2) - pixels[inliers], axis=1)
        step.reprojection_error_px = float(np.median(error))
        if not np.isfinite(error).all() or step.reprojection_error_px > self.config.ransac_threshold_px:
            step.reprojection_error_px = -1.0
            step.tracking_status = "INVALID_POSE"
            return inliers

        # PnP maps reference-camera 3D points into the current camera.
        step.relative_transform = invert_rigid(transform)
        step.trust_vo = True
        step.tracking_status = "TRACKING"
        return inliers

    def _gyro_current_from_active(self, imu_rotation: np.ndarray) -> np.ndarray:
        """Compose frame-to-frame gyro with the last active←previous pose into R_current_from_active."""
        previous_from_active = invert_rigid(self.active_from_last)[:3, :3]
        return imu_rotation.T @ previous_from_active

    def _maybe_reseed_from_gyro(self, step: MotionStep, imu_rotation: np.ndarray | None) -> None:
        """If PnP rotation jumps away from the gyro with few inliers, restart the polish from the gyro."""
        if imu_rotation is None or not self.config.use_gyro_prior_in_lm:
            return
        active_from_current = step.relative_transform
        previous_from_current = invert_rigid(self.active_from_last) @ active_from_current
        divergence = rotation_angle_deg(imu_rotation.T @ previous_from_current[:3, :3])
        if divergence <= self.config.gyro_pnp_max_divergence_deg:
            return
        if step.inliers > self.config.gyro_pnp_reseed_max_inliers and step.inlier_ratio >= self.config.min_inlier_ratio:
            return
        current_from_active = invert_rigid(active_from_current)
        current_from_active[:3, :3] = self._gyro_current_from_active(imu_rotation)
        step.relative_transform = invert_rigid(current_from_active)

    def _refine_with_stereo(
        self,
        tracks: LocalMapTracks,
        left: np.ndarray,
        right: np.ndarray,
        step: MotionStep,
        imu_rotation: np.ndarray | None,
    ) -> np.ndarray:
        """Polish a trusted PnP step with the stereo refinement; return the surviving track positions."""
        current_from_active = invert_rigid(step.relative_transform)
        R, t = current_from_active[:3, :3], current_from_active[:3, 3]
        rays, offsets, rho = tracks.rays, tracks.offsets, tracks.inverse_depths
        h = (rays + rho[:, None] * offsets) @ R.T + rho[:, None] * t
        predicted_disparity = self.focal_baseline * rho / h[:, 2]
        right_u = self._refine_right(
            left, right, tracks.pixels, predicted_disparity, self.config.refinement_right_max_shift_px
        )
        gyro_rotation = None
        weak_vision = (
            step.inliers <= self.config.gyro_prior_max_inliers
            or step.inlier_ratio <= self.config.gyro_prior_max_inlier_ratio
        )
        if (
            imu_rotation is not None
            and self.config.use_gyro_prior_in_lm
            and self.config.use_imu_guidance
            and weak_vision
        ):
            gyro_rotation = self._gyro_current_from_active(imu_rotation)
        R_new, t_new, rho_new = refine_two_view_stereo(
            self.K, self.baseline_m, R, t, rays, rho, tracks.disparities,
            tracks.pixels.astype(np.float64), right_u,
            anchor_offsets=offsets,
            iterations=self.config.refinement_iterations,
            huber_px=self.config.refinement_huber_px,
            gyro_rotation=gyro_rotation,
            gyro_sigma_rad=np.deg2rad(self.config.gyro_prior_sigma_deg),
        )
        everything = np.arange(len(rays))
        h = (rays + rho_new[:, None] * offsets) @ R_new.T + rho_new[:, None] * t_new
        if not np.isfinite(h).all() or np.any(h[:, 2] <= 0):
            return everything
        projected = np.column_stack((
            self.K[0, 0] * h[:, 0] / h[:, 2] + self.K[0, 2],
            self.K[1, 1] * h[:, 1] / h[:, 2] + self.K[1, 2],
        ))
        error = np.linalg.norm(projected - tracks.pixels, axis=1)
        keep = np.flatnonzero(error <= self.config.ransac_threshold_px)
        if len(keep) < self.config.min_inliers:
            return everything
        refined = np.eye(4)
        refined[:3, :3], refined[:3, 3] = R_new, t_new
        step.relative_transform = invert_rigid(refined)
        step.reprojection_error_px = float(np.median(error[keep]))
        tracks.inverse_depths[:] = rho_new
        return keep

    def _gather_tracks(self, left: np.ndarray, imu_rotation: np.ndarray | None) -> LocalMapTracks:
        """Track the live features of every local-map keyframe into the current left image."""
        frame_rotation = imu_rotation if imu_rotation is not None else self.velocity[:3, :3]
        parts = []
        for slot, keyframe in enumerate(self.keyframes):
            indices = np.flatnonzero(keyframe.alive)
            guess = (
                self._predict(keyframe.last_pixels[indices], frame_rotation)
                if self.config.use_imu_guidance and len(indices)
                else None
            )
            valid, target, _fb_error = self._track(
                keyframe.features.gray, left, keyframe.features.pixels[indices], guess
            )
            indices = indices[valid]
            transform = keyframe.active_from_keyframe
            parts.append((
                np.full(len(indices), slot), indices, target[valid],
                keyframe.rays[indices] @ transform[:3, :3].T,
                np.tile(transform[:3, 3], (len(indices), 1)),
                keyframe.inverse_depths[indices], keyframe.features.disparities[indices],
            ))
        if not parts:
            empty = lambda shape, dtype: np.empty(shape, dtype=dtype)
            return LocalMapTracks(
                empty(0, int), empty(0, int), empty((0, 2), np.float32),
                empty((0, 3), float), empty((0, 3), float), empty(0, float), empty(0, float),
            )
        slots, indices, pixels, rays, offsets, rho, disparities = (np.concatenate(column) for column in zip(*parts))
        return LocalMapTracks(
            slots.astype(int), indices.astype(int), pixels.reshape(-1, 2).astype(np.float32),
            rays.reshape(-1, 3), offsets.reshape(-1, 3), rho.astype(np.float64), disparities.astype(np.float64),
        )

    def _track_local_map(
        self,
        left: np.ndarray,
        right: np.ndarray,
        imu_rotation: np.ndarray | None,
        image: np.ndarray | None,
    ) -> tuple[MotionStep, np.ndarray | None]:
        features = self.keyframes[0].features
        step = MotionStep(
            np.eye(4),
            detected_features=features.detected,
            stereo_matches=features.stereo_matches,
            valid_3d_points=len(features.points_3d),
        )
        tracks = self._gather_tracks(left, imu_rotation)
        points = tracks.rays / tracks.inverse_depths[:, None] + tracks.offsets
        inliers = self.estimate_motion(points, tracks.pixels, step)
        if not step.trust_vo:
            return step, None
        self._maybe_reseed_from_gyro(step, imu_rotation)
        if self.config.stereo_refinement and self.config.use_stereo_lm_refine:
            subset = tracks.subset(inliers)
            kept = self._refine_with_stereo(subset, left, right, step, imu_rotation)
            # Refined depths only seed the next solve; each keyframe keeps its measured disparity.
            for slot, keyframe in enumerate(self.keyframes):
                mine = subset.slots == slot
                keyframe.inverse_depths[subset.indices[mine]] = subset.inverse_depths[mine]
            inliers = inliers[kept]
            step.inliers = len(inliers)
            step.inlier_ratio = step.inliers / step.tracked_features

        active_from_current = step.relative_transform
        step.relative_transform = invert_rigid(self.active_from_last) @ active_from_current
        self.active_from_last = active_from_current
        for slot, keyframe in enumerate(self.keyframes):
            chosen = inliers[tracks.slots[inliers] == slot]
            keyframe.alive[:] = False
            keyframe.alive[tracks.indices[chosen]] = True
            keyframe.last_pixels[tracks.indices[chosen]] = tracks.pixels[chosen]
        self.keyframes[0].age += 1

        overlay = None
        if image is not None:
            overlay = image.copy()
            for index in inliers:
                origin = self.keyframes[tracks.slots[index]].features.pixels[tracks.indices[index]]
                start = tuple(np.rint(origin).astype(int))
                end = tuple(np.rint(tracks.pixels[index]).astype(int))
                cv2.line(overlay, start, end, (0, 190, 255), 1, cv2.LINE_AA)
                cv2.circle(overlay, end, 2, (0, 255, 0), -1)
            cv2.putText(
                overlay, f"inliers: {step.inliers}/{step.tracked_features}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )
        return step, overlay

    def _median_recent(self, values: list[float], default: float) -> float:
        return float(np.median(values)) if values else default

    def _is_healthy_candidate(self, step: MotionStep) -> bool:
        """A keyframe candidate needs a trusted step whose inlier ratio is not collapsing."""
        if not step.trust_vo or step.inlier_ratio < self.config.keyframe_min_inlier_ratio:
            return False
        floor = self.config.keyframe_track_drop_fraction * self._median_recent(
            self._recent_inlier_ratio, step.inlier_ratio
        )
        return step.inlier_ratio >= floor

    def _tracking_lost(self, step: MotionStep) -> bool:
        alive = int(self.keyframes[0].alive.sum())
        floor = max(
            self.config.min_inliers,
            int(self.config.keyframe_lost_track_fraction * max(len(self.keyframes[0].alive), 1)),
        )
        return alive < floor or step.tracked_features < floor

    def _note_step_health(self, step: MotionStep) -> None:
        if step.trust_vo:
            self._recent_inlier_ratio.append(float(step.inlier_ratio))
            self._recent_inlier_ratio = self._recent_inlier_ratio[-self.config.keyframe_health_window :]

    def _advance_last_pixels(self, imu_rotation: np.ndarray | None) -> None:
        """Keep KLT seeds current while vision is untrusted so a healthy keyframe can re-engage after blur."""
        rotation = imu_rotation if imu_rotation is not None else self.velocity[:3, :3]
        for keyframe in self.keyframes:
            indices = np.flatnonzero(keyframe.alive)
            if len(indices):
                keyframe.last_pixels[indices] = self._predict(keyframe.last_pixels[indices], rotation)

    def _needs_new_keyframe(self) -> bool:
        if not self.config.use_keyframes:
            return True
        keyframe = self.keyframes[0]
        alive = int(keyframe.alive.sum())
        if alive < max(self.config.keyframe_min_tracks, self.config.keyframe_min_track_fraction * len(keyframe.alive)):
            return True
        return (
            rotation_angle_deg(self.active_from_last[:3, :3]) > self.config.keyframe_max_rotation_deg
            or np.linalg.norm(self.active_from_last[:3, 3]) > self.config.keyframe_max_translation_m
        )

    def _push_keyframe(
        self,
        left: np.ndarray,
        right: np.ndarray,
        keep_local_map: bool,
        frame_index: int,
        *,
        healthy: bool = True,
    ) -> None:
        """Make the given frame the active keyframe; prefer retaining healthy older ones in the map."""
        keyframe = self._make_keyframe(left, right, frame_index)
        keyframe.healthy = healthy and len(keyframe.features.points_3d) >= self.config.min_inliers
        self.keyframe_frames.add(frame_index)
        kept = []
        if keep_local_map:
            new_from_active = invert_rigid(self.active_from_last)
            candidates = []
            for previous in self.keyframes:
                if previous.alive.sum() < self.config.local_map_min_tracks:
                    continue
                previous.active_from_keyframe = new_from_active @ previous.active_from_keyframe
                candidates.append(previous)
            candidates.sort(key=lambda item: (not item.healthy, -item.alive.sum(), -item.frame_index))
            kept = candidates[: self.config.local_map_keyframes - 1]
        elif not keyframe.healthy:
            # Forced blurry re-anchor: still try to retain one healthy predecessor when pose is known.
            new_from_active = invert_rigid(self.active_from_last)
            for previous in self.keyframes:
                if previous.healthy and previous.alive.sum() >= self.config.local_map_min_tracks:
                    previous.active_from_keyframe = new_from_active @ previous.active_from_keyframe
                    kept = [previous]
                    break
        self.keyframes = [keyframe, *kept]
        self.active_from_last = np.eye(4)
        self.frames_since_keyframe = 0

    def _fallback_motion(self, imu_rotation: np.ndarray | None) -> np.ndarray:
        """Gyro rotation (or damped previous rotation) with damped constant-velocity translation."""
        damping = self.config.fallback_velocity_damping
        motion = np.eye(4)
        if imu_rotation is not None:
            motion[:3, :3] = imu_rotation
        else:
            rvec, _ = cv2.Rodrigues(self.velocity[:3, :3])
            motion[:3, :3] = cv2.Rodrigues(damping * rvec)[0]
        motion[:3, 3] = damping * self.velocity[:3, 3]
        return motion

    def process(
        self,
        left: np.ndarray,
        right: np.ndarray,
        *,
        debug: bool = False,
        imu_rotation: np.ndarray | None = None,
    ) -> tuple[MotionStep, np.ndarray | None]:
        """Estimate T_previous_from_current; imu_rotation is the gyro R_previous_from_current if known."""
        left_gray, right_gray = self.preprocess(left), self.preprocess(right)
        self.frame_index += 1
        if not self.keyframes:
            self._push_keyframe(left_gray, right_gray, keep_local_map=False, frame_index=self.frame_index)
            self.last_frame = left_gray, right_gray
            self.last_healthy_frame = left_gray, right_gray, self.frame_index
            features = self.keyframes[0].features
            step = MotionStep(
                np.eye(4),
                detected_features=features.detected,
                stereo_matches=features.stereo_matches,
                valid_3d_points=len(features.points_3d),
            )
            self._note_step_health(step)
            overlay = None
        else:
            step, overlay = self._estimate_step(left_gray, right_gray, imu_rotation, left if debug else None)
        if self.tracks is not None:
            guide = imu_rotation if imu_rotation is not None else step.relative_transform[:3, :3]
            raw_left = left if left.ndim == 2 else cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(raw_left, cv2.CV_32F).var())
            self.tracks.update(left_gray, right_gray, step, guide, sharpness)
        return step, overlay

    def _estimate_step(
        self, left_gray: np.ndarray, right_gray: np.ndarray, imu_rotation: np.ndarray | None, image: np.ndarray | None
    ) -> tuple[MotionStep, np.ndarray | None]:
        step, overlay = self._track_local_map(left_gray, right_gray, imu_rotation, image)

        if not step.trust_vo and self.keyframes[0].age > 0 and self.last_frame is not None:
            # Re-anchor on the previous frame (v1), but keep healthy older keyframes in the local map.
            previous_healthy = (
                self.last_healthy_frame is not None and self.last_healthy_frame[2] == self.frame_index - 1
            )
            self._push_keyframe(
                *self.last_frame,
                keep_local_map=True,
                frame_index=self.frame_index - 1,
                healthy=previous_healthy,
            )
            step, overlay = self._track_local_map(left_gray, right_gray, imu_rotation, image)

        self.frames_since_keyframe += 1
        if step.trust_vo:
            self.fail_streak = 0
            self.velocity = step.relative_transform
            if self._needs_new_keyframe():
                healthy = self._is_healthy_candidate(step)
                # Avoid promoting motion-blur frames while a healthier keyframe can still track.
                if healthy or self._tracking_lost(step):
                    self._push_keyframe(
                        left_gray, right_gray, keep_local_map=True, frame_index=self.frame_index, healthy=healthy
                    )
        else:
            self.fail_streak += 1
            step.relative_transform = self._fallback_motion(imu_rotation)
            self.velocity = step.relative_transform
            self._push_keyframe(
                left_gray, right_gray, keep_local_map=True, frame_index=self.frame_index, healthy=False
            )

        self._note_step_health(step)
        self.last_frame = left_gray, right_gray
        if step.trust_vo and step.inlier_ratio >= self.config.keyframe_min_inlier_ratio:
            self.last_healthy_frame = left_gray, right_gray, self.frame_index
        return step, overlay

