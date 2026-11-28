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
    age: int = 0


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Jointly refine T_current_from_keyframe and per-point inverse depths with Levenberg–Marquardt.

    Each point is anchored on the left pixel of the keyframe that observed it, so in the reference
    keyframe X = rays / rho + anchor_offsets, where rays are the anchor's unit-Z rays rotated into the
    reference and anchor_offsets is the anchor origin (zero for points of the reference itself).
    Residuals in pixels are the anchor disparity, the current left pixel, and the current right column
    where available (NaN otherwise). Distant points have small, weakly constrained inverse depths, so
    they mostly inform rotation.
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    fb = fx * baseline_m
    has_right = np.isfinite(current_right_u)
    right_obs = np.where(has_right, current_right_u, 0.0)
    offsets = np.zeros_like(rays) if anchor_offsets is None else anchor_offsets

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

    def robust_cost(res):
        a = np.abs(res)
        return float(np.sum(np.where(a <= huber_px, 0.5 * a**2, huber_px * a - 0.5 * huber_px**2)))

    R, t, rho = rotation.copy(), translation.copy(), inverse_depths.copy()
    h, res = residuals(R, t, rho)
    if np.any(h[:, 2] <= 0):
        return R, t, rho
    cost = robust_cost(res)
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
                cost_new = robust_cost(res_new)
                if cost_new < cost:
                    R, t, rho, h, res, cost = R_new, t_new, rho_new, h_new, res_new, cost_new
                    damping = max(damping / 3.0, 1e-7)
                    improved = True
                    break
            damping *= 4.0
        if not improved or np.linalg.norm(delta) < 1e-9:
            break
    return R, t, rho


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
        self.velocity = np.eye(4)
        self.lk_params = {
            "winSize": (config.lk_window, config.lk_window),
            "maxLevel": config.lk_levels,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        }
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
        corners = np.concatenate(points).astype(np.float32)
        if self.config.corner_subpix_window > 0:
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
        columns = np.full(len(column), np.nan)
        columns[ok] = column[ok]
        result[inside] = columns
        return result

    def _stereo_features(self, left: np.ndarray, right: np.ndarray) -> StereoFeatures:
        corners = self.detect(left)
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
        valid_pixels, valid_disparities = pixels[valid], disparities[valid]
        z = self.focal_baseline / valid_disparities
        # Unproject the left pixel along its ray to the depth derived from stereo.
        x = (valid_pixels[:, 0] - self.K[0, 2]) * z / self.K[0, 0]
        y = (valid_pixels[:, 1] - self.K[1, 2]) * z / self.K[1, 1]
        points = np.column_stack((x, y, z))
        return StereoFeatures(left, valid_pixels, points, len(corners), stereo_matches, valid_disparities)

    def _make_keyframe(self, left: np.ndarray, right: np.ndarray) -> Keyframe:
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
        )

    def _predict(self, pixels: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """Map last-frame pixels through the pure-rotation homography K R^T K^-1 (R = R_last_from_current)."""
        homography = self.K @ rotation.T @ self.K_inv
        projected = np.column_stack((pixels, np.ones(len(pixels)))) @ homography.T
        return (projected[:, :2] / projected[:, 2:]).astype(np.float32)

    def _track(
        self, source_gray: np.ndarray, gray: np.ndarray, source: np.ndarray, guess: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Track source pixels into gray; return a validity mask and the tracked pixels."""
        empty = np.zeros(len(source), dtype=bool)
        if len(source) == 0:
            return empty, source
        source = np.ascontiguousarray(source, dtype=np.float32)
        if guess is None:
            target, status, _ = cv2.calcOpticalFlowPyrLK(source_gray, gray, source, None, **self.lk_params)
        else:
            target, status, _ = cv2.calcOpticalFlowPyrLK(
                source_gray, gray, source, np.ascontiguousarray(guess, dtype=np.float32).copy(),
                None, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk_params,
            )
        if target is None or status is None:
            return empty, source
        h, w = gray.shape
        valid = (
            (status.ravel() == 1)
            & (target[:, 0] >= 0) & (target[:, 0] < w)
            & (target[:, 1] >= 0) & (target[:, 1] < h)
        )
        if not valid.any():
            return valid, target

        # A reliable track should come back to the original pixel in the reverse direction.
        back, status, _ = cv2.calcOpticalFlowPyrLK(
            gray, source_gray, target[valid], source[valid].copy(), None,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk_params,
        )
        if back is None or status is None:
            return empty, target
        consistent = (
            (status.ravel() == 1)
            & (np.linalg.norm(back - source[valid], axis=1) <= self.config.max_forward_backward_error_px)
        )
        valid[np.flatnonzero(valid)[~consistent]] = False
        return valid, target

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

    def _refine_with_stereo(
        self, tracks: LocalMapTracks, left: np.ndarray, right: np.ndarray, step: MotionStep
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
        R_new, t_new, rho_new = refine_two_view_stereo(
            self.K, self.baseline_m, R, t, rays, rho, tracks.disparities,
            tracks.pixels.astype(np.float64), right_u,
            anchor_offsets=offsets,
            iterations=self.config.refinement_iterations,
            huber_px=self.config.refinement_huber_px,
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
        rotation = imu_rotation if imu_rotation is not None else self.velocity[:3, :3]
        parts = []
        for slot, keyframe in enumerate(self.keyframes):
            indices = np.flatnonzero(keyframe.alive)
            guess = self._predict(keyframe.last_pixels[indices], rotation) if self.config.use_imu_guidance else None
            valid, target = self._track(keyframe.features.gray, left, keyframe.features.pixels[indices], guess)
            indices = indices[valid]
            transform = keyframe.active_from_keyframe
            parts.append((
                np.full(len(indices), slot), indices, target[valid],
                keyframe.rays[indices] @ transform[:3, :3].T,
                np.tile(transform[:3, 3], (len(indices), 1)),
                keyframe.inverse_depths[indices], keyframe.features.disparities[indices],
            ))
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
        if self.config.stereo_refinement and self.config.use_stereo_lm_refine:
            subset = tracks.subset(inliers)
            kept = self._refine_with_stereo(subset, left, right, step)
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

    def _push_keyframe(self, left: np.ndarray, right: np.ndarray, keep_local_map: bool) -> None:
        """Make the given frame the active keyframe; older keyframes stay while they still have tracks."""
        keyframe = self._make_keyframe(left, right)
        kept = []
        if keep_local_map:
            # The new keyframe is the last processed frame, so active_from_last is active_from_new.
            new_from_active = invert_rigid(self.active_from_last)
            for previous in self.keyframes[: self.config.local_map_keyframes - 1]:
                if previous.alive.sum() >= self.config.local_map_min_tracks:
                    previous.active_from_keyframe = new_from_active @ previous.active_from_keyframe
                    kept.append(previous)
        self.keyframes = [keyframe, *kept]
        self.active_from_last = np.eye(4)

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
        if not self.keyframes:
            self._push_keyframe(left_gray, right_gray, keep_local_map=False)
            self.last_frame = left_gray, right_gray
            features = self.keyframes[0].features
            step = MotionStep(
                np.eye(4),
                detected_features=features.detected,
                stereo_matches=features.stereo_matches,
                valid_3d_points=len(features.points_3d),
            )
            return step, None

        image = left if debug else None
        step, overlay = self._track_local_map(left_gray, right_gray, imu_rotation, image)
        if not step.trust_vo and self.keyframes[0].age > 0:
            # Re-anchor on the previous frame, which overlaps the current view the most, and retry.
            self._push_keyframe(*self.last_frame, keep_local_map=False)
            step, overlay = self._track_local_map(left_gray, right_gray, imu_rotation, image)

        if step.trust_vo:
            self.velocity = step.relative_transform
            if self._needs_new_keyframe():
                self._push_keyframe(left_gray, right_gray, keep_local_map=True)
        else:
            step.relative_transform = self._fallback_motion(imu_rotation)
            self.velocity = step.relative_transform
            self._push_keyframe(left_gray, right_gray, keep_local_map=False)
        self.last_frame = left_gray, right_gray
        return step, overlay

