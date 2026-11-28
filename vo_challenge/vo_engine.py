from dataclasses import dataclass
from math import ceil, floor, hypot

import cv2
import numpy as np

from config import StereoVOConfig
from data_loader import Calibration


@dataclass
class StereoFeatures:
    gray: np.ndarray
    pixels: np.ndarray
    points_3d: np.ndarray
    detected: int
    stereo_matches: int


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


class StereoVO:
    def __init__(self, calibration: Calibration, config: StereoVOConfig):
        self.config = config
        self.K = calibration.camera_matrix
        self.focal_baseline = self.K[0, 0] * calibration.baseline_m
        self.min_disparity = self.focal_baseline / config.max_depth_m
        self.max_disparity = self.focal_baseline / config.min_depth_m
        self.min_search_disparity = floor(self.min_disparity)
        self.max_search_disparity = ceil(self.max_disparity)
        self.previous: StereoFeatures | None = None
        self.lk_params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        }

    def detect(self, gray: np.ndarray) -> np.ndarray:
        """Pick a fixed number of strong corners per grid cell."""
        h, w = gray.shape
        xs = np.linspace(0, w, self.config.grid_columns + 1, dtype=int)
        ys = np.linspace(0, h, self.config.grid_rows + 1, dtype=int)
        points = []
        for top, bottom in zip(ys[:-1], ys[1:]):
            for left, right in zip(xs[:-1], xs[1:]):
                corners = cv2.goodFeaturesToTrack(
                    gray[top:bottom, left:right],
                    maxCorners=self.config.corners_per_cell,
                    qualityLevel=0.01,
                    minDistance=8,
                    blockSize=5,
                )
                if corners is not None:
                    points.append(corners.reshape(-1, 2) + np.array([left, top], dtype=np.float32))
        return np.concatenate(points) if points else np.empty((0, 2), dtype=np.float32)

    def _match_stereo_patch(
        self, source: np.ndarray, target: np.ndarray, x: int, y: int, *, search_left: bool
    ) -> tuple[float, int] | None:
        radius = self.config.stereo_patch_radius
        tolerance = self.config.stereo_row_tolerance
        h, w = source.shape
        if not (radius <= x < w - radius and radius + tolerance <= y < h - radius - tolerance):
            return None

        # The right pixel is left of the left pixel. The reverse search goes right.
        if search_left:
            low, high = x - self.max_search_disparity, x - self.min_search_disparity
        else:
            low, high = x + self.min_search_disparity, x + self.max_search_disparity
        x_min, x_max = max(radius, low), min(w - radius - 1, high)
        if x_min >= x_max:
            return None

        patch = source[y - radius:y + radius + 1, x - radius:x + radius + 1]
        if patch.std() < 6:
            return None
        search_y = y - tolerance
        search = target[
            search_y - radius:y + tolerance + radius + 1,
            x_min - radius:x_max + radius + 1,
        ]
        scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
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
        return x_min + col + shift, search_y + row

    def _stereo_features(self, left: np.ndarray, right: np.ndarray) -> StereoFeatures:
        corners = self.detect(left)
        pixels, disparities = [], []
        for corner in corners:
            x, y = map(int, corner)
            match = self._match_stereo_patch(left, right, x, y, search_left=True)
            if match is None:
                continue
            right_x, right_y = match
            if self.config.stereo_cross_check:
                # A patch must be centered on a whole pixel for the reverse search.
                returned = self._match_stereo_patch(
                    right, left, round(right_x), right_y, search_left=False
                )
                if (
                    returned is None
                    or hypot(returned[0] - x, returned[1] - y) > self.config.stereo_round_trip_error_px
                ):
                    continue
            pixels.append(corner)
            disparities.append(x - right_x)

        pixels = np.asarray(pixels, dtype=np.float32).reshape(-1, 2)
        disparities = np.asarray(disparities, dtype=np.float64)
        valid = (disparities >= self.min_disparity) & (disparities <= self.max_disparity)
        valid_pixels = pixels[valid]
        z = self.focal_baseline / disparities[valid]
        # Unproject the left pixel along its ray to the depth derived from stereo.
        x = (valid_pixels[:, 0] - self.K[0, 2]) * z / self.K[0, 0]
        y = (valid_pixels[:, 1] - self.K[1, 2]) * z / self.K[1, 1]
        points = np.column_stack((x, y, z))
        return StereoFeatures(left, valid_pixels, points, len(corners), len(pixels))

    def _track(self, previous: StereoFeatures, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        source = previous.pixels
        if len(source) == 0:
            return source, previous.points_3d, source
        target, status, _ = cv2.calcOpticalFlowPyrLK(previous.gray, gray, source, None, **self.lk_params)
        if target is None or status is None:
            return source[:0], previous.points_3d[:0], source[:0]
        h, w = gray.shape
        valid = (
            (status.ravel() == 1)
            & (target[:, 0] >= 0) & (target[:, 0] < w)
            & (target[:, 1] >= 0) & (target[:, 1] < h)
        )
        start, current, points = source[valid], target[valid], previous.points_3d[valid]
        if len(start) == 0:
            return start, points, current

        # A reliable track should come back to the original pixel in the reverse direction.
        back, status, _ = cv2.calcOpticalFlowPyrLK(gray, previous.gray, current, None, **self.lk_params)
        if back is None or status is None:
            return start[:0], points[:0], current[:0]
        consistent = (
            (status.ravel() == 1)
            & (np.linalg.norm(back - start, axis=1) <= self.config.max_forward_backward_error_px)
        )
        return start[consistent], points[consistent], current[consistent]

    def estimate_motion(self, points: np.ndarray, pixels: np.ndarray, step: MotionStep) -> np.ndarray:
        """Fit metric motion and return the indices of RANSAC inliers for debugging."""
        step.tracked_features = len(pixels)
        if step.tracked_features < self.config.min_inliers:
            step.tracking_status = "LOW_TRACKS"
            return np.empty(0, dtype=int)

        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                points, pixels, self.K, None,
                iterationsCount=100,
                reprojectionError=self.config.ransac_threshold_px,
                confidence=0.999,
                flags=cv2.SOLVEPNP_EPNP,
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

        # PnP maps previous-camera 3D points into the current camera.
        step.relative_transform = invert_rigid(transform)
        step.trust_vo = True
        step.tracking_status = "TRACKING"
        return inliers

    def process(self, left: np.ndarray, right: np.ndarray, *, debug: bool = False) -> tuple[MotionStep, np.ndarray | None]:
        left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        current = self._stereo_features(left_gray, right_gray)
        reference = self.previous if self.previous is not None else current
        step = MotionStep(
            np.eye(4),
            detected_features=reference.detected,
            stereo_matches=reference.stereo_matches,
            valid_3d_points=len(reference.points_3d),
        )
        started = self.previous is not None
        self.previous = current  # A failed step still refreshes the reference for the next pair.
        if not started:
            return step, None

        source, points, target = self._track(reference, left_gray)
        inliers = self.estimate_motion(points, target, step)
        overlay = None
        if debug and step.trust_vo:
            overlay = left.copy()
            for index in inliers:
                start = tuple(np.rint(source[index]).astype(int))
                end = tuple(np.rint(target[index]).astype(int))
                cv2.line(overlay, start, end, (0, 190, 255), 1, cv2.LINE_AA)
                cv2.circle(overlay, end, 2, (0, 255, 0), -1)
            cv2.putText(
                overlay, f"PnP inliers: {step.inliers}/{step.tracked_features}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )
        return step, overlay
