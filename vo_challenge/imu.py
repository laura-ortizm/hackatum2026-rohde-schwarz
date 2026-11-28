import cv2
import numpy as np


class GyroIntegrator:
    """Integrate gyroscope rates into relative left-camera rotations between frame times."""

    def __init__(self, imu: np.ndarray, imu_to_left_camera: np.ndarray, max_gap_ms: float = 50.0):
        self.times = imu[:, 0]
        # Rates are measured in the IMU frame in deg/s; the extrinsic rotates them into the left camera.
        self.rates = np.radians(imu[:, 4:7]) @ imu_to_left_camera[:3, :3].T
        self.max_gap_ms = max_gap_ms

    def relative_rotation(self, start_ms: float, end_ms: float) -> np.ndarray | None:
        """Return R_start_from_end, the camera at end_ms expressed in the camera at start_ms."""
        times = self.times
        if end_ms <= start_ms or start_ms < times[0] - self.max_gap_ms or end_ms > times[-1] + self.max_gap_ms:
            return None
        inner = times[(times > start_ms) & (times < end_ms)]
        knots = np.concatenate(([start_ms], inner, [end_ms]))
        if np.max(np.diff(np.clip(knots, times[0], times[-1])), initial=0.0) > self.max_gap_ms:
            return None
        # np.interp holds the boundary sample when the stream ends slightly before the video.
        rates = np.column_stack([np.interp(knots, times, self.rates[:, axis]) for axis in range(3)])
        rotation = np.eye(3)
        for index, dt_ms in enumerate(np.diff(knots)):
            mean_rate = 0.5 * (rates[index] + rates[index + 1])
            increment, _ = cv2.Rodrigues(mean_rate * (dt_ms / 1000.0))
            rotation = rotation @ increment
        return rotation
