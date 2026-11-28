import numpy as np


class KalmanFilter3D:
    """
    Constant-velocity 3D Kalman Filter.
    State vector x = [x, y, z, vx, vy, vz]
    """

    def init(self, process_noise: float = 0.5, meas_noise: float = 0.2):
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self.H_pos = np.hstack([np.eye(3), np.zeros((3, 3))])  # Observes [x, y, z]
        self.H_vel = np.hstack([np.zeros((3, 3)), np.eye(3)])  # Observes [vx, vy, vz]
        self.q = process_noise
        self.R_pos = np.eye(3, dtype=np.float64) * (meas_noise  2)
        self.initialized = False

    def predict(self, dt: float) -> np.ndarray:
        """Step 1: Physics guess based on previous position + velocity."""
        if not self.initialized:
            return self.x[:3].copy()

        F = np.eye(6, dtype=np.float64)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        Q = np.eye(6, dtype=np.float64) * (self.q * dt)

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x[:3].copy()

    def update_position(self, pos_xyz: np.ndarray, trust_vo: bool = True) -> np.ndarray:
        """Step 2: Blend VO position with physics guess."""
        if not self.initialized:
            self.x[:3] = pos_xyz
            self.initialized = True
            return self.x[:3].copy()

        # If VO failed/blurred on this frame, inflate measurement noise 25x so KF coasts smoothly
        R = self.R_pos if trust_vo else self.R_pos * 25.0
        self._kalman_update(pos_xyz, self.H_pos, R)
        return self.x[:3].copy()

    def update_velocity(self, vel_xyz: np.ndarray, vel_noise: float = 0.15) -> np.ndarray:
        """Optional hook: fuse external velocity from Radar or IMU directly."""
        if self.initialized:
            R_vel = np.eye(3, dtype=np.float64) * (vel_noise  2)
            self._kalman_update(vel_xyz, self.H_vel, R_vel)
        return self.x[:3].copy()

    def _kalman_update(self, z: np.ndarray, H: np.ndarray, R: np.ndarray):
        y = z - (H @ self.x)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y

        # Numerically stable covariance update (Joseph form)
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T