import numpy as np
from scipy.spatial.transform import Rotation


def align_positions(estimated: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Find the rotation and translation that best align paired positions in meters."""
    estimated_center = estimated.mean(axis=0)
    reference_center = reference.mean(axis=0)
    covariance = (estimated - estimated_center).T @ (reference - reference_center)
    u, _, vt = np.linalg.svd(covariance)
    v = vt.T
    rotation = v @ u.T
    if np.linalg.det(rotation) < 0:
        # The position fit must be a proper rotation, so exclude a mirror reflection.
        v[:, -1] *= -1
        rotation = v @ u.T
    translation = reference_center - rotation @ estimated_center
    return rotation, translation, int(np.linalg.matrix_rank(covariance))


def evaluate(poses: np.ndarray, ground_truth: np.ndarray) -> dict:
    estimated = poses[:, :3, 3]
    reference = ground_truth[:, :3]
    rotation, translation, rank = align_positions(estimated, reference)
    aligned = estimated @ rotation.T + translation
    position_errors = np.linalg.norm(aligned - reference, axis=1)

    # A point or a line cannot establish a unique alignment rotation.
    angular_mean = angular_median = None
    if rank >= 2:
        aligned_orientation = Rotation.from_matrix(rotation @ poses[:, :3, :3])
        reference_orientation = Rotation.from_quat(ground_truth[:, 3:])
        angular_errors = np.degrees((reference_orientation.inv() * aligned_orientation).magnitude())
        angular_mean = float(np.mean(angular_errors))
        angular_median = float(np.median(angular_errors))
    return {
        "alignment": "rigid_no_scale",
        "alignment_rank": rank,
        "position_rmse_m": float(np.sqrt(np.mean(position_errors**2))),
        "position_mean_m": float(np.mean(position_errors)),
        "position_median_m": float(np.median(position_errors)),
        "orientation_mean_deg": angular_mean,
        "orientation_median_deg": angular_median,
    }
