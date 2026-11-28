import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from config import StereoVOConfig
from data_loader import Calibration
from evaluation import evaluate
from vo_engine import MotionStep, StereoVO, invert_rigid


class StereoGeometryTest(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[370.0, 0, 320], [0, 370.0, 240], [0, 0, 1]])
        self.calibration = Calibration(self.K, 640, 480, 30, 0.05, np.eye(4))
        self.vo = StereoVO(self.calibration, StereoVOConfig())
        rng = np.random.default_rng(12)
        self.points = rng.uniform([-0.5, -0.3, 0.8], [0.5, 0.3, 3.0], size=(100, 3))

    def recover_step(self, expected):
        current_from_previous = np.linalg.inv(expected)
        rvec, _ = cv2.Rodrigues(current_from_previous[:3, :3])
        pixels, _ = cv2.projectPoints(self.points, rvec, current_from_previous[:3, 3], self.K, None)
        pixels = pixels.reshape(-1, 2)
        pixels[::7] += [52, -39]  # Deliberately wrong tracks.
        step = MotionStep(np.eye(4))
        self.vo.estimate_motion(self.points, pixels, step)
        self.assertTrue(step.trust_vo, step)
        self.assertLess(step.inliers, len(pixels))
        self.assertGreater(step.inliers, 75)
        np.testing.assert_allclose(step.relative_transform, expected, atol=1e-5)
        return step.relative_transform

    def test_metric_translation_and_pnp_direction(self):
        relative = np.eye(4)
        relative[0, 3] = 0.05
        self.recover_step(relative)

    def test_rotation_inversion_and_pose_chaining(self):
        rotation = np.eye(4)
        rotation[:3, :3] = Rotation.from_euler("z", 30.0, degrees=True).as_matrix()
        forward = np.eye(4)
        forward[0, 3] = 0.05
        chained = self.recover_step(rotation) @ self.recover_step(forward)
        np.testing.assert_allclose(chained[:3, :3], rotation[:3, :3], atol=1e-5)
        np.testing.assert_allclose(chained[:3, 3], [0.05 * np.sqrt(3) / 2, 0.025, 0], atol=1e-5)
        np.testing.assert_allclose(invert_rigid(chained) @ chained, np.eye(4), atol=1e-12)

    def test_rectified_disparity_produces_metric_depth(self):
        rng = np.random.default_rng(7)
        left = rng.integers(0, 256, size=(480, 640), dtype=np.uint8)
        right = np.zeros_like(left)
        right[:, :-20] = left[:, 20:]
        for cross_check in (False, True):
            with self.subTest(cross_check=cross_check):
                vo = StereoVO(self.calibration, StereoVOConfig(stereo_cross_check=cross_check))
                stereo = vo._stereo_features(left, right)
                self.assertGreater(len(stereo.points_3d), 100)
                self.assertAlmostEqual(np.median(stereo.points_3d[:, 2]), 370 * 0.05 / 20, places=3)

    def test_stereo_cross_check_rejects_a_match_that_returns_to_a_different_corner(self):
        rng = np.random.default_rng(20)
        left = np.zeros((480, 640), dtype=np.uint8)
        right = np.zeros_like(left)
        exact = rng.integers(0, 256, size=(11, 11), dtype=np.uint8)
        similar = np.clip(exact + rng.normal(0, 39, exact.shape), 0, 255).astype(np.uint8)
        left[235:246, 315:326] = similar  # Detected corner at x=320.
        left[235:246, 339:350] = exact   # The reverse search prefers x=344.
        right[235:246, 295:306] = exact
        corner = np.array([[320, 240]], dtype=np.float32)

        with patch.object(self.vo, "detect", return_value=corner):
            self.assertEqual(self.vo._stereo_features(left, right).stereo_matches, 1)

        checked = StereoVO(self.calibration, StereoVOConfig(stereo_cross_check=True))
        returned = checked._match_stereo_patch(right, left, 300, 240, search_left=False)
        self.assertIsNotNone(returned)
        self.assertAlmostEqual(returned[0], 344, delta=0.5)
        with patch.object(checked, "detect", return_value=corner):
            self.assertEqual(checked._stereo_features(left, right).stereo_matches, 0)

    def test_blank_images_keep_pose_and_flag_untrusted_step(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        initial, _ = self.vo.process(blank, blank)
        step, _ = self.vo.process(blank, blank)
        self.assertEqual(initial.tracking_status, "INIT")
        self.assertEqual(step.tracking_status, "LOW_TRACKS")
        self.assertFalse(initial.trust_vo)
        self.assertFalse(step.trust_vo)
        np.testing.assert_array_equal(step.relative_transform, np.eye(4))


class RigidEvaluationTest(unittest.TestCase):
    def test_rigid_alignment_removes_rotation_and_translation_but_keeps_scale_error(self):
        estimated = np.tile(np.eye(4), (4, 1, 1))
        estimated[:, :3, 3] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
        alignment = Rotation.from_euler("zyx", [20, 40, 15], degrees=True)
        aligned = alignment.apply(estimated[:, :3, 3])
        offset = [10, 4, -2]
        quaternions = np.tile(alignment.as_quat(), (4, 1))
        exact = evaluate(estimated, np.column_stack((aligned + offset, quaternions)))
        wrong_scale = evaluate(estimated, np.column_stack((2 * aligned + offset, quaternions)))
        self.assertAlmostEqual(exact["position_rmse_m"], 0)
        self.assertAlmostEqual(exact["orientation_mean_deg"], 0)
        self.assertGreater(wrong_scale["position_rmse_m"], 0.5)


if __name__ == "__main__":
    unittest.main()
