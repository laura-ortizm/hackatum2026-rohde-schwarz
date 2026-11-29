import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from config import StereoVOConfig
from data_loader import Calibration
from evaluation import evaluate
from imu import GyroIntegrator
from vo_engine import MotionStep, StereoVO, invert_rigid, refine_two_view_stereo


class StereoGeometryTest(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[370.0, 0, 320], [0, 370.0, 240], [0, 0, 1]])
        calibration = Calibration(self.K, 640, 480, 30, 0.05, np.eye(4))
        self.vo = StereoVO(calibration, StereoVOConfig())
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
        stereo = self.vo._stereo_features(left, right)
        self.assertGreater(len(stereo.points_3d), 100)
        self.assertAlmostEqual(np.median(stereo.points_3d[:, 2]), 370 * 0.05 / 20, places=3)

    def test_blank_images_keep_pose_and_flag_untrusted_step(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        initial, _ = self.vo.process(blank, blank)
        step, _ = self.vo.process(blank, blank)
        self.assertEqual(initial.tracking_status, "INIT")
        self.assertEqual(step.tracking_status, "LOW_TRACKS")
        self.assertFalse(initial.trust_vo)
        self.assertFalse(step.trust_vo)
        np.testing.assert_array_equal(step.relative_transform, np.eye(4))

    def test_fractional_disparity_is_recovered_to_subpixel_accuracy(self):
        rng = np.random.default_rng(3)
        noise = rng.normal(size=(480, 640)).astype(np.float32)
        texture = cv2.GaussianBlur(noise, (0, 0), 1.5)
        left = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        disparity = 17.4
        shift = np.float32([[1, 0, disparity], [0, 1, 0]])
        right = cv2.warpAffine(left, shift, (640, 480), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        stereo = self.vo._stereo_features(left, right)
        self.assertGreater(len(stereo.disparities), 100)
        self.assertAlmostEqual(np.median(stereo.disparities), disparity, delta=0.03)

    def test_rotation_homography_predicts_pixels_after_pure_rotation(self):
        rotation = Rotation.from_euler("xyz", [1.5, -2.0, 3.0], degrees=True).as_matrix()
        previous = self.points
        current = previous @ rotation  # X_current = R^T X_previous with R = R_previous_from_current.
        to_pixels = lambda points: (points @ self.K.T)[:, :2] / points[:, 2:]
        predicted = self.vo._predict(to_pixels(previous), rotation)
        np.testing.assert_allclose(predicted, to_pixels(current), atol=1e-3)

    def test_failed_step_propagates_gyro_rotation(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        gyro_rotation = Rotation.from_euler("y", 2.0, degrees=True).as_matrix()
        self.vo.process(blank, blank)
        step, _ = self.vo.process(blank, blank, imu_rotation=gyro_rotation)
        self.assertFalse(step.trust_vo)
        np.testing.assert_allclose(step.relative_transform[:3, :3], gyro_rotation)
        np.testing.assert_allclose(step.relative_transform[:3, 3], 0)

    def test_two_view_stereo_refinement_recovers_pose_and_depth(self):
        fx, baseline = self.K[0, 0], 0.05
        truth = np.eye(4)
        truth[:3, :3] = Rotation.from_euler("xyz", [0.8, -1.2, 0.5], degrees=True).as_matrix()
        truth[:3, 3] = [0.02, -0.01, 0.03]
        current = self.points @ truth[:3, :3].T + truth[:3, 3]
        rays = self.points / self.points[:, 2:]
        project = lambda points: (points @ self.K.T)[:, :2] / points[:, 2:]
        left = project(current)
        right_u = left[:, 0] - fx * baseline / current[:, 2]
        keyframe_disparity = fx * baseline / self.points[:, 2]
        right_u[::4] = np.nan  # Missing right observations are allowed.

        start_rotation = Rotation.from_euler("x", 0.5, degrees=True).as_matrix() @ truth[:3, :3]
        start_depths = 1.0 / (self.points[:, 2] * 1.05)
        R, t, rho = refine_two_view_stereo(
            self.K, baseline, start_rotation, truth[:3, 3] + 0.005, rays, start_depths,
            keyframe_disparity, left, right_u, iterations=30,
        )
        np.testing.assert_allclose(R, truth[:3, :3], atol=1e-6)
        np.testing.assert_allclose(t, truth[:3, 3], atol=1e-6)
        np.testing.assert_allclose(rho, 1.0 / self.points[:, 2], rtol=1e-5)

    def test_refinement_accepts_points_anchored_in_an_older_keyframe(self):
        fx, baseline = self.K[0, 0], 0.05
        active_from_older = np.eye(4)
        active_from_older[:3, :3] = Rotation.from_euler("y", 4.0, degrees=True).as_matrix()
        active_from_older[:3, 3] = [-0.03, 0.01, -0.02]
        truth = np.eye(4)
        truth[:3, :3] = Rotation.from_euler("z", 1.0, degrees=True).as_matrix()
        truth[:3, 3] = [0.01, 0.0, 0.02]

        older = self.points[::2]  # Coordinates in the older keyframe.
        active = self.points[1::2]
        older_in_active = older @ active_from_older[:3, :3].T + active_from_older[:3, 3]
        rays = np.vstack((older / older[:, 2:] @ active_from_older[:3, :3].T, active / active[:, 2:]))
        offsets = np.vstack((np.tile(active_from_older[:3, 3], (len(older), 1)), np.zeros((len(active), 3))))
        anchor_depths = np.concatenate((older[:, 2], active[:, 2]))
        current = np.vstack((older_in_active, active)) @ truth[:3, :3].T + truth[:3, 3]
        left = (current @ self.K.T)[:, :2] / current[:, 2:]
        R, t, rho = refine_two_view_stereo(
            self.K, baseline, np.eye(3), np.zeros(3), rays, 1.0 / (anchor_depths * 0.97),
            fx * baseline / anchor_depths, left, left[:, 0] - fx * baseline / current[:, 2],
            anchor_offsets=offsets, iterations=30,
        )
        np.testing.assert_allclose(R, truth[:3, :3], atol=1e-6)
        np.testing.assert_allclose(t, truth[:3, 3], atol=1e-6)
        np.testing.assert_allclose(rho, 1.0 / anchor_depths, rtol=1e-5)


class PersistentTrackExportTest(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[370.0, 0, 320], [0, 370.0, 240], [0, 0, 1]])
        calibration = Calibration(self.K, 640, 480, 30, 0.05, np.eye(4))
        self.vo = StereoVO(calibration, StereoVOConfig(export_tracks=True, track_cell_quota=4))

    def _stereo_pair(self, seed: int, disparity: float = 18.0, shift: float = 0.0):
        rng = np.random.default_rng(seed)
        noise = rng.normal(size=(480, 640)).astype(np.float32)
        texture = cv2.GaussianBlur(noise, (0, 0), 1.2)
        left = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        matrix = np.float32([[1, 0, disparity], [0, 1, 0]])
        right = cv2.warpAffine(left, matrix, (640, 480), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        if shift:
            left = np.roll(left, int(round(shift)), axis=1)
            right = np.roll(right, int(round(shift)), axis=1)
        return left, right

    def test_persistent_ids_survive_across_frames_and_export_ba_obs(self):
        left0, right0 = self._stereo_pair(3)
        left1, right1 = self._stereo_pair(3, shift=2)
        left2, right2 = self._stereo_pair(3, shift=4)
        self.vo.process(left0, right0)
        self.vo.process(left1, right1)
        self.vo.process(left2, right2)
        obs = self.vo.tracks.observations()
        self.assertGreater(len(obs), 0)
        self.assertEqual(obs.shape[1], 5)
        lengths = np.bincount(obs[:, 1].astype(np.int64))
        self.assertGreaterEqual(lengths.max(), 2)
        self.assertTrue(np.all(lengths[lengths > 0] >= 2))
        # Same point_id must keep a single identity across frames.
        for point_id in np.unique(obs[:, 1].astype(np.int32))[:8]:
            rows = obs[obs[:, 1] == point_id]
            self.assertGreaterEqual(len(rows), 2)
            self.assertEqual(len(np.unique(rows[:, 0])), len(rows))

    def test_tracks_npz_layout_matches_synth_ba_contract(self):
        left, right = self._stereo_pair(5)
        self.vo.process(left, right)
        self.vo.process(*self._stereo_pair(5, shift=1))
        obs = self.vo.tracks.observations()
        self.assertTrue(np.issubdtype(obs.dtype, np.floating))
        self.assertTrue(np.all(np.isfinite(obs[:, :4])))
        # u_right may be NaN for individual frames; finite ones are left of u_left (positive disparity).
        finite = np.isfinite(obs[:, 4])
        self.assertTrue(finite.any())
        self.assertTrue(np.all(obs[finite, 2] > obs[finite, 4]))
        keyframes = self.vo.keyframe_indices
        self.assertGreaterEqual(len(keyframes), 1)
        self.assertEqual(keyframes.dtype, np.int32)

    def test_reidentify_reuses_point_id_when_patch_and_disparity_agree(self):
        left, right = self._stereo_pair(11, disparity=18.0)
        tracks = self.vo.tracks
        tracks.frames = 5
        tracks.world_from_current = np.eye(4)
        u, v = 320.0, 240.0
        patch = tracks._extract_patch(left, u, v)
        self.assertIsNotNone(patch)
        depth = self.vo.focal_baseline / 18.0
        x = (u - self.vo.K[0, 2]) * depth / self.vo.K[0, 0]
        y = (v - self.vo.K[1, 2]) * depth / self.vo.K[1, 1]
        tracks.bank_ids = np.array([42], dtype=np.int32)
        tracks.bank_points = np.array([[x, y, depth]])
        tracks.bank_patches = patch[None, :, :]
        tracks.bank_weights = np.array([3.0])
        tracks.bank_seen = np.array([4], dtype=np.int32)
        right_u = tracks._reidentify(left, right, fast=False, right_u=np.empty(0))
        self.assertEqual(tracks.ids.tolist(), [42])
        self.assertLess(np.linalg.norm(tracks.pixels[0] - [u, v]), 1.5)
        self.assertEqual(len(right_u), 1)
        self.assertTrue(np.isfinite(right_u[0]))
        self.assertAlmostEqual(u - float(right_u[0]), 18.0, delta=0.5)
        self.assertEqual(tracks.bank_ids.tolist(), [])

    def test_reidentify_rejects_a_patch_from_somewhere_else(self):
        left, right = self._stereo_pair(11, disparity=18.0)
        tracks = self.vo.tracks
        tracks.frames = 5
        tracks.world_from_current = np.eye(4)
        patch = tracks._extract_patch(left, 80.0, 80.0)
        self.assertIsNotNone(patch)
        depth = self.vo.focal_baseline / 18.0
        u, v = 320.0, 240.0
        x = (u - self.vo.K[0, 2]) * depth / self.vo.K[0, 0]
        y = (v - self.vo.K[1, 2]) * depth / self.vo.K[1, 1]
        tracks.bank_ids = np.array([7], dtype=np.int32)
        tracks.bank_points = np.array([[x, y, depth]])
        tracks.bank_patches = patch[None, :, :]
        tracks.bank_weights = np.array([3.0])
        tracks.bank_seen = np.array([4], dtype=np.int32)
        tracks._reidentify(left, right, fast=False, right_u=np.empty(0))
        self.assertEqual(len(tracks.ids), 0)
        self.assertEqual(tracks.bank_ids.tolist(), [7])

    def test_fast_gyro_and_blur_relax_the_forward_backward_gate(self):
        tracks = self.vo.tracks
        calm = tracks._gates(np.eye(3), np.full((32, 32), 128, np.uint8), sharpness=100.0)
        spin = Rotation.from_euler("y", 2.0, degrees=True).as_matrix()
        fast = tracks._gates(spin, np.full((32, 32), 128, np.uint8), sharpness=100.0)
        self.assertFalse(calm.fast)
        self.assertTrue(fast.fast)
        self.assertGreater(fast.fb, calm.fb)
        self.assertGreater(fast.reproj, calm.reproj)
        tracks._sharpness = [100.0] * 10
        blur = tracks._gates(np.eye(3), np.zeros((32, 32), np.uint8), sharpness=10.0)
        self.assertTrue(blur.fast)

    def test_lost_right_match_keeps_the_point_id_until_stereo_returns(self):
        self.vo.process(*self._stereo_pair(4))
        self.vo.process(*self._stereo_pair(4, shift=2))
        before = set(self.vo.tracks.ids.tolist())
        self.assertGreater(len(before), 0)
        left, _right = self._stereo_pair(4, shift=4)
        self.vo.process(left, np.zeros_like(left))
        mid = set(self.vo.tracks.ids.tolist())
        self.assertTrue(before & mid)
        rows = np.concatenate(self.vo.tracks._chunks)
        gap = rows[rows[:, 0] == 2]
        shared = gap[np.isin(gap[:, 1], list(before))]
        self.assertGreater(len(shared), 0)
        self.assertTrue(np.isnan(shared[:, 4]).all())
        self.vo.process(*self._stereo_pair(4, shift=6))
        self.assertTrue(before & set(self.vo.tracks.ids.tolist()))


class GyroIntegratorTest(unittest.TestCase):
    def test_constant_rate_integrates_into_camera_frame(self):
        times = np.arange(0.0, 101.0, 5.0)
        imu = np.zeros((len(times), 7))
        imu[:, 0] = times
        imu[:, 6] = 30.0  # deg/s about the IMU z axis.
        imu_to_camera = np.eye(4)
        imu_to_camera[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
        rotation = GyroIntegrator(imu, imu_to_camera).relative_rotation(10.0, 43.3)
        expected_axis = imu_to_camera[:3, :3] @ [0, 0, 1]
        expected = Rotation.from_rotvec(np.radians(30.0 * 0.0333) * expected_axis).as_matrix()
        np.testing.assert_allclose(rotation, expected, atol=1e-9)

    def test_interval_outside_imu_coverage_returns_none(self):
        imu = np.zeros((3, 7))
        imu[:, 0] = [0.0, 5.0, 10.0]
        self.assertIsNone(GyroIntegrator(imu, np.eye(4)).relative_rotation(200.0, 233.0))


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
