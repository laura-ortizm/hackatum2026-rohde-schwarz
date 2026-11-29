"""Synchronization and trajectory tests without native ORB-SLAM3 dependencies."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from export_euroc import corrected_imu_ns, cover_imu_endpoint, ms_to_ns
from import_traj import import_trajectory, orb_frame_indices
from run_orbslam3 import run_sequence, validate_trajectory


class ImuClockTests(unittest.TestCase):
    def test_offset_sign_units_and_no_accumulation(self):
        raw = np.array([1000.0, 1005.0, 1010.0, 1015.0])
        camera = ms_to_ns([1004.0, 1011.0])
        for offset in (2.75, -2.75):
            with self.subTest(offset=offset):
                expected = ms_to_ns(raw) - round(offset * 1e6)
                for _ in range(2):
                    np.testing.assert_array_equal(corrected_imu_ns(raw, camera, offset), expected)
                np.testing.assert_array_equal(raw, [1000, 1005, 1010, 1015])

    def test_clock_order_and_coverage(self):
        for raw, camera, message in (
            ([0, 2, 1, 20], [5, 15], "IMU.*increasing"),
            ([0, 20], [15, 5], "camera.*increasing"),
            ([0, 0, 20], [5, 15], "IMU.*increasing"),
            ([5, 20], [5, 15], "insufficient IMU coverage"),
            ([0, 10], [5, 15], "insufficient IMU coverage"),
            ([0, np.nan], [5, 15], "finite"),
        ):
            with self.subTest(raw=raw, camera=camera), self.assertRaisesRegex(ValueError, message):
                corrected_imu_ns(raw, ms_to_ns(camera), 0)

    def test_short_endpoint_hold_adds_one_sample(self):
        camera = ms_to_ns([5, 15])
        imu = corrected_imu_ns([0, 6, 11], camera, 0)
        acc = np.arange(9).reshape(3, 3)
        gyro = -acc
        times, new_acc, new_gyro = cover_imu_endpoint(camera, imu, acc, gyro)
        np.testing.assert_array_equal(times[:-1], imu)
        self.assertEqual(times[-1], camera[-1] + 1)
        np.testing.assert_array_equal(new_acc[-1], acc[-1])
        np.testing.assert_array_equal(new_gyro[-1], gyro[-1])
        self.assertIs(cover_imu_endpoint(camera, times, new_acc, new_gyro)[0], times)


class OrbImportTests(unittest.TestCase):
    def test_body_to_camera_and_hold(self):
        times = np.array([1.123, 34.457, 67.791, 101.125, 134.459])
        T_imu_cam = np.eye(4)
        T_imu_cam[:3, :3] = Rotation.from_euler("x", 20, degrees=True).as_matrix()
        T_imu_cam[:3, 3] = [0.04, 0, 0]
        R_w_imu = Rotation.from_euler("z", 90, degrees=True)
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.txt"
            out = Path(tmp) / "trajectory.txt"
            poses = np.c_[ms_to_ns(times[[1, 3]]), [[0., 0., 0.], [1., 2., 3.]],
                          np.tile(R_w_imu.as_quat(), (2, 1))]
            np.savetxt(raw, poses)
            with patch("import_traj.load_timestamps", return_value=times), patch(
                "import_traj.load_calib", return_value={"T_cam_imu": np.linalg.inv(T_imu_cam)}
            ):
                indices = import_trajectory(raw, "seq01", out, imu_frame=True, orb_frames=True)
            np.testing.assert_array_equal(indices, [1, 3])
            actual = validate_trajectory(out, times)
            take = [0, 0, 0, 1, 1]
            expected = poses[take, 1:4] + R_w_imu.apply(T_imu_cam[:3, 3])
            np.testing.assert_allclose(actual[:, 1:4], expected, atol=1e-7)
            orientation = R_w_imu * Rotation.from_matrix(T_imu_cam[:3, :3])
            np.testing.assert_allclose(actual[:, 4:], np.tile(orientation.as_quat(), (5, 1)), atol=1e-7)

    def test_unmatched_and_duplicate_timestamps(self):
        times = np.array([1.0, 2.0])
        for raw in ([1_000_001], [1_000_000, 1_000_000], [3_000_000]):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                orb_frame_indices(np.array(raw), times)
        np.testing.assert_array_equal(orb_frame_indices(np.array([999999.99999]), times), [0])

    def test_runner_exports_once_and_resumes(self):
        times = np.array([1.1, 34.4, 67.7])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "fake_orb"
            exe.write_text(
                "#!/bin/sh\n"
                "awk '{print $1, NR, 0, 0, 0, 0, 0, 1}' \"$4\" > \"f_$5.txt\"\n"
            )
            exe.chmod(0o755)
            args = SimpleNamespace(out=root, scratch=root, vo=None, stereo=True, runs=3,
                                   method="fixture", settings={}, exe=exe, vocab=root / "vocab",
                                   retry_failed=False)

            def fake_export(seq, destination, offset, **settings):
                destination.mkdir()
                np.savetxt(destination / "times.txt", ms_to_ns(times), fmt="%d")
                (destination / "orbslam3_stereo.yaml").write_text("test settings")
                return 0

            with patch("run_orbslam3.load_timestamps", return_value=times), patch(
                "import_traj.load_timestamps", return_value=times
            ), patch("run_orbslam3.export_sequence", side_effect=fake_export) as exporter:
                self.assertEqual(run_sequence(args, "seq11"), 3)
                self.assertEqual(run_sequence(args, "seq11"), 3)
                exporter.assert_called_once()
            seq = root / "fixture_raw" / "seq11"
            self.assertEqual(len(json.loads((seq / "agreement.json").read_text())), 3)
            self.assertEqual((root / "fixture" / "seq11.txt").read_bytes(),
                             (seq / "r1" / "trajectory.txt").read_bytes())


if __name__ == "__main__":
    unittest.main()
