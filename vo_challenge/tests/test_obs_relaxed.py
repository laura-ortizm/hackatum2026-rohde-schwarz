"""obs_relaxed labels fast-mode sightings without changing the exported tracks."""

import os
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from config import StereoVOConfig
from data_loader import Calibration
from vo_engine import StereoVO


def _dataset_dir() -> Path | None:
    candidates = []
    env = os.environ.get("HACKATUM_DATA")
    if env:
        candidates.append(Path(env))
    candidates.append(Path("/Users/estebanochoa/Projects/dataset_extracted"))
    for path in candidates:
        if (path / "seq01").is_dir() and (path / "seq10").is_dir():
            return path
    return None


def _run_sequence(sequence: str, data_dir: Path) -> dict[str, np.ndarray]:
    import main as pipeline

    with TemporaryDirectory(prefix=f"obs-relaxed-{sequence}-") as temporary:
        pipeline.run(
            Namespace(
                sequence=sequence,
                data_dir=data_dir,
                output_dir=Path(temporary),
                max_frames=None,
                debug=False,
                log_every=0,
                no_gui=True,
                no_imu=False,
                config_overrides={},
            )
        )
        with np.load(Path(temporary) / sequence / "tracks.npz") as tracks:
            return {key: tracks[key].copy() for key in tracks.files}


class ObsRelaxedFlagTest(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[370.0, 0, 320], [0, 370.0, 240], [0, 0, 1]], dtype=np.float64)
        self.calibration = Calibration(self.K, 640, 480, 30, 0.05, np.eye(4))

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

    def _export(self, config: StereoVOConfig):
        vo = StereoVO(self.calibration, config)
        vo.process(*self._stereo_pair(3))
        vo.process(*self._stereo_pair(3, shift=2))
        vo.process(*self._stereo_pair(3, shift=4))
        return vo.tracks.exported()

    def test_synthetic_layout_and_fast_gate_marks_only_relaxed_tracks(self):
        calm_obs, calm_flags = self._export(
            StereoVOConfig(
                export_tracks=True,
                track_cell_quota=4,
                track_fast_gyro_deg_s=1.0e9,
                track_blur_sharpness_ratio=0.0,
                track_coast_frames=0,
            )
        )
        fast_obs, fast_flags = self._export(
            StereoVOConfig(
                export_tracks=True,
                track_cell_quota=4,
                # Every frame is fast, and any finite forward-backward error is above the calm gate.
                track_fast_gyro_deg_s=0.0,
                track_max_forward_backward_error_px=-1.0,
                track_fast_fb_error_px=1.25,
            )
        )
        for obs, flags in ((calm_obs, calm_flags), (fast_obs, fast_flags)):
            self.assertGreater(len(obs), 0)
            self.assertEqual(flags.dtype, np.uint8)
            self.assertEqual(flags.shape, (len(obs),))
            self.assertTrue(np.isin(flags, (0, 1)).all())
        self.assertEqual(int(calm_flags.sum()), 0)
        self.assertGreater(int(fast_flags.sum()), 0)
        self.assertLess(float(fast_flags.mean()), 1.0)

    def test_seq01_flags_are_near_zero_and_seq10_flags_some_observations(self):
        data_dir = _dataset_dir()
        if data_dir is None:
            self.skipTest("HACKATUM_DATA is not available")
        seq01 = _run_sequence("seq01", data_dir)
        seq10 = _run_sequence("seq10", data_dir)
        for name, tracks in (("seq01", seq01), ("seq10", seq10)):
            relaxed = tracks["obs_relaxed"]
            self.assertEqual(relaxed.dtype, np.uint8, name)
            self.assertTrue(np.isin(relaxed, (0, 1)).all(), name)
            n = len(tracks["obs"])
            for key in (
                "obs",
                "obs_frame",
                "obs_point_id",
                "obs_u_left",
                "obs_v_left",
                "obs_u_right",
                "obs_relaxed",
            ):
                self.assertEqual(len(tracks[key]), n, f"{name} {key}")
        calm = float(seq01["obs_relaxed"].mean())
        fast = float(seq10["obs_relaxed"].mean())
        self.assertLess(calm, 0.02, f"seq01 relaxed fraction {calm:.6f} is not near zero")
        self.assertGreater(fast, 0.0, "seq10 should contain at least one fast-mode observation")
        self.assertGreater(fast, calm)


if __name__ == "__main__":
    unittest.main()
