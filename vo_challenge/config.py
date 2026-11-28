from dataclasses import dataclass
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "dataset_extracted"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output"


@dataclass(frozen=True)
class StereoVOConfig:
    grid_rows: int = 4
    grid_columns: int = 6
    corners_per_cell: int = 24
    stereo_patch_radius: int = 5
    stereo_row_tolerance: int = 1
    stereo_min_correlation: float = 0.80
    stereo_min_peak_gap: float = 0.06
    min_depth_m: float = 0.15
    max_depth_m: float = 8.0
    max_forward_backward_error_px: float = 0.75
    ransac_threshold_px: float = 1.5
    min_inliers: int = 20
    min_inlier_ratio: float = 0.45
    stereo_cross_check: bool = False
    stereo_round_trip_error_px: float = 1.0
