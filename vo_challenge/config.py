from dataclasses import dataclass, fields
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "dataset_extracted"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output"


@dataclass(frozen=True)
class StereoVOConfig:
    # Image preprocessing.
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8

    # Corner detection on a grid of the left image.
    grid_rows: int = 6
    grid_columns: int = 8
    corners_per_cell: int = 18
    corner_quality: float = 0.01
    corner_min_distance: int = 8
    corner_subpix_window: int = 4

    # Stereo matching along rectified rows.
    stereo_patch_radius: int = 5
    stereo_row_tolerance: int = 1
    stereo_min_correlation: float = 0.80
    stereo_min_peak_gap: float = 0.06
    stereo_lk_refinement: bool = True
    stereo_lk_window: int = 11
    stereo_max_lk_shift_px: float = 1.0
    min_depth_m: float = 0.15
    max_depth_m: float = 8.0

    # Temporal tracking.
    lk_window: int = 21
    lk_levels: int = 3
    max_forward_backward_error_px: float = 0.75
    use_imu_guidance: bool = True

    # Motion estimation.
    pnp_method: str = "EPNP"
    ransac_iterations: int = 300
    ransac_threshold_px: float = 1.5
    min_inliers: int = 20
    min_inlier_ratio: float = 0.45
    stereo_refinement: bool = True
    # Turns the Levenberg–Marquardt stereo polish on or off (benchmark.py / main.py --set).
    use_stereo_lm_refine: bool = True
    refinement_iterations: int = 10
    refinement_huber_px: float = 1.0
    refinement_right_max_shift_px: float = 2.0

    # Keyframes: frames are tracked against the last keyframe until coverage or overlap degrades.
    use_keyframes: bool = True
    keyframe_min_track_fraction: float = 0.5
    keyframe_min_tracks: int = 60
    keyframe_max_rotation_deg: float = 15.0
    keyframe_max_translation_m: float = 0.25
    # Older keyframes kept in the local map and jointly tracked with the active one (1 = active only).
    local_map_keyframes: int = 2
    local_map_min_tracks: int = 15
    # Refuse to promote degraded frames unless tracking is completely lost.
    keyframe_min_inlier_ratio: float = 0.35
    keyframe_track_drop_fraction: float = 0.55
    keyframe_health_window: int = 20
    keyframe_lost_track_fraction: float = 0.12

    # Motion emitted for a failed visual step: gyro rotation plus damped constant velocity.
    fallback_velocity_damping: float = 0.5

    # Soft gyro rotation prior inside the stereo LM polish (off by default: strong priors
    # regress seq01/seq10; enable for ablation with --set use_gyro_prior_in_lm=true).
    use_gyro_prior_in_lm: bool = False
    gyro_prior_sigma_deg: float = 0.2
    gyro_prior_max_inliers: int = 70
    gyro_prior_max_inlier_ratio: float = 0.55
    # Frame-to-frame PnP vs gyro sanity: large divergence with few inliers re-seeds LM from the gyro.
    gyro_pnp_max_divergence_deg: float = 1.0
    gyro_pnp_reseed_max_inliers: int = 40

    # Persistent frame-to-frame tracks exported to tracks.npz for bundle adjustment (never used for the pose).
    export_tracks: bool = True
    track_max_forward_backward_error_px: float = 0.5
    track_max_reprojection_px: float = 2.0
    track_right_max_shift_px: float = 1.5
    track_cell_quota: int = 10
    track_min_distance_px: int = 10
    track_spawn_min_quality: float = 0.03
    # Number of stereo triangulations a track's world point averages before older ones start fading.
    track_point_memory: float = 10.0

    # KLT used only by the exported tracks. Level 4 (one above the pose tracker) is the
    # measured setting; 0 would reuse lk_levels.
    track_lk_window: int = 0
    track_lk_levels: int = 4
    track_fast_min_eig: float = 1e-5
    # The gyro seed is the rotation-only guess. On seq10 the camera–IMU offset makes it
    # slightly worse than letting the pyramid search, so the exported tracks leave it off.
    track_use_gyro_init: bool = False

    # Fast or blurry frames: keep the point id alive instead of cutting it.
    # Angular rate is the gyro rotation of this frame scaled by 30 fps.
    # Sharpness is the raw (pre-CLAHE) Laplacian variance against its recent median.
    track_fast_gyro_deg_s: float = 18.0
    track_blur_sharpness_ratio: float = 0.65
    track_fast_fb_error_px: float = 1.25
    track_fast_reproj_px: float = 6.0
    # Right-eye gate stays at the calm value: a loose disparity is a bad depth, and a failed
    # right match already keeps the track (u_right NaN) for the bundle adjustment.
    track_fast_right_shift_px: float = 1.5
    # Below this NCC the right pixel is dropped (u_right NaN) but the left track stays alive.
    # 0 disables the check. The pose estimator does not use this gate.
    track_min_right_ncc: float = 0.45

    # Lost landmarks are matched back to their old point id (strict NCC + stereo depth).
    track_reid: bool = True
    # Short memory and a tight gate: a wrong id becomes a consistent outlier the Huber loss will not drop.
    track_reid_memory_frames: int = 12
    track_reid_radius_px: float = 3.0
    track_reid_fast_radius_px: float = 5.0
    track_reid_min_ncc: float = 0.96
    track_reid_peak_gap: float = 0.08
    track_reid_max_disp_px: float = 0.75
    track_reid_min_weight: float = 3.0
    track_reid_grace_frames: int = 0
    track_reid_max_landmarks: int = 500
    track_reid_separation_px: float = 4.0
    track_patch_radius: int = 5
    # On a fast frame, a failed KLT may still sit on the same patch. Coast it for a few frames.
    track_coast_frames: int = 2
    track_coast_radius_px: float = 8.0
    track_coast_min_ncc: float = 0.80
    track_coast_grace_frames: int = 1

    @classmethod
    def from_overrides(cls, overrides: dict[str, str]) -> "StereoVOConfig":
        """Build a config from string values such as those passed with --set key=value."""
        types = {field.name: field.type for field in fields(cls)}
        values = {}
        for key, text in overrides.items():
            if key not in types:
                raise KeyError(f"Unknown config field: {key}")
            kind = types[key]
            if kind in (bool, "bool"):
                if text.lower() not in ("1", "0", "true", "false", "yes", "no"):
                    raise ValueError(f"{key} expects a boolean, got {text!r}")
                values[key] = text.lower() in ("1", "true", "yes")
            elif kind in (int, "int"):
                values[key] = int(text)
            elif kind in (float, "float"):
                values[key] = float(text)
            else:
                values[key] = text
        return cls(**values)
