"""Centralized tracking configuration for Orbitals VIO system.

All image preprocessing parameters use normalized range [-100, +100] where:
- 0 = no change (passthrough)
- Positive = increase
- Negative = decrease

Each parameter can be individually enabled/disabled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional
import json


@dataclass
class ImagePreprocessingConfig:
    """Image preprocessing parameters for VIO camera feed.

    Range: -100 to +100 for all parameters.
    0 = passthrough (no change).
    """
    #: Brightness adjustment (-100 = darkest, +100 = brightest)
    brightness: float = 0.0
    brightness_enabled: bool = True

    #: Exposure compensation (-100 = -4 EV, +100 = +4 EV equivalent)
    exposure: float = 0.0
    exposure_enabled: bool = True

    #: Contrast adjustment (-100 = flat, +100 = high contrast)
    contrast: float = 0.0
    contrast_enabled: bool = True

    #: Saturation adjustment (-100 = grayscale, +100 = oversaturated)
    saturation: float = 0.0
    saturation_enabled: bool = True

    #: Color temperature (-100 = cool/blue, +100 = warm/orange)
    temperature: float = 0.0
    temperature_enabled: bool = True

    #: Tint adjustment (-100 = green, +100 = magenta)
    tint: float = 0.0
    tint_enabled: bool = True

    #: Highlights recovery (-100 = protect highlights, +100 = boost highlights)
    highlights: float = 0.0
    highlights_enabled: bool = True

    #: Shadows recovery (-100 = crush shadows, +100 = lift shadows)
    shadows: float = 0.0
    shadows_enabled: bool = True

    #: Sharpness (-100 = blur, +100 = sharpen)
    sharpness: float = 0.0
    sharpness_enabled: bool = True

    #: Gamma correction (-100 = gamma 0.5, +100 = gamma 2.0)
    gamma: float = 0.0
    gamma_enabled: bool = True

    def __post_init__(self):
        # Validate all parameters are in range
        for name, value in self.__dict__.items():
            if name.endswith('_enabled'):
                continue
            if not isinstance(value, (int, float)):
                continue
            if value < -100 or value > 100:
                raise ValueError(f"{name} must be in range [-100, +100], got {value}")

    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, data: Dict) -> 'ImagePreprocessingConfig':
        # Filter only known fields
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


# Balanced default configuration for reliable VIO tracking
BALANCED_CONFIG = ImagePreprocessingConfig(
    brightness=0,
    exposure=0,
    contrast=0,
    saturation=0,
    temperature=0,
    tint=0,
    highlights=0,
    shadows=0,
    sharpness=0,
    gamma=0,
    brightness_enabled=False,
    exposure_enabled=False,
    contrast_enabled=False,
    saturation_enabled=False,
    temperature_enabled=False,
    tint_enabled=False,
    highlights_enabled=False,
    shadows_enabled=False,
    sharpness_enabled=False,
    gamma_enabled=False,
)

# Experimental configuration (for testing only - extreme values)
EXPERIMENTAL_CONFIG = ImagePreprocessingConfig(
    brightness=-100,
    exposure=-100,
    contrast=100,
    saturation=0,
    temperature=0,
    tint=0,
    highlights=0,
    shadows=0,
    sharpness=0,
    gamma=0,
    brightness_enabled=True,
    exposure_enabled=True,
    contrast_enabled=True,
    saturation_enabled=True,
    temperature_enabled=True,
    tint_enabled=True,
    highlights_enabled=True,
    shadows_enabled=True,
    sharpness_enabled=True,
    gamma_enabled=True,
)


@dataclass
class VIOTrackingConfig:
    """Complete VIO tracking configuration."""

    # Image preprocessing - use balanced config by default
    preprocessing: ImagePreprocessingConfig = field(default_factory=lambda: BALANCED_CONFIG)

    # IMU settings
    imu_rate_hz: float = 200.0
    ahrs_kp: float = 1.5
    ahrs_ki: float = 0.005
    accel_reject_g: float = 0.35
    use_magnetometer: bool = False
    zero_velocity_update: bool = True
    bias_kp: float = 0.001

    # Camera/VIO settings
    vio_rate_hz: float = 15.0
    vio_min_features: int = 24
    vio_ransac_iterations: int = 500
    vio_ransac_threshold_px: float = 2.5
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 10

    # Feature detection
    harris_k: float = 0.04
    harris_patch: int = 3
    harris_rel_threshold: float = 0.01
    harris_min_distance: int = 8
    harris_max_features: int = 200

    # Matching
    match_half_patch: int = 4
    match_ratio: float = 0.8

    # RANSAC
    ransac_sample_size: int = 12
    ransac_refine_iterations: int = 6
    ransac_adaptive_iterations: bool = True

    # Scale recovery
    scale_history_size: int = 10

    # Pose prediction
    prediction_horizon_ms: float = 25.0
    prediction_smoothing: float = 0.5
    prediction_weight: float = 1.0

    # Tracking loss
    lost_frames_threshold: int = 10
    max_position_jump_m: float = 0.75

    # Camera calibration
    assumed_fov_deg: float = 60.0

    def to_dict(self) -> Dict:
        result = {}
        for k, v in self.__dict__.items():
            if k.startswith('_'):
                continue
            if k == 'preprocessing' and hasattr(v, 'to_dict'):
                result[k] = v.to_dict()
            else:
                result[k] = v
        return result

    @classmethod
    def from_dict(cls, data: Dict) -> 'VIOTrackingConfig':
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if 'preprocessing' in filtered and isinstance(filtered['preprocessing'], dict):
            filtered['preprocessing'] = ImagePreprocessingConfig.from_dict(filtered['preprocessing'])
        return cls(**filtered)

    def save(self, path: str) -> None:
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @classmethod
    def load(cls, path: str) -> 'VIOTrackingConfig':
        with open(path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)


# Default config instance
DEFAULT_CONFIG = VIOTrackingConfig()


def get_config() -> VIOTrackingConfig:
    """Get the default tracking configuration."""
    return DEFAULT_CONFIG


def set_config(config: VIOTrackingConfig) -> None:
    """Set a new default tracking configuration."""
    global DEFAULT_CONFIG
    DEFAULT_CONFIG = config