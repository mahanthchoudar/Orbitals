"""6DoF tracking: inertial fusion, visual-inertial odometry, prediction.

Note: ARCore backend has been removed. 6DoF tracking is now exclusively
Mac-side via visual-inertial odometry (VIO), with phone-side VIO option.
"""
from .backends import (  # noqa: F401
    MacVIOBackend,
    PhoneVIOBackend,
    SimulatedBackend,
    TrackingBackend,
    TrackingStatus,
    make_backend,
)
from .robust_vio import RobustVIOBackend  # noqa: F401
from .tracking_config import (  # noqa: F401
    ImagePreprocessingConfig,
    VIOTrackingConfig,
    get_config,
)
from .image_preprocessing import ImagePreprocessor  # noqa: F401

__all__ = [
    "TrackingBackend",
    "TrackingStatus",
    "MacVIOBackend",
    "PhoneVIOBackend",
    "RobustVIOBackend",
    "SimulatedBackend",
    "make_backend",
    "ImagePreprocessingConfig",
    "VIOTrackingConfig",
    "get_config",
    "ImagePreprocessor",
]
