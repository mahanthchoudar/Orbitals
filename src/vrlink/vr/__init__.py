"""VR optics and the frame pipeline: stereo rig, lens model, latency-aware loop."""
from .lens import LensModel, LensWarper, StereoWarper, identity_lens  # noqa: F401
from .pipeline import FramePipeline, PipelineStats, StageTimings  # noqa: F401
from .stereo import EyeView, StereoFrame, StereoRig  # noqa: F401

__all__ = [
    "StereoRig",
    "EyeView",
    "StereoFrame",
    "LensModel",
    "LensWarper",
    "StereoWarper",
    "identity_lens",
    "FramePipeline",
    "PipelineStats",
    "StageTimings",
]
