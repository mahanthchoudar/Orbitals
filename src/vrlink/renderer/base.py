"""Renderer interface: the seam that keeps Blender replaceable.

Everything the pipeline needs from a renderer is three methods. The software
rasterizer, the Blender/Eevee bridge and the loopback test renderer all satisfy
it, so the VR pipeline never imports Blender and the rendering backend can be
swapped with one config value.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional

import numpy as np

from ..spatial.scene import Scene

if TYPE_CHECKING:  # avoid a renderer <-> vr import cycle at runtime
    from ..vr.stereo import EyeView


@dataclass
class RenderRequest:
    scene: Scene
    eye: EyeView
    background: tuple = (0.05, 0.06, 0.09)
    frame_id: int = 0
    timestamp_ns: int = 0
    extra: Dict[str, object] = field(default_factory=dict)
    #: Optional camera frame (H, W, 3 RGB) used as the passthrough backdrop.
    #: When absent the backend clears to ``background`` as before.
    background_image: Optional[np.ndarray] = None


class Renderer(ABC):
    name = "base"
    #: Some backends (a real GPU scene) track scene state; this says whether
    #: the backend needs the whole scene re-uploaded each frame.
    needs_scene_sync = True

    @abstractmethod
    def render_eye(self, request: RenderRequest) -> np.ndarray:
        """Render one eye; return an ``(H, W, 3)`` uint8 image."""

    def begin_frame(self, frame_id: int = 0) -> None:  # pragma: no cover
        pass

    def end_frame(self) -> None:  # pragma: no cover
        pass

    def close(self) -> None:  # pragma: no cover
        pass

    def info(self) -> Dict[str, object]:
        return {"backend": self.name, "needs_scene_sync": self.needs_scene_sync}
