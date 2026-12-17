"""Lens model: barrel pre-distortion + chromatic correction.

DIY-headset lenses pincushion the image. To make the rendered frame look
geometrically correct through the lens, the *renderer* applies the inverse
(barrel) distortion before display -- the same idea as OpenHMD / OSVR's
distortion mesh, implemented here as a numpy remap so it needs no GPU.

Chromatic aberration is corrected by sampling the red and blue channels at
slightly different radial scales, which cancels the lens's colour fringing.

The remap is precomputed once and reused, so per-frame cost is one bilinear
sample per output pixel -- the cheapest correct option on a CPU path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class LensModel:
    """Barrel distortion model: ``scale(r) = 1 + k1 r^2 + k2 r^4``."""

    k1: float = 0.22
    k2: float = 0.10
    chromatic: float = 0.006

    def scale_at(self, r2: float) -> float:
        return 1.0 + self.k1 * r2 + self.k2 * r2 * r2

    def to_dict(self) -> dict:
        return {"k1": self.k1, "k2": self.k2, "chromatic": self.chromatic}


class LensWarper:
    """Precomputed inverse-distortion sampler for one eye image size."""

    def __init__(self, width: int, height: int, model: LensModel,
                 center: Optional[Tuple[float, float]] = None):
        self.width = int(width)
        self.height = int(height)
        self.model = model
        self.cx = width * 0.5 if center is None else center[0]
        self.cy = height * 0.5 if center is None else center[1]
        self._maps = self._build_maps()

    def _build_maps(self) -> dict:
        """For every output pixel, the source coordinate per colour channel.

        Built once in float32: the maps are indexed on the hot path, so their
        dtype sets the cost of every sample.
        """
        ys, xs = np.mgrid[0:self.height, 0:self.width]
        ys = ys.astype(np.float32)
        xs = xs.astype(np.float32)
        nx = (xs - self.cx) / self.cx
        ny = (ys - self.cy) / self.cy
        r2 = nx * nx + ny * ny
        base = 1.0 + self.model.k1 * r2 + self.model.k2 * r2 * r2
        out = {}
        ab = self.model.chromatic
        for name, mult in (("r", 1.0 - ab), ("g", 1.0), ("b", 1.0 + ab)):
            f = base * mult
            sx = np.clip(self.cx + nx * f * self.cx, 0, self.width - 1.001).astype(np.float32)
            sy = np.clip(self.cy + ny * f * self.cy, 0, self.height - 1.001).astype(np.float32)
            out[name] = (sx, sy)
        return out

    def _indices(self, key: str):
        """Cached integer indices + weights, so the hot path has no float math."""
        cache = getattr(self, "_idx_cache", None)
        if cache is None:
            cache = self._idx_cache = {}
        if key in cache:
            return cache[key]

        def build(name):
            sx, sy = self._maps[name]
            x0 = np.floor(sx).astype(np.intp)
            y0 = np.floor(sy).astype(np.intp)
            x1 = np.minimum(x0 + 1, self.width - 1)
            y1 = np.minimum(y0 + 1, self.height - 1)
            fx = (sx - x0).astype(np.float32)
            fy = (sy - y0).astype(np.float32)
            cache[name] = (y0, y1, x0, x1, fy, fx)

        # 'g' is the chromatic centre channel; r/b reuse it when aberration is 0.
        build("g")
        if self.model.chromatic > 1e-9:
            build("r")
            build("b")
        else:
            cache["r"] = cache["g"]
            cache["b"] = cache["g"]
        return cache[key]

    def _flat_indices(self, name: str, stride: int, offset: int):
        """Cached flat gather indices for one channel of an interleaved plane.

        Gathering from the single flattened image, with indices scaled by the
        channel stride, avoids copying each channel out first. Measured at
        640x720 this is ~1.6x faster than four 2-D fancy-index operations per
        channel, with bit-identical output. The lens warp is the single largest
        per-frame cost on the CPU path, so it is worth the indirection.
        """
        cache = getattr(self, "_flat_cache", None)
        if cache is None:
            cache = self._flat_cache = {}
        key = (name, stride, offset)
        hit = cache.get(key)
        if hit is None:
            y0, y1, x0, x1, fy, fx = self._indices(name)

            def flat(y, x):
                return ((y * self.width + x) * stride + offset).astype(np.uint32).ravel()

            hit = cache[key] = (flat(y0, x0), flat(y0, x1), flat(y1, x0),
                                flat(y1, x1), fy.ravel(), fx.ravel())
        return hit

    def _sample_plane(self, flat: np.ndarray, name: str, stride: int,
                      offset: int) -> np.ndarray:
        """Bilinear sample of one channel out of a flattened interleaved plane."""
        i00, i01, i10, i11, fy, fx = self._flat_indices(name, stride, offset)
        c00 = flat.take(i00)
        c01 = flat.take(i01)
        c10 = flat.take(i10)
        c11 = flat.take(i11)
        top = c00 + (c01 - c00) * fx
        bot = c10 + (c11 - c10) * fx
        return (top + (bot - top) * fy).reshape(self.height, self.width)

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Return the pre-distorted image (same shape). Accepts float or uint8."""
        img = np.asarray(image)
        was_u8 = img.dtype == np.uint8
        # One contiguous float32 plane is what makes the flat gather cheap.
        f = np.require(img, dtype=np.float32, requirements=["C"])
        if f.ndim == 3 and f.shape[2] >= 3:
            channels = f.shape[2]
            out = np.empty(f.shape, dtype=np.float32)
            flat = f.reshape(-1)
            for idx in range(channels):
                name = ("r", "g", "b")[idx] if idx < 3 else "g"
                out[..., idx] = self._sample_plane(flat, name, channels, idx)
        else:
            out = self._sample_plane(f.reshape(-1), "g", 1, 0)
        if was_u8:
            return np.clip(out, 0, 255).astype(np.uint8)
        return out


class StereoWarper:
    """Applies :class:`LensWarper` to both eyes of a :class:`StereoFrame`."""

    def __init__(self, width: int, height: int, model: LensModel, enabled: bool = True):
        # An identity lens means "no correction" -- skip the whole remap, which
        # is the difference between meeting and missing the 30 FPS budget.
        is_identity = (abs(model.k1) < 1e-9 and abs(model.k2) < 1e-9
                       and abs(model.chromatic) < 1e-9)
        self.enabled = bool(enabled) and not is_identity
        self.warper = LensWarper(width, height, model) if self.enabled else None

    def process(self, image: np.ndarray) -> np.ndarray:
        if not self.enabled or self.warper is None:
            return image
        return self.warper.apply(image)


def identity_lens() -> LensModel:
    return LensModel(k1=0.0, k2=0.0, chromatic=0.0)


def radial_undistort_lookup(width: int, height: int, model: LensModel) -> np.ndarray:
    """Export the distortion map as ``(H, W, 2)`` for a GPU shader later.

    Provided so the same calibrated numbers can drive a shader-based path
    without re-deriving anything.
    """
    w = LensWarper(width, height, model)
    sx, sy = w._maps["g"]
    return np.stack([sx, sy], axis=-1)
