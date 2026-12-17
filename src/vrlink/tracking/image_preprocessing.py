"""Image preprocessing module for VIO camera feed.

Lightweight OpenCV-based adjustments to make visual features stand out
before tracking while suppressing irrelevant visual information.

All parameters configurable via tracking_config.py with range [-100, +100].
"""
from __future__ import annotations

import cv2
import numpy as np

from .tracking_config import ImagePreprocessingConfig


class ImagePreprocessor:
    """Applies configurable image adjustments for VIO feature tracking.

    Preserves original resolution and frame rate.
    Never overwrites original footage - returns new processed frames.
    Supports both individual frames and batch processing.
    """

    def __init__(self, config: ImagePreprocessingConfig = None):
        self.config = config or ImagePreprocessingConfig()
        self._last_config_hash = None
        self._clahe = None
        self._gamma_lut = None
        self._update_internal_state()

    def _update_internal_state(self):
        """Pre-compute LUTs and initialize CLAHE when config changes."""
        config_hash = hash((
            self.config.contrast if self.config.contrast_enabled else 0,
            self.config.gamma if self.config.gamma_enabled else 0,
            self.config.sharpness if self.config.sharpness_enabled else 0,
        ))
        if config_hash == self._last_config_hash:
            return

        self._last_config_hash = config_hash

        # Pre-compute gamma LUT
        if self.config.gamma_enabled and abs(self.config.gamma) > 0.1:
            gamma_val = self._map_gamma(self.config.gamma)
            self._gamma_lut = np.array([
                ((i / 255.0) ** gamma_val) * 255
                for i in range(256)
            ], dtype=np.uint8)
        else:
            self._gamma_lut = None

        # Initialize CLAHE for highlights/shadows
        if self.config.highlights_enabled or self.config.shadows_enabled:
            clip_limit = 2.0 + max(
                self.config.highlights if self.config.highlights_enabled else 0,
                -self.config.shadows if self.config.shadows_enabled else 0
            ) / 100.0 * 3.0
            self._clahe = cv2.createCLAHE(
                clipLimit=max(1.0, clip_limit),
                tileGridSize=(8, 8)
            )
        else:
            self._clahe = None

    @staticmethod
    def _map_gamma(value: float) -> float:
        """Map [-100, +100] to gamma [0.5, 2.0]."""
        # value=0 -> gamma=1.0, value=-100 -> gamma=0.5, value=+100 -> gamma=2.0
        return 1.0 + (value / 100.0)

    @staticmethod
    def _map_exposure(value: float) -> float:
        """Map [-100, +100] to exposure multiplier [0.25, 4.0] (~-2 to +2 EV)."""
        return 2.0 ** (value / 50.0)

    @staticmethod
    def _map_contrast(value: float) -> float:
        """Map [-100, +100] to alpha [0.0, 3.0] for convertScaleAbs."""
        return 1.0 + (value / 100.0) * 2.0

    @staticmethod
    def _map_brightness(value: float) -> float:
        """Map [-100, +100] to beta [-127, +127] for convertScaleAbs."""
        return (value / 100.0) * 127.0

    @staticmethod
    def _map_saturation(value: float) -> float:
        """Map [-100, +100] to saturation multiplier [0.0, 2.0]."""
        return 1.0 + (value / 100.0)

    @staticmethod
    def _map_temperature(value: float) -> tuple:
        """Map [-100, +100] to RGB channel multipliers for temperature."""
        # value=-100 -> cool (more blue), value=+100 -> warm (more red)
        factor = value / 100.0 * 0.3
        if value >= 0:
            return (1.0 + factor, 1.0, 1.0 - factor * 0.5)
        else:
            return (1.0 + factor * 0.5, 1.0, 1.0 - factor)

    @staticmethod
    def _map_tint(value: float) -> tuple:
        """Map [-100, +100] to RGB channel multipliers for tint."""
        # value=-100 -> green, value=+100 -> magenta
        factor = value / 100.0 * 0.2
        if value >= 0:
            return (1.0 + factor, 1.0 - factor, 1.0 + factor)
        else:
            return (1.0 + factor, 1.0 - factor, 1.0 + factor)

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame through the configured pipeline.

        Args:
            frame: Input frame (H, W, 3) RGB or (H, W) grayscale, uint8

        Returns:
            Processed frame, same shape and dtype as input
        """
        if frame is None or frame.size == 0:
            return frame

        # Update internal state if config changed
        self._update_internal_state()

        # Ensure we work on a copy, never modify original
        out = frame.copy()

        # Convert to float for processing to prevent clipping
        if out.dtype != np.float32:
            out = out.astype(np.float32) / 255.0

        # Apply adjustments in order (order matters for non-linear ops)
        out = self._apply_brightness_contrast(out)
        out = self._apply_exposure(out)
        out = self._apply_temperature_tint(out)
        out = self._apply_saturation(out)
        out = self._apply_highlights_shadows(out)
        out = self._apply_gamma(out)
        out = self._apply_sharpness(out)

        # Convert back to uint8
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return out

    def _apply_brightness_contrast(self, img: np.ndarray) -> np.ndarray:
        if not self.config.brightness_enabled and not self.config.contrast_enabled:
            return img

        alpha = self._map_contrast(self.config.contrast) if self.config.contrast_enabled else 1.0
        beta = self._map_brightness(self.config.brightness) if self.config.brightness_enabled else 0.0

        if alpha == 1.0 and beta == 0.0:
            return img

        # cv2.convertScaleAbs expects uint8, but we're in float [0,1]
        return np.clip(img * alpha + beta / 255.0, 0.0, 1.0)

    def _apply_exposure(self, img: np.ndarray) -> np.ndarray:
        if not self.config.exposure_enabled or abs(self.config.exposure) < 0.1:
            return img

        mult = self._map_exposure(self.config.exposure)
        return np.clip(img * mult, 0.0, 1.0)

    def _apply_temperature_tint(self, img: np.ndarray) -> np.ndarray:
        if img.ndim != 3 or img.shape[2] != 3:
            return img

        temp_enabled = self.config.temperature_enabled and abs(self.config.temperature) > 0.1
        tint_enabled = self.config.tint_enabled and abs(self.config.tint) > 0.1

        if not temp_enabled and not tint_enabled:
            return img

        r_mult, g_mult, b_mult = 1.0, 1.0, 1.0

        if temp_enabled:
            tr, tg, tb = self._map_temperature(self.config.temperature)
            r_mult *= tr
            g_mult *= tg
            b_mult *= tb

        if tint_enabled:
            tr, tg, tb = self._map_tint(self.config.tint)
            r_mult *= tr
            g_mult *= tg
            b_mult *= tb

        if r_mult == 1.0 and g_mult == 1.0 and b_mult == 1.0:
            return img

        out = img.copy()
        out[..., 0] *= r_mult
        out[..., 1] *= g_mult
        out[..., 2] *= b_mult
        return np.clip(out, 0.0, 1.0)

    def _apply_saturation(self, img: np.ndarray) -> np.ndarray:
        if not self.config.saturation_enabled or abs(self.config.saturation) < 0.1:
            return img

        if img.ndim != 3 or img.shape[2] != 3:
            return img

        sat = self._map_saturation(self.config.saturation)
        if sat == 1.0:
            return img

        # Convert to HSV, scale S channel, convert back
        hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        hsv = hsv.astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return out.astype(np.float32) / 255.0

    def _apply_highlights_shadows(self, img: np.ndarray) -> np.ndarray:
        highlights_en = self.config.highlights_enabled and abs(self.config.highlights) > 0.1
        shadows_en = self.config.shadows_enabled and abs(self.config.shadows) > 0.1

        if not highlights_en and not shadows_en:
            return img

        if self._clahe is None:
            return img

        # Handle both grayscale and RGB images
        if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
            # Grayscale: apply CLAHE directly
            img_uint8 = (img * 255).astype(np.uint8)
            if img.ndim == 3:
                img_uint8 = img_uint8.squeeze(-1)
            processed = self._clahe.apply(img_uint8)
            return (processed.astype(np.float32) / 255.0)[..., np.newaxis] if img.ndim == 3 else processed.astype(np.float32) / 255.0
        else:
            # RGB: apply CLAHE on L channel in LAB space
            lab = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            l_processed = self._clahe.apply(l)
            lab_out = cv2.merge([l_processed, a, b])
            out = cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB)
            return out.astype(np.float32) / 255.0

    def _apply_gamma(self, img: np.ndarray) -> np.ndarray:
        if not self.config.gamma_enabled or abs(self.config.gamma) < 0.1:
            return img

        if self._gamma_lut is None:
            return img

        # Apply LUT to each channel
        if img.ndim == 3:
            out = np.zeros_like(img)
            for c in range(3):
                out[..., c] = self._gamma_lut[(img[..., c] * 255).astype(np.uint8)] / 255.0
            return out
        else:
            return self._gamma_lut[(img * 255).astype(np.uint8)] / 255.0

    def _apply_sharpness(self, img: np.ndarray) -> np.ndarray:
        if not self.config.sharpness_enabled or abs(self.config.sharpness) < 0.1:
            return img

        sharpness = self.config.sharpness / 100.0
        if sharpness > 0:
            # Unsharp mask for sharpening
            kernel = np.array([
                [0, -1, 0],
                [-1, 5 + sharpness * 4, -1],
                [0, -1, 0]
            ], dtype=np.float32)
            if img.ndim == 3:
                out = np.zeros_like(img)
                for c in range(3):
                    out[..., c] = cv2.filter2D(img[..., c], -1, kernel)
                return np.clip(out, 0.0, 1.0)
            else:
                return np.clip(cv2.filter2D(img, -1, kernel), 0.0, 1.0)
        else:
            # Gaussian blur for negative sharpness
            sigma = abs(sharpness) * 2.0
            ksize = int(2 * np.ceil(2 * sigma) + 1)
            if ksize % 2 == 0:
                ksize += 1
            return cv2.GaussianBlur(img, (ksize, ksize), sigma)

    def process_batch(self, frames: list) -> list:
        """Process multiple frames with the same configuration.

        More efficient than calling process() in a loop as internal state
        is only updated once.
        """
        if not frames:
            return []

        self._update_internal_state()
        return [self.process(f) for f in frames]

    def update_config(self, config: ImagePreprocessingConfig):
        """Update configuration and reset internal state."""
        self.config = config
        self._last_config_hash = None
        self._update_internal_state()

    def compare_configs(self, frame: np.ndarray, configs: list) -> list:
        """Process the same frame with multiple configurations for comparison.

        Returns list of (config, processed_frame) tuples.
        """
        results = []
        original_config = self.config
        try:
            for config in configs:
                self.update_config(config)
                results.append((config, self.process(frame)))
        finally:
            self.update_config(original_config)
        return results


def create_preprocessor(config: ImagePreprocessingConfig = None) -> ImagePreprocessor:
    """Factory function to create a preprocessor."""
    return ImagePreprocessor(config)


def quick_process(frame: np.ndarray, **params) -> np.ndarray:
    """Quick one-off processing with keyword parameters.

    Example:
        result = quick_process(frame, brightness=-50, contrast=80)
    """
    config = ImagePreprocessingConfig(**params)
    preprocessor = ImagePreprocessor(config)
    return preprocessor.process(frame)