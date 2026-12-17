"""Mac-to-Phone render return pipeline.

Encodes Blender-rendered frames as H.264 and sends them over USB to the phone.
This completes the Mac → Phone render return path.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional, Callable, Dict, Any
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..shared import protocol as proto
from ..shared.logging_setup import get_logger
from ..networking.usb_transport import (
    USBChannel,
    USBFrame,
    USBTransport,
    USBTransportManager,
    create_usb_transport,
)
from ..renderer.blender_bridge import BlenderRenderer
from ..shared import protocol as proto

log = get_logger("networking.mac_render_return")


@dataclass
class RenderReturnConfig:
    """Configuration for the Mac-to-Phone render return path."""
    # Render settings
    width: int = 640
    height: int = 360
    target_fps: int = 30
    bitrate_kbps: int = 8000

    # H.264 settings
    h264_preset: str = "veryfast"
    h264_profile: str = "baseline"
    h264_level: str = "3.1"
    keyframe_interval: int = 30  # keyframe every N frames

    # USB transport
    usb_transport_type: str = "auto"  # "adb", "usb_accessory", "auto"
    fragment_size: int = 1200  # MTU-friendly fragment size
    fragment_copies: int = 2  # duplicate fragments for reliability

    # Quality/latency tradeoffs
    keyframe_interval: int = 30
    h264_preset: str = "veryfast"
    target_latency_ms: int = 50


class MacRenderReturnPipeline:
    """Mac-to-Phone render return pipeline.

    Receives rendered frames from Blender, encodes them as H.264,
    and sends them over USB to the phone for Layer 2 display.
    """

    def __init__(self, config: RenderReturnConfig = None):
        self.config = config or RenderReturnConfig()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()

        # USB transport
        self._usb_manager: Optional['USBTransportManager'] = None
        self._transport: Optional['USBTransport'] = None

        # H.264 encoder (will be initialized on first use)
        self._encoder = None
        self._encoder_width = 0
        self._encoder_height = 0
        self._encoder_frame_count = 0

        # Statistics
        self._stats = {
            'frames_sent': 0,
            'frames_encoded': 0,
            'bytes_sent': 0,
            'encode_time_ms': 0.0,
            'usb_send_time_ms': 0.0,
            'errors': 0,
        }

        # Frame queue
        self._frame_queue = []
        self._queue_lock = threading.Lock()
        self._max_queue_size = 4

        # Running state
        self._running = False
        self._last_keyframe = 0
        self._frame_count = 0

        # Callbacks
        self.on_frame_sent: Optional[Callable[[int, int], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None

    def start(self, usb_transport: 'USBTransport') -> bool:
        """Start the render return pipeline."""
        with self._lock:
            if self._running:
                return True

            self._transport = usb_transport
            self._running = True

            # Initialize USB transport manager
            from ..networking.usb_transport import USBTransportManager
            self._usb_manager = USBTransportManager(usb_transport)
            self._usb_manager.register_callback(USBChannel.RENDER, self._on_render_ack)

            if not self._transport.connect():
                log.error("Failed to connect USB transport for render return")
                return False

            if not self._usb_manager.start():
                log.error("Failed to start USB transport manager")
                return False

            # Start worker thread
            self._running = True
            self._thread = threading.Thread(target=self._worker_loop, name="mac-render-return", daemon=True)
            self._thread.start()

            log.info("Mac-to-Phone render return pipeline started")
            return True

    def stop(self) -> None:
        """Stop the render return pipeline."""
        with self._lock:
            self._running = False

        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._usb_manager:
            self._usb_manager.stop()
            self._usb_manager = None

        if self._transport:
            self._transport.disconnect()
            self._transport = None

        log.info("Mac-to-Phone render return pipeline stopped")

    def submit_frame(self, frame: np.ndarray, timestamp_ns: int, frame_id: int) -> bool:
        """Submit a rendered frame for encoding and transmission.

        Args:
            frame: RGB frame (H, W, 3) uint8
            timestamp_ns: Frame timestamp in nanoseconds
            frame_id: Frame sequence ID

        Returns:
            True if frame was queued, False if queue full
        """
        with self._queue_lock:
            if len(self._frame_queue) >= self._max_queue_size:
                return False

            self._frame_queue.append({
                'frame': frame,
                'timestamp_ns': timestamp_ns,
                'frame_id': frame_id,
            })
            return True

    def _worker_loop(self) -> None:
        """Main worker loop - encodes and sends frames."""
        while self._running:
            frame_data = None

            with self._queue_lock:
                if self._frame_queue:
                    frame_data = self._frame_queue.pop(0)

            if frame_data is None:
                time.sleep(0.001)  # 1ms sleep when no frames
                continue

            try:
                self._process_frame(frame_data)
            except Exception as e:
                log.error(f"Error processing render frame: {e}")
                self._stats['errors'] += 1
                if self.on_error:
                    self.on_error(str(e))

    def _process_frame(self, frame_data: Dict) -> None:
        """Process a single frame: encode + send."""
        frame = frame_data['frame']
        timestamp_ns = frame_data['timestamp_ns']
        frame_id = frame_data['frame_id']

        # Ensure encoder is initialized for this resolution
        h, w = frame.shape[:2]
        self._ensure_encoder(w, h)

        # Encode frame
        t0 = time.perf_counter()
        encoded = self._encode_frame(frame)
        encode_time = (time.perf_counter() - t0) * 1000

        if encoded is None:
            log.warning("Frame encoding failed")
            self._stats['errors'] += 1
            return

        # Send over USB
        t1 = time.perf_counter()
        success = self._send_over_usb(encoded, timestamp_ns, frame_data['frame_id'])
        usb_time = (time.perf_counter() - t1) * 1000

        if success:
            self._stats['frames_sent'] += 1
            self._stats['frames_encoded'] += 1
            self._stats['encode_time_ms'] = (
                0.9 * self._stats['encode_time_ms'] + 0.1 * encode_time
            )
            self._stats['usb_send_time_ms'] = (
                0.9 * self._stats['usb_send_time_ms'] + 0.1 * usb_time
            )
            self._stats['bytes_sent'] += len(encoded)

            if self.on_frame_sent:
                self.on_frame_sent(frame_data['frame_id'], len(encoded))
        else:
            self._stats['errors'] += 1

    def _ensure_encoder(self, width: int, height: int) -> None:
        """Ensure H.264 encoder is initialized for the given resolution."""
        if (self._encoder is not None and
            self._encoder_width == width and
            self._encoder_height == height):
            return

        try:
            from ..networking.video import make_encoder, H264Encoder
            from ..shared.config import AppConfig

            # Create encoder config
            cfg = AppConfig()
            cfg.network.video_codec = "h264"
            cfg.network.h264_bitrate_kbps = 8000
            cfg.network.h264_gop = 30

            encoder = make_encoder(cfg, width=width, height=height)
            if encoder is None:
                raise RuntimeError("Failed to create H.264 encoder")

            self._encoder = encoder
            self._encoder_width = width
            self._encoder_height = height
            log.info(f"Initialized H.264 encoder: {width}x{height}")

        except Exception as e:
            log.error(f"Failed to initialize H.264 encoder: {e}")
            raise

    def _encode_frame(self, frame: np.ndarray) -> Optional[bytes]:
        """Encode an RGB frame as H.264."""
        if self._encoder is None:
            return None

        try:
            # Determine if this should be a keyframe
            self._frame_count += 1
            force_keyframe = (self._frame_count % 30 == 0) or (self._frame_count == 1)

            # Encode
            encoded = self._encoder.encode(frame)
            if encoded is None:
                return None

            return encoded.data

        except Exception as e:
            log.error(f"Frame encoding failed: {e}")
            return None

    def _send_over_usb(self, encoded_data: bytes, timestamp_ns: int, frame_id: int) -> bool:
        """Send encoded frame over USB transport."""
        try:
            # Create USB frame
            frame = USBFrame(
                channel=USBChannel.RENDER,
                sequence=frame_id & 0xFFFFFFFF,
                timestamp_ns=timestamp_ns,
                payload=encoded_data,
                flags=0x01 if (frame_id % 30 == 0) else 0  # Keyframe flag
            )

            # Send via USB transport manager
            if self._usb_manager:
                # Send with priority (render frames are high priority)
                return self._usb_manager.send(USBChannel.RENDER, encoded_data, flags=0x01)
            else:
                # Direct transport send
                return self._transport.send(frame)

        except Exception as e:
            log.error(f"USB send failed: {e}")
            return False

    def _on_render_ack(self, frame: USBFrame) -> None:
        """Handle acknowledgment for a rendered frame."""
        # Could implement retransmission logic here
        pass

    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        with self._lock:
            stats = self._stats.copy()
            stats['queue_depth'] = len(self._frame_queue)
            stats['encoder_resolution'] = f"{self._encoder_width}x{self._encoder_height}"
            return stats

    def is_running(self) -> bool:
        return self._running


# Convenience function for integration
def create_render_return_pipeline(
    usb_transport,
    width: int = 640,
    height: int = 360,
    target_fps: int = 30,
    bitrate_kbps: int = 8000
) -> MacRenderReturnPipeline:
    """Create and configure a Mac-to-Phone render return pipeline."""
    config = RenderReturnConfig(
        width=width,
        height=height,
        target_fps=target_fps,
        bitrate_kbps=bitrate_kbps,
    )
    pipeline = MacRenderReturnPipeline(config)
    return pipeline