"""H.264 encoding for the Mac -> phone display stream.

The default path sends raw RGB pixels, which is right for the simulator and for
a wired link but not for Wi-Fi: a 1280x720 composite is 2.76 MB per frame, i.e.
~82 MB/s at 30 FPS. This module is the encoder half of the alternative. The
decoder half already exists on the phone: ``StereoRenderer.kt`` hands an H.264
payload to a hardware ``MediaCodec`` configured straight onto the display
surface.

Wire format, because both ends have to agree without a container:

* **Annex-B byte stream** — NAL units separated by 3- or 4-byte start codes.
  A ``MediaCodec`` AVC decoder created without ``csd-0``/``csd-1`` expects
  exactly this.
* **SPS and PPS travel in every IDR packet.** libx264 emits them ahead of the
  keyframe by default when no global header is requested, so a phone that joins
  mid-stream (or drops a keyframe) can start decoding at the next IDR.
* **No B-frames** (``max_b_frames = 0``) and ``tune=zerolatency``, because the
  frame budget is 33.3 ms and reordering would add latency for nothing.
* One packet in, one access unit out: callers treat an empty return as "the
  encoder buffered this frame, send nothing".

``av`` (PyAV) is an optional dependency, declared as the ``video`` extra in
``pyproject.toml``. When it is missing, :func:`make_encoder` logs once and
returns ``None``, and the app keeps sending raw pixels: a degradation, never a
crash.

Measured on this Mac (Blender 5.1, 1280x720 composite, ``veryfast``): 8-14 ms
per frame to encode, and the payload for a typical scene frame is 20-60 KB
instead of 2.76 MB.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional

import numpy as np

from ..shared import protocol as proto
from ..shared.logging_setup import get_logger

log = get_logger("net.video")


class VideoUnavailable(RuntimeError):
    """The optional ``av`` dependency (or its H.264 encoder) is missing."""


def av_available() -> bool:
    """True when PyAV can be imported, i.e. the ``video`` extra is installed."""
    try:
        import av  # noqa: F401
    except Exception:
        return False
    return True


def even(n: int) -> int:
    """H.264 4:2:0 needs even dimensions; drop the odd row/column if any."""
    return int(n) - (int(n) % 2)


@dataclass(frozen=True)
class EncodedFrame:
    """One encoded access unit, ready for :meth:`VrLink.send_frame`."""

    data: bytes
    keyframe: bool
    codec: proto.Codec = proto.Codec.H264
    width: int = 0
    height: int = 0


class H264Encoder:
    """A single low-latency H.264 encoder, one stream, Annex-B output."""

    def __init__(self, width: int, height: int, *, bitrate_kbps: int = 8000,
                 fps: int = 30, gop: int = 30, preset: str = "veryfast"):
        if even(width) < 2 or even(height) < 2:
            raise ValueError(f"cannot encode a {width}x{height} frame")
        try:
            import av
        except Exception as exc:  # pragma: no cover - optional dependency
            raise VideoUnavailable(
                "H.264 encoding needs PyAV: pip install 'vrlink[video]'"
            ) from exc
        self._av = av
        self.width, self.height = even(width), even(height)
        self.bitrate_kbps = int(bitrate_kbps)
        self.fps = max(1, int(fps))
        self.gop = max(1, int(gop))
        self.preset = preset
        self.frames_encoded = 0
        self.keyframes = 0
        self._pts = 0
        try:
            self._ctx = self._open()
        except Exception as exc:
            raise VideoUnavailable(f"H.264 encoder unavailable: {exc}") from exc

    # -- setup ---------------------------------------------------------- #
    def _open(self):
        av = self._av
        ctx = av.CodecContext.create("libx264", "w")
        ctx.width, ctx.height = self.width, self.height
        ctx.pix_fmt = "yuv420p"
        ctx.time_base = Fraction(1, self.fps)
        ctx.framerate = Fraction(self.fps, 1)
        ctx.bit_rate = self.bitrate_kbps * 1000
        ctx.gop_size = self.gop
        ctx.max_b_frames = 0
        # zerolatency: no lookahead, one access unit out per frame in.
        ctx.options = {"preset": self.preset, "tune": "zerolatency"}
        ctx.open()
        return ctx

    # -- encoding ------------------------------------------------------- #
    def encode(self, rgb, *, keyframe: bool = False) -> Optional[EncodedFrame]:
        """Encode one RGB24 frame (``H x W x 3``).

        Returns ``None`` when the encoder produced no packet (it can buffer the
        first frames), so callers must handle "nothing to send".
        """
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB, got shape {arr.shape}")
        if arr.shape[0] != self.height or arr.shape[1] != self.width:
            raise ValueError(
                f"encoder is {self.width}x{self.height}, "
                f"got {arr.shape[1]}x{arr.shape[0]}: rebuild it instead of resizing"
            )
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        frame = self._av.VideoFrame.from_ndarray(arr, format="rgb24")
        frame.pts = self._pts
        self._pts += 1
        if keyframe:
            frame.pict_type = self._av.video.frame.PictureType.I
        packets = self._ctx.encode(frame)
        if not packets:
            return None
        data = b"".join(bytes(p) for p in packets)
        is_key = any(bool(getattr(p, "is_keyframe", False)) for p in packets)
        self.frames_encoded += 1
        if is_key:
            self.keyframes += 1
        return EncodedFrame(data=data, keyframe=is_key,
                            width=self.width, height=self.height)

    def flush(self) -> List[EncodedFrame]:
        """Drain packets still buffered inside the encoder (at shutdown)."""
        out: List[EncodedFrame] = []
        try:
            for p in self._ctx.encode(None):
                out.append(EncodedFrame(
                    data=bytes(p),
                    keyframe=bool(getattr(p, "is_keyframe", False)),
                    width=self.width, height=self.height))
        except Exception as exc:  # pragma: no cover - best effort
            log.debug("encoder flush: %s", exc)
        return out


def make_encoder(cfg, *, width: Optional[int] = None,
                 height: Optional[int] = None) -> Optional[H264Encoder]:
    """Build the display encoder the config asks for, or ``None`` for raw RGB.

    ``cfg`` is an :class:`~vrlink.shared.config.AppConfig`; only the ``network``
    and ``display``/``render`` sections are read. ``width``/``height`` override
    the size derived from ``render.eye_width * 2``, which is what the app does
    when the actual composite is not what the config predicted. A missing PyAV
    is not an error: the caller simply keeps the raw path.
    """
    net = getattr(cfg, "network", None)
    codec = str(getattr(net, "video_codec", "raw") or "raw").lower()
    if codec in ("", "raw", "none"):
        return None
    if codec != "h264":
        raise ValueError(f"unsupported video_codec {codec!r}")
    render = getattr(cfg, "render", None)
    display = getattr(cfg, "display", None)
    width = even(width if width is not None
                 else 2 * int(getattr(render, "eye_width", 640)))
    height = even(height if height is not None
                  else int(getattr(render, "eye_height", 720)))
    try:
        return H264Encoder(
            width, height,
            bitrate_kbps=int(getattr(net, "h264_bitrate_kbps", 8000)),
            fps=int(getattr(display, "target_fps", 30)),
            gop=int(getattr(net, "h264_gop", 30)),
            preset=str(getattr(net, "h264_preset", "veryfast")),
        )
    except VideoUnavailable as exc:
        log.warning("H.264 requested but unavailable (%s); sending raw RGB", exc)
        return None


def decode_annexb(data: bytes) -> List[np.ndarray]:
    """Decode an Annex-B access unit back to RGB frames.

    Only the Mac uses this — in tests and in ``tools/audit_frames.py`` — to prove
    that what the encoder puts on the wire is decodable without the encoder's own
    state. It is the same check the phone's ``MediaCodec`` performs.
    """
    import av  # raises ImportError when the extra is missing, as intended

    frames: List[np.ndarray] = []
    with av.open(io.BytesIO(data), format="h264") as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    return frames
