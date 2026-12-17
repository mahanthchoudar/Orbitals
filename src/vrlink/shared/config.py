"""Configuration with sane, hardware-accurate defaults.

Defaults encode the *verified* Samsung Galaxy M06 / M06 5G characteristics
(see ``docs/HARDWARE.md``) and the 720p / 30 FPS low-latency target. Every
value can be overridden by a JSON file or an environment variable.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional


@dataclass
class NetworkConfig:
    bind_host: str = "0.0.0.0"
    bind_port: int = 47777
    phone_host: Optional[str] = None       # None => learn from first valid packet
    phone_port: int = 47778
    require_auth: bool = True
    encrypt: bool = False                   # AES-CTR (see networking/security.py)
    heartbeat_ms: int = 500
    session_timeout_ms: int = 3000
    max_datagram: int = 9216                # what macOS will actually send (not 65507)
    socket_rcvbuf: int = 4 * 1024 * 1024
    socket_sndbuf: int = 4 * 1024 * 1024
    #: Display-stream payload format. ``raw`` ships RGB pixels: simple, but
    #: 2.76 MB per 1280x720 frame, which no Wi-Fi link carries at 30 FPS.
    #: ``h264`` encodes with PyAV (the ``video`` extra) and needs the phone's
    #: MediaCodec decoder, which already exists. Raw is the default so a
    #: checkout without the extra still runs.
    video_codec: str = "raw"                # raw | h264
    h264_bitrate_kbps: int = 8000
    h264_gop: int = 30                     # keyframe interval, in frames
    #: Send each display-video fragment this many times. Packet loss costs a
    #: whole H.264 frame; two copies cut the discarded-frame rate roughly
    #: quadratically for 2x the downstream bitrate, which is only worth it on a
    #: link with spare airtime.
    video_fragment_copies: int = 1
    h264_preset: str = "veryfast"


@dataclass
class TrackingConfig:
    backend: str = "auto"                   # auto | arcore | mac_vio | imu_only
    imu_rate_hz: int = 200
    ahrs_kp: float = 1.5                    # gravity-correction gain
    ahrs_ki: float = 0.005                  # gyro-bias integral gain
    accel_reject_g: float = 0.35            # reject accel windows dominated by motion
    use_magnetometer: bool = False          # noisy indoors; opt-in only
    mag_declination_deg: float = 0.0
    vio_rate_hz: int = 15                   # keyframe rate for Mac-side VIO
    vio_min_features: int = 24
    vio_ransac_iterations: int = 500
    vio_ransac_threshold_px: float = 2.5
    zero_velocity_update: bool = True
    prediction_horizon_ms: float = 25.0
    max_position_jump_m: float = 0.75       # sanity gate on re-localisation
    origin_reset_gap_ms: int = 500          # treated as a new session if longer


@dataclass
class GestureConfig:
    source: str = "mock"                    # mock | mediapipe | phone
    min_detection_confidence: float = 0.6
    pinch_on_threshold: float = 0.35        # fraction of palm width
    pinch_off_threshold: float = 0.55       # hysteresis
    grab_hold_ms: int = 120
    rotate_deadzone_rad: float = 0.08
    smoothing: float = 0.45
    two_hand_enabled: bool = True


@dataclass
class DisplayConfig:
    """Verified Samsung Galaxy M06 display + DIY headset optics."""

    panel_width_px: int = 1600              # 1600 x 720 lands as 720 x 1600
    panel_height_px: int = 720
    panel_size_mm: float = 165.0            # 6.74" diagonal -> ~165 mm x 74 mm
    panel_height_mm: float = 74.0
    refresh_hz: int = 90                    # 90 Hz panel, 30 FPS target leaves headroom
    target_fps: int = 30
    per_eye_width_px: int = 640
    per_eye_height_px: int = 720
    ipd_mm: float = 63.0                    # interpupillary distance
    lens_eye_to_screen_mm: float = 45.0
    lens_fov_deg: float = 90.0
    lens_distortion_k: tuple = (0.22, 0.10)  # barrel k1, k2
    chromatic_aberration: float = 0.006


@dataclass
class RenderConfig:
    backend: str = "software"               # software | blender | null
    blender_host: str = "127.0.0.1"
    blender_port: int = 47790
    eye_width: int = 640
    eye_height: int = 720
    near_clip: float = 0.05
    far_clip: float = 200.0
    background: tuple = (0.05, 0.06, 0.09)
    camera_passthrough: bool = True         # draw the phone camera behind the scene
    drop_stale_ms: float = 90.0             # frames older than this are dropped
    vsync: bool = False
    # Blender quality knobs, sent with every render request. At 640x720 each
    # Eevee sample costs ~7.8 ms per eye and shadows roughly double the frame
    # (measured: 8 samples + shadows 106 ms/eye, 2 samples without 37 ms/eye).
    # ``blender_engine = "workbench"`` is ~12 ms/eye but draws no materials or
    # lights. Measure before changing: ``tools/audit_frames.py``.
    blender_samples: int = 2
    blender_shadows: bool = False
    blender_engine: str = "eevee"           # eevee | workbench
    blender_antialias: bool = True          # Workbench only
    #: zlib on the Mac<->Blender hop. That hop is loopback, and compressing
    #: 1.8 MB per eye measured ~9 ms while the link itself moves the frame in
    #: ~1 ms, so it is off by default. Turn it on only if the bridge ever runs
    #: over a network.
    blender_compress: bool = False


@dataclass
class AppConfig:
    network: NetworkConfig = field(default_factory=NetworkConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    log_level: str = "INFO"
    log_json: bool = False
    simulate: bool = False

    # -- (de)serialisation ---------------------------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "AppConfig":
        cfg = AppConfig()
        for section in ("network", "tracking", "gesture", "display", "render"):
            sub = d.get(section)
            if isinstance(sub, dict):
                target = getattr(cfg, section)
                valid = {f for f in target.__dataclass_fields__}
                for k, v in sub.items():
                    if k in valid:
                        setattr(target, k, v)
        for k in ("log_level", "log_json", "simulate"):
            if k in d:
                setattr(cfg, k, d[k])
        return cfg

    @staticmethod
    def load(path: Optional[str] = None) -> "AppConfig":
        cfg = AppConfig()
        candidate = path or os.environ.get("VRLINK_CONFIG")
        if candidate and os.path.exists(candidate):
            with open(candidate, "r", encoding="utf-8") as fh:
                cfg = AppConfig.from_dict(json.load(fh))
        return cfg

    def validate(self) -> None:
        d, r = self.display, self.render
        if r.eye_width * 2 > d.panel_width_px:
            raise ValueError(
                f"two eyes ({r.eye_width * 2}px) exceed panel width "
                f"({d.panel_width_px}px)"
            )
        if r.eye_height > d.panel_height_px:
            raise ValueError("eye height exceeds panel height")
        if not (1 <= d.target_fps <= d.refresh_hz):
            raise ValueError("target_fps must be between 1 and the panel refresh rate")
        if self.network.bind_port == self.network.phone_port:
            raise ValueError("Mac and phone ports must differ")
        if r.blender_samples < 1:
            raise ValueError("render.blender_samples must be at least 1")
        if r.blender_engine not in ("eevee", "workbench", "auto"):
            raise ValueError("render.blender_engine must be eevee, workbench or auto")
        if self.network.video_codec not in ("raw", "h264"):
            raise ValueError("network.video_codec must be raw or h264")
        if self.network.h264_bitrate_kbps < 100:
            raise ValueError("network.h264_bitrate_kbps is implausibly low")
        if self.network.h264_gop < 1:
            raise ValueError("network.h264_gop must be at least 1")


def load(path: Optional[str] = None) -> AppConfig:
    cfg = AppConfig.load(path)
    cfg.validate()
    return cfg
