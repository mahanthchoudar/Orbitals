"""The Mac application: the main computer of the system.

Responsibilities (exactly the ones the architecture assigns to the Mac):

* receive pose / IMU / camera / gesture data from the phone,
* run 6DoF tracking (or consume ARCore poses),
* run the 3D scene, physics and interaction,
* render both eyes and hand the stereo frame to the networking layer,
* log, measure and report performance.

The app is deliberately thin glue. Every hard part lives in its own module and
depends on interfaces, not on this file.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from ..gestures.recognizer import GestureEvent, GestureRecognizer, GestureType
from ..gestures.trackers import HandTracker, PhoneSideHandTracker, make_tracker
from ..networking.link import Callbacks, VrLink
from ..networking.security import Handshake, PairingCode
from ..networking.video import make_encoder
from ..networking.session import Session
from ..networking.transport import SocketTransport, Transport
from ..renderer import RendererUnavailable, make_renderer
from ..shared import protocol as proto
from ..shared.config import AppConfig, load as load_config
from ..shared.logging_setup import RateMeter, configure, get_logger
from ..shared.mathx import Quaternion, Vec3, quat_from_ypr
from ..shared.pose import Pose
from ..spatial.interaction import InteractionManager
from ..spatial.physics import PhysicsWorld
from ..spatial.scene import Scene
from ..tracking import make_backend
from ..tracking.backends import TrackingBackend, TrackingStatus
from ..tracking.calibration import Calibration, Calibrator
from ..tracking.imu import ImuSample
from ..vr.lens import LensModel
from ..vr.pipeline import FramePipeline
from .scene_builder import build_demo_scene
from ..networking.mac_render_return import MacRenderReturnPipeline, RenderReturnConfig
from ..networking.timestamp_sync import MacTimestampSync

log = get_logger("app.mac")


@dataclass
class AppStats:
    frames: int = 0
    gestures: int = 0
    actions: int = 0
    pose_updates: int = 0
    imu_samples: int = 0
    frames_sent: int = 0
    frame_datagrams: int = 0
    frames_encoded: int = 0
    encode_ms: float = 0.0
    decode_ms: float = 0.0
    camera_frames: int = 0
    camera_decoded: int = 0
    vio_ms: float = 0.0
    dropped: int = 0
    started_s: float = field(default_factory=time.monotonic)

    def uptime(self) -> float:
        return time.monotonic() - self.started_s


class MacApplication:
    #: Distance from the eyes to the centre of the object cluster when a
    #: session starts. The cluster spans ~2.7 m, so this frames all of it.
    SESSION_CENTRE_DISTANCE_M = 2.6
    """Owns the frame loop and the state that spans subsystems."""

    def __init__(self, cfg: AppConfig, *, renderer: Optional[str] = None,
                 tracking: Optional[str] = None, gestures: Optional[str] = None,
                 link: Optional[VrLink] = None, physics_enabled: bool = True,
                 lens: Optional[LensModel] = None, K: Optional[np.ndarray] = None,
                 backend: Optional[TrackingBackend] = None,
                 strict_renderer: bool = False):
        self.cfg = cfg
        self.scene, self.physics, self.targets = build_demo_scene(
            with_physics=physics_enabled)
        self.renderer = make_renderer(renderer or cfg.render.backend, cfg=cfg.render,
                                      strict=strict_renderer)
        if self.renderer.name == "blender-loopback":
            log.warning(
                "Blender bridge unavailable; rendering with the software "
                "rasteriser (backend=blender-loopback). Start the add-on or the "
                "headless worker for Eevee, or pass --strict-renderer to fail "
                "instead of degrading.")
        self.tracking: TrackingBackend = backend or make_backend(
            tracking or ("simulated" if cfg.simulate else cfg.tracking.backend),
            K=K, cfg=cfg.tracking,
            simulator_kwargs={"relocalize_every_s": 0.0},
        )
        self.gesture_source = gestures or cfg.gesture.source
        self.tracker: HandTracker = make_tracker(self.gesture_source)
        self.recognizer = GestureRecognizer(
            pinch_on=cfg.gesture.pinch_on_threshold,
            pinch_off=cfg.gesture.pinch_off_threshold,
            grab_hold_ms=cfg.gesture.grab_hold_ms,
            rotate_deadzone_rad=cfg.gesture.rotate_deadzone_rad,
            two_hand_enabled=cfg.gesture.two_hand_enabled,
        )
        self.interaction = InteractionManager(self.scene)
        self.pipeline = FramePipeline(cfg, self.scene, self.renderer, self.tracking,
                                      lens=lens)
        # H.264 for the display stream when ``network.video_codec`` asks for it.
        # ``None`` means the raw-RGB path, which is what runs without PyAV.
        self.encoder = make_encoder(cfg)
        self.calibrator = Calibrator()
        self.calibrated = False
        #: Session-start recentre. Every new session puts the object cluster in
        #: the middle of the first frame, whatever direction the phone happened
        #: to be facing when it connected. The offset is a camera translation
        #: only, so head rotation still maps 1:1 to the real world.
        self._session_offset: Optional[Vec3] = None
        self._center_pending = False
        self.link = link
        self.stats = AppStats()
        self.rate = RateMeter()
        self.running = False
        self.last_pose = Pose()
        self.pose_rate = RateMeter()
        self.last_stats_tx = 0.0
        self.recent_actions: List[str] = []
        self._phone_landmarks: Optional[PhoneSideHandTracker] = None
        #: Header + persistent decoder for the phone's camera stream. Opening a
        #: new container per frame (the old behaviour) re-parsed SPS/PPS every
        #: time and, worse, referenced ``BytesIO`` without importing it, so the
        #: Mac silently never decoded an H.264 camera frame.
        self._pending_frame_header: Optional[Dict] = None
        self._camera_decoder = None
        #: Consecutive camera frames that decoded to nothing. FFmpeg does not
        #: raise when a lost reference picture breaks the chain; it just stops
        #: emitting frames, so without this the passthrough stays black. A
        #: keyframe arrives every second and is self-contained, so rebuild
        #: there and resume.
        self._camera_misses = 0
        self._camera_first_logged = False
        self._camera_error_logged = False
        self._last_vio_s = 0.0
        #: Decode + VIO run on their own thread. They cost more than a camera
        #: frame period, so doing them on the render thread collapsed the
        #: stream to <1 fps and the phone timed out mid-session.
        self._camera_queue: "queue.Queue" = queue.Queue(maxsize=1)
        self._camera_thread: Optional[threading.Thread] = None
        self._closing = False
        self._pending_hands_image = None
        self._camera_image = None       # newest decoded frame, for passthrough
        self._hands_lock = threading.Lock()
        if isinstance(self.tracker, PhoneSideHandTracker):
            self._phone_landmarks = self.tracker
        if link is not None:
            self.bind_link(link)

        # Render return pipeline (Mac -> Phone)
        self._render_return: Optional[MacRenderReturnPipeline] = None
        self._render_return_config = RenderReturnConfig(
            width=640,
            height=360,
            target_fps=30,
            bitrate_kbps=8000,
        )
        self._timestamp_sync: Optional[MacTimestampSync] = None

        # Initialize render return pipeline and timestamp sync
        self._render_return = MacRenderReturnPipeline(self._render_return_config)
        self._timestamp_sync = MacTimestampSync(self.link.transport) if link else None

    # ------------------------------------------------------------------ #
    # Networking glue
    # ------------------------------------------------------------------ #
    def bind_link(self, link: VrLink) -> None:
        link.cb = Callbacks(
            on_pose=self.on_pose_packet,
            on_imu=self.on_imu_batch,
            on_gesture=self.on_gesture_packet,
            on_hand_landmarks=self.on_landmarks,
            on_camera_frame=self.on_camera_frame,
            on_camera_header=self.on_camera_header,
            on_connected=self.on_connected,
            on_timeout=self.on_timeout,
            on_error=self.on_error,
        )
        link.control_handlers.update({
            "calibrate": self.cmd_calibrate,
            "reset_origin": self.cmd_reset_origin,
            "set_tracking": self.cmd_set_tracking,
            "shutdown": lambda p: self.stop(),
        })

    def on_connected(self, addr) -> None:
        log.info("phone connected from %s", addr)
        self._center_pending = True

    def on_timeout(self) -> None:
        log.warning("phone link timed out; waiting for reconnect")
        # The next session starts wherever the user is then looking.
        self._center_pending = True
        self.interaction.release_all()
        self.tracking.status = TrackingStatus.LOST

    def on_error(self, message: str) -> None:
        log.warning("link error: %s", message)

    def on_pose_packet(self, payload: Dict, addr) -> None:
        self.stats.pose_updates += 1
        self.tracking.on_pose_packet(payload)
        self.pose_rate.tick()

    def on_imu_batch(self, samples: List[Dict], addr) -> None:
        self.stats.imu_samples += len(samples)
        for s in samples:
            # Android sensor axes (portrait): X=East/right, Y=North/up, Z=out of screen
            # Phone in LANDSCAPE (home button right): rotate 90° CW around Z
            # - Android X (was -Y in portrait) -> VR world -Y (down), so flip to +Y
            # - Android Y (was +X in portrait) -> VR world +X (right)
            # - Android Z (was +Z in portrait) -> VR world -Z (forward)
            a_raw = np.array(s["accel"], dtype=float)
            g_raw = np.array(s["gyro"], dtype=float)
            # Remap: (ax, ay, az) -> (-ay, ax, -az) for landscape VR (home right)
            vec = np.array([-a_raw[1], a_raw[0], -a_raw[2]], dtype=float)
            gyr = np.array([-g_raw[1], g_raw[0], -g_raw[2]], dtype=float)
            self.tracking.on_imu(ImuSample(int(s["t_ns"]), vec, gyr))

    def on_camera_header(self, header: Dict, addr) -> None:
        self._pending_frame_header = header
        # Proactively start camera worker when first header arrives
        self._ensure_camera_worker()
        log.debug("Camera header received, worker ensured")

    def on_camera_frame(self, payload: bytes, addr) -> None:
        header = getattr(self, "_pending_frame_header", None)
        if header is None:
            return
        # Decode + VIO cost far more than one camera frame period. Processing
        # all 30 fps inside a single poll() starved the render loop for seconds
        # and made the phone time out. Throttle to the configured VIO rate.
        now_s = time.monotonic()
        min_interval = 1.0 / max(1.0, float(self.cfg.tracking.vio_rate_hz))
        if now_s - self._last_vio_s < min_interval:
            return
        self._last_vio_s = now_s
        self._ensure_camera_worker()
        # Keep only the newest frame: VIO is slower than the camera, and stale
        # images would only add latency to a pose that is already superseded.
        try:
            self._camera_queue.put_nowait((payload, header))
        except queue.Full:
            try:
                self._camera_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._camera_queue.put_nowait((payload, header))
            except queue.Full:
                pass
        log.debug("Camera frame queued, queue size: %d", self._camera_queue.qsize())
        log.debug("Camera frame queued, queue size: %d", self._camera_queue.qsize())

    def _ensure_camera_worker(self) -> None:
        if self._camera_thread is not None and self._camera_thread.is_alive():
            return
        self._camera_thread = threading.Thread(
            target=self._camera_worker, name="vrlink-camera-vio", daemon=True)
        self._camera_thread.start()
        log.info("Camera worker thread started, queue size: %d", self._camera_queue.qsize())
        # Process any pending frames immediately
        time.sleep(0.1)

    def _camera_worker(self) -> None:
        log.info("Camera worker started, waiting for frames...")
        while not self._closing:
            try:
                item = self._camera_queue.get(timeout=1.0)
                if item is None:
                    break
                payload, header = item
                t0 = time.perf_counter()
                try:
                    image = self._decode_camera_frame(payload, header)
                except Exception as exc:  # keep the worker alive on decoder faults
                    if not self._camera_error_logged:
                        self._camera_error_logged = True
                        log.warning("camera decode crashed (%s); continuing", exc)
                    image = None
                self.stats.decode_ms = (time.perf_counter() - t0) * 1000.0
                self.stats.camera_frames += 1
                if image is None:
                    continue
                self.stats.camera_decoded += 1
                if not self._camera_first_logged:
                    self._camera_first_logged = True
                    mean = image.reshape(-1, image.shape[2]).mean(axis=0).round(1)
                    log.info("camera frame decoded: %dx%d mean_rgb=%s — VIO input is live",
                             image.shape[1], image.shape[0], mean.tolist())
                t_vio = time.perf_counter()
                try:
                    self.tracking.on_camera(image, 1.0 / max(1, self.cfg.tracking.vio_rate_hz))
                    log.debug("VIO on_camera called, status=%s", self.tracking.status)
                except Exception as exc:  # a VO failure must not kill tracking forever
                    log.debug("VIO step failed: %s", exc)
                ms = (time.perf_counter() - t_vio) * 1000.0
                self.stats.vio_ms = 0.9 * self.stats.vio_ms + 0.1 * ms if self.stats.vio_ms else ms
                # Hand detection mutates the scene, so it stays on the frame loop;
                # this slot hands the newest image over without a queue backlog.
                with self._hands_lock:
                    self._pending_hands_image = image
                    self._camera_image = image

                # Update timestamp sync with camera frame
                if self._timestamp_sync:
                    capture_ns = int(header.get("timestamp_ns", 0)) if header else time.time_ns()
                    self._timestamp_sync.handle_camera_frame(capture_ns)
            except queue.Empty:
                continue

    def _decode_camera_frame(self, payload: bytes, header: Dict):
        """Decode a raw YUV/RGB camera frame, or ``None`` if format unsupported.

        Supports raw YUV420 and RGB888 uncompressed formats. No compression.
        """
        codec = header.get("codec")
        w, h = int(header.get("width", 0)), int(header.get("height", 0))
        if codec == proto.Codec.RAW_RGB:
            # Expect RGB888: 3 bytes per pixel
            expected = w * h * 3
            if len(payload) >= expected:
                return np.frombuffer(payload[:expected], dtype=np.uint8).reshape(h, w, 3)
            else:
                log.debug("RAW_RGB payload too small: %d < %d", len(payload), expected)
                return None
        elif codec == proto.Codec.YUV420:
            # YUV420: Y plane (W x H) + UV interleaved (W/2 x H/2 x 2)
            # Total size = 1.5 * W * H
            expected = (w * h * 3) // 2
            if len(payload) >= expected:
                # Convert YUV420 to RGB for VIO and display
                return self._yuv420_to_rgb(payload, w, h)
            else:
                log.debug("YUV420 payload too small: %d < %d", len(payload), expected)
                return None
        elif codec == proto.Codec.JPEG:
            try:
                from PIL import Image  # type: ignore

                return np.asarray(Image.open(BytesIO(payload)).convert("RGB"))
            except Exception as exc:  # pragma: no cover - optional dependency
                log.debug("JPEG decode unavailable: %s", exc)
                return None
        else:
            log.debug("unsupported camera codec %s", codec)
            return None

    def _yuv420_to_rgb(self, payload: bytes, w: int, h: int):
        """Convert raw YUV420 (Y + interleaved UV) payload to RGB numpy array.

        Expected payload layout: Y plane (W*H) followed by interleaved UV (W/2 * H/2 * 2).
        Total size = W*H + W/2*H/2*2 = 1.5 * W * H bytes.
        """
        y_size = w * h
        uv_size = (w // 2) * (h // 2) * 2
        total = y_size + (w // 2) * (h // 2) * 2

        # Convert using numpy (fast path)
        yuv = np.frombuffer(payload, dtype=np.uint8)
        y = yuv[:w*h].reshape(h, w)
        uv = yuv[w*h:].reshape(h//2, w//2, 2)

        # Convert YUV420 to RGB using BT.601 conversion
        # YUV -> RGB conversion matrix (BT.601)
        # R = Y + 1.402 * (V - 128)
        # G = Y - 0.344 * (U - 128) - 0.714 * (V - 128)
        # B = Y + 1.772 * (U - 128)

        # Upsample UV to full resolution
        uv_upsampled = np.repeat(np.repeat(uv, 2, axis=0), 2, axis=1)
        u = uv_upsampled[:, :, 0].astype(np.float32) - 128
        v = uv_upsampled[:, :, 1].astype(np.float32) - 128
        y_float = y.astype(np.float32)

        r = np.clip(y_float + 1.402 * v, 0, 255).astype(np.uint8)
        g = np.clip(y_float - 0.344 * u - 0.714 * v, 0, 255).astype(np.uint8)
        b = np.clip(y_float + 1.772 * u, 0, 255).astype(np.uint8)

        return np.stack([r, g, b], axis=2)

    def _rgb_to_yuv420(self, rgb: np.ndarray) -> bytes:
        """Convert RGB numpy array to raw YUV420 payload (for testing).

        Args:
            rgb: RGB image (H, W, 3), uint8

        Returns:
            YUV420 payload bytes (Y plane + interleaved UV)
        """
        h, w = rgb.shape[:2]
        r = rgb[:, :, 0].astype(np.float32)
        g = rgb[:, :, 1].astype(np.float32)
        b = rgb[:, :, 2].astype(np.float32)

        # RGB -> YUV (BT.601)
        y = np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0, 255).astype(np.uint8)
        u = np.clip(-0.1687 * r - 0.3313 * g + 0.5 * b + 128, 0, 255).astype(np.uint8)
        v = np.clip(0.5 * r - 0.4187 * g - 0.0813 * b + 128, 0, 255).astype(np.uint8)

        # Downsample UV by 2x
        u_ds = u[::2, ::2]
        v_ds = v[::2, ::2]

        # Interleave UV
        uv = np.stack([u_ds, v_ds], axis=2)

        # Pack Y + UV
        yuv = np.concatenate([y.flatten(), uv.flatten()])
        return yuv.tobytes()

    def on_gesture_packet(self, payload: Dict, addr) -> None:
        self.stats.gestures += 1
        events = [GestureEvent(
            type=GestureType(payload["name"]) if payload["name"] in
            {t.value for t in GestureType} else GestureType.NONE,
            hand="right" if payload.get("hand", 0) == 0 else "left",
            confidence=float(payload.get("confidence", 1.0)),
            position_norm=np.asarray(payload["position"], dtype=float),
            roll=float(payload.get("extra", 0.0)),
        )]
        self._apply(events)

    def on_landmarks(self, payload: bytes, addr) -> None:
        if self._phone_landmarks is not None:
            self._phone_landmarks.submit(payload, time.time_ns())

    # ------------------------------------------------------------------ #
    # Controls
    # ------------------------------------------------------------------ #
    def cmd_calibrate(self, payload: Dict) -> None:
        pose = self.tracking.update(now_ns=time.time_ns())
        done = self.calibrator.add_pose(pose)
        if done:
            self.tracking.set_calibration(self.calibrator.finalize())
            self.calibrated = True
            log.info("calibration complete: %s",
                     self.tracking.calibration.notes)
            if self.link:
                self.link.send_control("calibrated",
                                       drift=self.tracking.calibration.drift_m)

    def _recenter_view(self, pose: Pose) -> None:
        """Put the object cluster in the middle of the view for a new session.

        The scene's objects are authored around eye height at a fixed spot in
        the world; the phone, however, connects while pointing wherever it was
        held, and the Mac VIO origin is wherever it booted. Translating the
        camera so the cluster sits on the current view axis means the first
        frame of every session contains the objects, without moving the scene
        (and so without disturbing physics or interaction).
        """
        targets = [n for n in self.scene.root.children
                   if n.geometry is not None and "environment" not in n.tags]
        if not targets:
            self._center_pending = False
            return
        centre = np.mean([np.asarray(n.position, dtype=float) for n in targets], axis=0)
        forward = pose.orientation.rotate(Vec3(0.0, 0.0, -1.0))
        desired = Vec3.from_array(centre) - forward * self.SESSION_CENTRE_DISTANCE_M
        self._session_offset = desired - pose.position
        self._center_pending = False
        log.info("session recentre: object cluster centred %.1f m ahead",
                 self.SESSION_CENTRE_DISTANCE_M)

    def cmd_reset_origin(self, payload: Dict) -> None:
        self.calibrator.reset()
        self.calibrated = False
        pose = self.tracking.update(now_ns=time.time_ns())
        self.tracking.set_calibration(Calibration(origin=pose, valid=True))
        log.info("world origin reset")

    def cmd_set_tracking(self, payload: Dict) -> None:
        mode = payload.get("mode", "auto")
        log.info("switching tracking backend to %s", mode)
        self.tracking = make_backend(mode, cfg=self.cfg.tracking)
        self.pipeline.tracking = self.tracking

    def stop(self) -> None:
        self.running = False
        self._closing = True
        try:
            self._camera_queue.put_nowait(None)
        except queue.Full:
            try:
                self._camera_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._camera_queue.put_nowait(None)
            except queue.Full:
                pass

    # ------------------------------------------------------------------ #
    # Frame loop
    # ------------------------------------------------------------------ #
    def _process_hands(self, hands) -> List[GestureEvent]:
        events = self.recognizer.update(hands)
        if events:
            self._apply(events)
        return events

    def _apply(self, events: List[GestureEvent]) -> List[str]:
        head = self.pipeline.last_head_pose
        actions = self.interaction.update(events, head)
        self.stats.gestures += len(events)
        if actions:
            self.stats.actions += len(actions)
            self.recent_actions.extend(actions)
            self.recent_actions = self.recent_actions[-50:]
            if self.physics is not None:
                for node in self.interaction.grabbed_nodes():
                    self.physics.sync_kinematic(node, True)
        return actions

    def step(self, dt: Optional[float] = None) -> Optional[object]:
        """One iteration: track -> gesture -> physics -> render -> send."""
        now_ns = time.time_ns()
        period = 1.0 / max(1, self.cfg.display.target_fps)
        dt = period if dt is None else dt

        # 1. tracking
        pose = self.tracking.update(now_ns=now_ns)
        if self._center_pending:
            self._recenter_view(pose)
        if self._session_offset is not None:
            pose = Pose(pose.position + self._session_offset, pose.orientation,
                        pose.frame, pose.timestamp_ns, pose.confidence)
        self.last_pose = pose
        if not self.calibrated:
            self.calibrator.add_pose(pose)

        # 2. gestures (local source)
        if self._phone_landmarks is None:
            image = None
            with self._hands_lock:
                if self._pending_hands_image is not None:
                    image = self._pending_hands_image
                    self._pending_hands_image = None
            hands = (self.tracker.detect(image, now_ns) if image is not None
                     else self.tracker.detect(timestamp_ns=now_ns))
            self._process_hands(hands)

        # 3. physics
        if self.physics is not None:
            self.physics.step(dt)

        # 4. scene animation
        self.scene.update(dt)

        # 5. render -- the phone camera becomes the passthrough backdrop, with
        # the scene composited over it. Without this the panel shows only the
        # flat render background colour, which reads as a black screen.
        backdrop = None
        if self.cfg.render.camera_passthrough:
            with self._hands_lock:
                backdrop = self._camera_image
        frame = self.pipeline.render_frame(pose, timestamp_ns=now_ns,
                                           background_image=backdrop)
        if frame is None:
            self.stats.dropped += 1
            return None
        self.stats.frames += 1
        self.rate.tick()

        # 6. send to the phone
        self._send_frame(frame)
        return frame

    def _send_frame(self, frame) -> None:
        if self.link is None or not self.link.session.is_alive():
            return
        composite = frame.composite()
        # pts_ns carries the capture time of the pose this frame was rendered
        # from, so the phone can measure true sensor->photon latency. It must be
        # an int64 field: nanosecond epoch timestamps do not fit float32.
        pose_ts = int(self.last_pose.timestamp_ns or frame.timestamp_ns)
        payload, codec, keyframe = self._encode(composite)
        if payload is None:
            # The encoder buffered this frame; it will leave with the next one.
            return
        # send_frame fragments the payload: a full-resolution composite is far
        # larger than one UDP datagram, and a single-datagram send would fail
        # with EMSGSIZE while looking like it worked. H.264 access units are
        # fragmented the same way, which is why the header carries the codec.
        # H.264 goes out in 1200-byte fragments, not the 9 KB safe maximum: a
        # 9 KB datagram is split into ~7 IP fragments on Wi-Fi, so losing any
        # one of them loses the whole datagram. Measured at the phone with 9 KB
        # chunks: ~45% of datagrams missing, which discarded most keyframes and
        # froze the display. MTU-sized fragments lose far less and duplicate
        # cleanly. Raw RGB keeps the 9 KB chunk: it is far larger, and thousands
        # of tiny fragments would be lost as a whole almost every frame.
        chunk = 1200 if codec == proto.Codec.H264 else None
        self.stats.frame_datagrams += self.link.send_frame(
            payload,
            width=composite.shape[1], height=composite.shape[0],
            codec=codec, pts_ns=pose_ts, keyframe=keyframe,
            copies=self.cfg.network.video_fragment_copies,
            max_chunk=chunk)
        self.stats.frames_sent += 1

        # Submit to render return pipeline (Mac -> Phone)
        if self._render_return and self._render_return.is_running():
            self._render_return.submit_frame(
                composite,
                timestamp_ns=pose_ts,
                frame_id=self.stats.frames_sent
            )

    def _encode(self, composite):
        """Composite RGB -> ``(payload, codec, keyframe)``.

        Without an encoder this is the raw path. With one, the payload is an
        H.264 access unit. An encode failure falls back to raw for that single
        frame instead of dropping it, and a frame whose size the encoder was not
        built for rebuilds it — the two failure modes that would otherwise show
        up as a black headset.
        """
        encoder = self.encoder
        if encoder is None:
            return composite.tobytes(), proto.Codec.RAW_RGB, True
        h, w = int(composite.shape[0]), int(composite.shape[1])
        if w % 2 or h % 2:
            # H.264 4:2:0 cannot represent an odd frame; do not silently crop it
            # and let the phone decode at the wrong aspect ratio.
            return composite.tobytes(), proto.Codec.RAW_RGB, True
        if (encoder.width, encoder.height) != (w, h):
            log.info("H.264 encoder rebuilt for %dx%d", w, h)
            self.encoder = encoder = make_encoder(self.cfg, width=w, height=h)
            if encoder is None:
                return composite.tobytes(), proto.Codec.RAW_RGB, True
        t0 = time.perf_counter()
        try:
            encoded = encoder.encode(composite)
        except Exception as exc:
            log.warning("H.264 encode failed (%s); sending raw for this frame", exc)
            return composite.tobytes(), proto.Codec.RAW_RGB, True
        self.stats.encode_ms = (time.perf_counter() - t0) * 1000.0
        if encoded is None:
            return None, proto.Codec.RAW_RGB, False
        self.stats.frames_encoded += 1
        return encoded.data, encoded.codec, encoded.keyframe

    def run(self, *, max_frames: Optional[int] = None,
            duration_s: Optional[float] = None,
            on_frame: Optional[Callable] = None,
            stats_every_s: float = 2.0) -> AppStats:
        self.running = True
        start = time.monotonic()
        period = 1.0 / max(1, self.cfg.display.target_fps)
        next_tick = time.monotonic()
        last_stats = start
        log.info("Mac application running: renderer=%s tracking=%s gestures=%s",
                 self.renderer.name, self.tracking.name, self.gesture_source)
        while self.running:
            if self.link is not None:
                # Bounded: a huge poll budget lets a burst of media packets run
                # for seconds before the loop renders anything.
                self.link.poll(max_packets=64)
                self.link.tick()
            frame = self.step()
            if on_frame and frame is not None:
                on_frame(frame)
            now = time.monotonic()
            if now - last_stats >= stats_every_s:
                last_stats = now
                self._log_stats(now - start)
            if max_frames is not None and self.stats.frames >= max_frames:
                break
            if duration_s is not None and (now - start) >= duration_s:
                break
            next_tick += period
            sleep = next_tick - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_tick = time.monotonic()  # we are behind; resync
        self.running = False
        return self.stats

    def _log_stats(self, elapsed: float) -> None:
        rep = self.pipeline.report()
        log.info(
            "frames=%d fps=%.1f actions=%d drops=%d cam=%d/%d vio=%.1fms | %s",
            self.stats.frames, self.stats.frames / max(1e-6, elapsed),
            self.stats.actions, self.stats.dropped,
            self.stats.camera_decoded, self.stats.camera_frames,
            self.stats.vio_ms,
            self.link.session.describe() if self.link else "no link",
        )

    def _on_render_frame_sent(self, frame_id: int, size_bytes: int) -> None:
        """Callback when a render frame is successfully sent to phone."""
        log.debug("Render frame %d sent (%d bytes)", frame_id, size_bytes)

    def _on_render_error(self, error: str) -> None:
        """Callback when render return pipeline encounters an error."""
        log.error("Render return pipeline error: %s", error)
        if self._render_return:
            self._render_return.stop()
            self._render_return = None

    def report(self) -> Dict:
        rep = self.pipeline.report()
        rep.update({
            "frames": self.stats.frames,
            "frames_sent": self.stats.frames_sent,
            "frame_datagrams": self.stats.frame_datagrams,
            "frames_encoded": self.stats.frames_encoded,
            "encode_ms": round(self.stats.encode_ms, 3),
            "camera_frames": self.stats.camera_frames,
            "camera_decoded": self.stats.camera_decoded,
            "vio_ms": round(self.stats.vio_ms, 3),
            "video_codec": "h264" if self.encoder is not None else "raw",
            "pose_updates": self.stats.pose_updates,
            "imu_samples": self.stats.imu_samples,
            "gestures": self.stats.gestures,
            "actions": self.stats.actions,
            "drops": self.stats.dropped,
            "tracking": {
                "backend": self.tracking.name,
                "status": self.tracking.status.name,
                "frames": self.tracking.stats.frames,
                "lost": self.tracking.stats.lost_frames,
                "relocalizations": self.tracking.stats.relocalizations,
                "position_jumps": self.tracking.stats.position_jumps,
            },
            "gesture_events": dict(self.recognizer.event_counts),
            "interaction": {
                "grabs": self.interaction.stats.grabs,
                "releases": self.interaction.stats.releases,
                "moves": self.interaction.stats.moves,
                "rotations": self.interaction.stats.rotations,
                "scales": self.interaction.stats.scales,
            },
        })
        if self.link is not None:
            rep["network"] = self.link.stats_snapshot()
        return rep


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vrlink-server",
                                description="Mac-side 6DoF VR server")
    p.add_argument("--config", default=None, help="JSON config file")
    p.add_argument("--renderer", default=None, choices=["software", "blender", "null"])
    p.add_argument("--tracking", default=None,
                   choices=["auto", "arcore", "mac_vio", "simulated", "imu_only"])
    p.add_argument("--gestures", default=None, choices=["mock", "mediapipe", "phone"])
    p.add_argument("--simulate", action="store_true",
                   help="run with no phone (synthetic tracking + hands)")
    p.add_argument("--frames", type=int, default=None, help="stop after N frames")
    p.add_argument("--seconds", type=float, default=None, help="stop after N seconds")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--no-auth", action="store_true")
    p.add_argument("--encrypt", action="store_true")
    p.add_argument("--pairing-code", default=None,
                   help="6-digit code; generated if omitted")
    p.add_argument("--log-level", default=None)
    p.add_argument("--json-logs", action="store_true")
    p.add_argument("--report", default=None, help="write a JSON report here")
    p.add_argument("--save-frame", default=None,
                   help="write the last composite image here (PNG, or PPM when Pillow is absent)")
    p.add_argument("--strict-renderer", action="store_true",
                   help="fail if the requested renderer is unreachable instead of "
                        "degrading to software")
    return p


def _security_from_args(args, cfg) -> tuple:
    """Resolve the CLI security flags against the config file.

    ``config/mac.blender-30fps.json`` asks for ``"encrypt": true`` and
    ``"require_auth": true`` in the file. Before this resolution existed only
    ``--encrypt``/``--no-auth`` were consulted, so the profile silently ran
    unencrypted despite what it said. The config is now authoritative unless a
    CLI flag overrides it.

    Returns ``(require_auth, encrypt)``.
    """
    net = getattr(cfg, "network", None)
    encrypt = bool(getattr(args, "encrypt", False) or getattr(net, "encrypt", False))
    require_auth = bool(getattr(net, "require_auth", True))
    if getattr(args, "no_auth", False):
        require_auth = False
    return require_auth, encrypt


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.port:
        cfg.network.bind_port = args.port
    if args.log_level:
        cfg.log_level = args.log_level
    if args.json_logs:
        cfg.log_json = True
    if args.simulate:
        cfg.simulate = True
    cfg.validate()
    configure(cfg.log_level, cfg.log_json)

    require_auth, encrypt = _security_from_args(args, cfg)

    link = None
    if not args.simulate:
        transport = SocketTransport(cfg.network.bind_host, cfg.network.bind_port,
                                    rcvbuf=cfg.network.socket_rcvbuf,
                                    sndbuf=cfg.network.socket_sndbuf)
        handshake = None
        if require_auth:
            code = PairingCode(args.pairing_code) if args.pairing_code else PairingCode.generate()
            handshake = Handshake(code, local_is_mac=True, encrypt=encrypt)
            log.info("PAIRING CODE: %s  (enter this on the phone)", code.code)
        link = VrLink(transport, role="mac", handshake=handshake,
                      session=Session(timeout_ms=cfg.network.session_timeout_ms,
                                      heartbeat_ms=cfg.network.heartbeat_ms),
                      encrypt=encrypt)
    else:
        log.info("simulation mode: no network, synthetic phone")

    try:
        app = MacApplication(cfg, renderer=args.renderer, tracking=args.tracking,
                             gestures=args.gestures, link=link,
                             strict_renderer=args.strict_renderer)
    except RendererUnavailable as exc:
        log.error("%s", exc)
        return 1

    def _handler(signum, frame):  # pragma: no cover - interactive
        app.stop()

    signal.signal(signal.SIGINT, _handler)

    last_frame = {}

    def on_frame(frame):
        last_frame["f"] = frame

    app.run(max_frames=args.frames, duration_s=args.seconds, on_frame=on_frame)

    report = app.report()
    print(json.dumps(report, indent=2, default=str))
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)
    if args.save_frame and "f" in last_frame:
        _save_png(last_frame["f"].composite(), args.save_frame)
    return 0


def _save_png(image: np.ndarray, path: str) -> None:
    try:
        from PIL import Image  # type: ignore

        Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)
        log.info("wrote %s", path)
        return
    except Exception:
        pass
    # Dependency-free PPM fallback. Use a real suffix change: the old
    # ``path.replace('.png', '.ppm')`` wrote PPM bytes into ``out.jpg``
    # unchanged when the caller asked for anything other than .png.
    h, w = image.shape[:2]
    ppm_path = str(Path(path).with_suffix(".ppm"))
    with open(ppm_path, "wb") as fh:
        fh.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        fh.write(np.asarray(image, dtype=np.uint8).tobytes())
    log.info("Pillow unavailable; wrote %s instead", ppm_path)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
