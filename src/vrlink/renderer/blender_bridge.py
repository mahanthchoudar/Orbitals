"""Blender/Eevee backend bridge.

Blender runs as a separate process (it embeds its own Python), so the Mac talks
to it over a small line-based TCP protocol implemented by the add-on in
``blender/vrlink_addon.py``. The frame body is a raw RGBA buffer, optionally
deflated -- deliberately simple, because the heavy lifting (design, materials,
Eevee) happens in Blender and the *only* thing on the VR critical path is
"here is the scene and the camera; give me pixels".

Design constraints honoured here:

* The VR pipeline never imports ``bpy``. Blender is optional.
* :class:`LoopbackRenderer` implements Blender's side using the software
  rasterizer, so the bridge protocol and the pipeline are fully testable on a
  machine with no Blender installed.
* If Blender is unavailable or dies, the app degrades to the software renderer
  instead of failing.
"""
from __future__ import annotations

import hashlib
import json
import socket
import struct
import time
import weakref
import zlib
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from ..shared.logging_setup import get_logger
from .base import RenderRequest, Renderer
from .software import SoftwareRenderer

log = get_logger("renderer.blender")

#: Where the add-on writes what it did (see ``blender/vrlink_addon.py``). Worth
#: naming in an error, because a GUI Blender has no visible console.
ADDON_LOG_HINT = "~/Library/Logs/vrlink/addon.log"


def _digest(payload) -> bytes:
    """Short, stable digest of a JSON-able payload."""
    return hashlib.blake2b(json.dumps(payload, sort_keys=True).encode("utf-8"),
                           digest_size=8).digest()


@dataclass
class BlenderStatus:
    connected: bool = False
    version: str = "unknown"
    last_error: str = ""
    frames: int = 0
    last_ms: float = 0.0


class BlenderRenderer(Renderer):
    """Talks to a running Blender instance with the vrlink add-on enabled.

    Protocol (TCP, big-endian):

    * request: ``"RENDER\\n"`` + 4-byte length + JSON header + raw payload
    * response: 4-byte length + JSON header (``{"w","h","fmt","ms"}``) + bytes
    """

    name = "blender"

    def __init__(self, host: str = "127.0.0.1", port: int = 47790,
                 timeout_s: float = 2.0, compress: bool = True,
                 fallback: Optional[Renderer] = None,
                 scene_timeout_s: float = 20.0,
                 samples: int = 8, shadows: bool = True,
                 engine: str = "auto", antialias: bool = True):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        #: Quality knobs the add-on applies per request. These are what make
        #: the frame budget: at 640x720 each Eevee sample costs ~7.8 ms per eye
        #: and shadows roughly double it; ``engine="workbench"`` is ~12 ms per
        #: eye but draws no materials or lights. Measured with
        #: ``tools/audit_frames.py``.
        self.samples = int(samples)
        self.shadows = bool(shadows)
        self.engine = str(engine)
        self.antialias = bool(antialias)
        #: A scene upload is a short operation (a rebuild plus one discarded
        #: warm-up frame: ~125 ms measured), so it gets its own, much shorter
        #: deadline than a render. A bridge that accepts connections but never
        #: dispatches must fail in seconds, not after a render-sized wait.
        self.scene_timeout_s = scene_timeout_s
        self.compress = compress
        self.fallback = fallback or SoftwareRenderer()
        self.sock: Optional[socket.socket] = None
        self.status = BlenderStatus()
        self.scene_revision_sent = -1
        #: The scene the revision number belongs to. Revision numbers are
        #: per-scene and every new Scene starts again at 0, so a bare revision
        #: cannot tell "the same scene, unchanged" from "a different scene that
        #: happens to be at the same revision" -- which silently rendered the
        #: previous scene. Identity, held weakly so a renderer never keeps a
        #: discarded scene (or a test fixture) alive.
        self._scene_sent: Optional[weakref.ref] = None
        #: Digest of the node transforms the add-on already knows about, so an
        #: unchanged scene costs one dictionary comparison per frame.
        self._transforms_sent: Optional[bytes] = None
        #: Cleared for an add-on that predates the ``transforms`` op, which
        #: would otherwise pay an "unknown op" round trip every frame.
        self._transforms_supported = True

    # -- connection ----------------------------------------------------- #
    def connect(self) -> bool:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(self.timeout_s)
            s.connect((self.host, self.port))
            self.sock = s
            self.status.connected = True
            self.status.last_error = ""
            # A (re)connect means a fresh Blender scene, so the cached revision
            # must be forgotten or the scene will never be re-uploaded after a
            # Blender restart.
            self.scene_revision_sent = -1
            self._scene_sent = None
            self._transforms_sent = None
            log.info("connected to Blender bridge at %s:%d", self.host, self.port)
            return True
        except OSError as exc:
            self.status.connected = False
            self.status.last_error = str(exc)
            log.warning("Blender bridge unavailable (%s); using %s",
                        exc, self.fallback.name)
            return False

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:  # pragma: no cover
                pass
            self.sock = None
        self.status.connected = False

    def info(self) -> Dict[str, object]:
        return {
            "backend": self.name,
            "connected": self.status.connected,
            "blender_version": self.status.version,
            "frames": self.status.frames,
            "last_ms": round(self.status.last_ms, 2),
            "fallback": self.fallback.name,
        }

    # -- scene sync ----------------------------------------------------- #
    def upload_scene(self, scene) -> bool:
        """Send the scene once (or when it changes). Returns True if sent."""
        if not self.status.connected and not self.connect():
            return False
        same_scene = (self._scene_sent is not None
                      and self._scene_sent() is scene)
        if same_scene and self.scene_revision_sent == scene.revision:
            return True
        payload = {
            "op": "scene",
            "revision": scene.revision,
            "time_s": scene.time_s,
            "sky": list(np.asarray(scene.sky_color, dtype=float)),
            "lights": [
                {"kind": l.kind, "color": list(l.color), "intensity": l.intensity,
                 "direction": list(l.direction), "position": list(l.position)}
                for l in scene.lights
            ],
            "nodes": [self._node_json(n) for n in scene.root.traverse()],
        }
        previous_timeout: Optional[float] = None
        t0 = time.perf_counter()
        try:
            if self.sock is not None and self.scene_timeout_s:
                previous_timeout = self.sock.gettimeout()
                self.sock.settimeout(self.scene_timeout_s)
            self._send(payload, b"")
            # Consume the scene response: the bridge is a synchronous
            # request/response line; leaving this response unread would be
            # picked up by the next _recv() (the render path) and desynchronise
            # the whole connection.
            meta, _ = self._recv()
            if not meta.get("ok", True):
                self.status.last_error = meta.get("error", "scene upload failed")
                log.warning("Blender scene upload failed: %s",
                            self.status.last_error)
                return False
            self.scene_revision_sent = scene.revision
            try:
                self._scene_sent = weakref.ref(scene)
            except TypeError:  # pragma: no cover - a scene type without weakrefs
                self._scene_sent = None
            # The upload just delivered these transforms; do not repeat them.
            self._transforms_sent = _digest(self._transforms_payload(scene))
            return True
        except socket.timeout:
            # The reported failure: Blender accepts the connection, queues the
            # request, and never answers, because its main-thread timer was
            # removed by a .blend load. Say that, instead of hanging and then
            # reporting a bare timeout.
            elapsed = time.perf_counter() - t0
            self.status.connected = False
            self.status.last_error = (
                "Blender accepted the scene upload but did not answer within "
                f"{elapsed:.1f} s. A bridge that accepts connections and never "
                "replies is almost always an add-on whose main-thread timer is "
                "gone: Blender removes non-persistent bpy.app.timers callbacks "
                "when a .blend file is loaded. Press 'Start server' in the VR "
                f"Link panel and retry. Add-on log: {ADDON_LOG_HINT}")
            log.warning("Blender scene upload unanswered after %.1f s", elapsed)
            self.close()
            return False
        except OSError as exc:
            log.warning("scene upload failed: %s", exc)
            self.status.connected = False
            # The framing is no longer trustworthy after an I/O error, so drop
            # the socket rather than leaving half a response in the stream.
            self.close()
            return False
        finally:
            if self.sock is not None and previous_timeout is not None:
                try:
                    self.sock.settimeout(previous_timeout)
                except OSError:  # pragma: no cover - socket closed under us
                    pass

    @staticmethod
    def _node_json(node) -> dict:
        return {
            "name": node.name,
            "parent": node.parent.name if node.parent else None,
            "position": list(map(float, node.position)),
            "rotation_wxyz": list(node.rotation.to_array()),
            "scale": list(map(float, node.scale)),
            "color": list(node.material.base_color),
            "metallic": node.material.metallic,
            "roughness": node.material.roughness,
            "emissive": node.material.emissive,
            "visible": node.visible,
            "kind": type(node.geometry).__name__ if node.geometry else "empty",
            "vertex_count": len(node.geometry.vertices) if node.geometry else 0,
            # The Mac bakes an object's size into its geometry vertices, while
            # the bridge builds primitives from ``kind`` alone. Without the
            # extents every box rendered as a 1 m cube, every sphere as
            # radius 0.5 and every plane as 8 m across, whatever the scene
            # said (measured against a live bridge: a 0.28 m cube came back
            # 82 px tall at 5 m, the same as a 1 m one).
            "extents": BlenderRenderer._extents(node),
        }

    @staticmethod
    def _extents(node) -> list:
        """Local-space (x, y, z) size of a node's geometry, in metres."""
        geometry = node.geometry
        if geometry is None or len(geometry.vertices) == 0:
            return [0.2, 0.2, 0.2]      # matches the add-on's fallback cube
        verts = np.asarray(geometry.vertices, dtype=float).reshape(-1, 3)
        return (verts.max(axis=0) - verts.min(axis=0)).tolist()

    # -- moving parts --------------------------------------------------- #
    @staticmethod
    def _transforms_payload(scene) -> list:
        """The part of the scene that changes every frame: where nodes are."""
        nodes = []
        for node in scene.root.traverse():
            if node.name == "root" or node.geometry is None:
                continue          # the add-on only creates nodes with geometry
            nodes.append({
                "name": node.name,
                "position": [float(v) for v in node.position],
                "rotation_wxyz": [float(v) for v in node.rotation.to_array()],
                "scale": [float(v) for v in node.scale],
                "visible": bool(node.visible),
            })
        return nodes

    def sync_transforms(self, scene) -> bool:
        """Send moved/rotated/redimensioned nodes, skipping an unchanged scene.

        A full scene upload rebuilds every datablock in Blender (~25 ms here,
        plus one discarded render), so it cannot run per frame. Without this
        call nothing moves: the add-on answers renders from the scene it was
        last uploaded, which left animated and grabbed objects frozen on
        screen while the Mac's own scene carried on.
        """
        if not self._transforms_supported:
            return False
        if not self.status.connected and not self.connect():
            return False
        payload = self._transforms_payload(scene)
        digest = _digest(payload)
        if digest == self._transforms_sent:
            return True
        try:
            self._send({"op": "transforms", "nodes": payload}, b"")
            meta, _ = self._recv()
        except OSError as exc:
            self.status.last_error = str(exc)
            self.status.connected = False
            self.sock = None
            return False
        if not meta.get("ok", True):
            err = meta.get("error", "transform update failed")
            if "unknown op" in err:
                self._transforms_supported = False
                log.info("Blender add-on has no transforms op; scene stays static")
            self.status.last_error = err
            return False
        self._transforms_sent = digest
        return True

    def render_eye(self, request: RenderRequest) -> np.ndarray:
        if not self.status.connected:
            if not self.connect():
                return self.fallback.render_eye(request)
        if self.needs_scene_sync:
            self.upload_scene(request.scene)
            self.sync_transforms(request.scene)

        header = {
            "op": "render",
            "frame_id": request.frame_id,
            "timestamp_ns": request.timestamp_ns,
            "width": request.eye.width,
            "height": request.eye.height,
            "eye": request.eye.name,
            "view": request.eye.view_matrix.tolist(),
            "projection": request.eye.projection.tolist(),
            "background": list(request.background),
            "compress": self.compress,
            # Asked for on every request so the same add-on can serve either
            # path without being restarted: the Mac owns the quality choice.
            "samples": self.samples,
            "shadows": self.shadows,
            "engine": self.engine,
            "antialias": self.antialias,
        }
        t0 = time.perf_counter()
        try:
            self._send(header, b"")
            meta, body = self._recv()
        except OSError as exc:
            log.warning("Blender render failed (%s); falling back", exc)
            self.status.connected = False
            self.sock = None
            return self.fallback.render_eye(request)

        # Bridge compatibility: servers older than the ``ok`` convention could
        # not report render failures.
        if not meta.get("ok", True):
            err = meta.get("error", "unspecified error")
            self.status.last_error = err
            log.error("Blender render error: %s", err)
            if "unknown op" in err or "not supported" in err:
                self.status.connected = False
                self.sock = None
                return self.fallback.render_eye(request)
            try:
                self.sock.close()
            except OSError:  # pragma: no cover
                pass
            self.sock = None
            self.status.connected = False
            return self.fallback.render_eye(request)

        if meta.get("compressed"):
            body = zlib.decompress(body)
        fmt = meta.get("fmt", "RGBA")
        h, w = request.eye.height, request.eye.width
        channels = 4 if fmt == "RGBA" else 3
        if len(body) != h * w * channels:
            self.status.last_error = (f"response payload {len(body)} bytes, "
                                      f"expected {h * w * channels} ({w}x{h})")
            log.error("Blender frame size mismatch: %s (op=%r)",
                      self.status.last_error, meta.get("op"))
            if self.sock is not None:
                try:
                    self.sock.close()
                except OSError:  # pragma: no cover
                    pass
                self.sock = None
            self.status.connected = False
            return self.fallback.render_eye(request)
        arr = np.frombuffer(body, dtype=np.uint8)
        if fmt == "RGBA":
            img = arr.reshape(h, w, 4)[..., :3]
        else:
            img = arr.reshape(h, w, 3)
        self.status.frames += 1
        self.status.last_ms = (time.perf_counter() - t0) * 1000.0
        self.status.version = meta.get("version", self.status.version)
        return np.ascontiguousarray(img)

    # -- wire helpers --------------------------------------------------- #
    def _send(self, header: dict, payload: bytes) -> None:
        assert self.sock is not None
        body = json.dumps(header).encode("utf-8")
        self.sock.sendall(b"RENDER\n" + struct.pack(">I", len(body)) + body + payload)

    def _recv(self):
        assert self.sock is not None
        raw = self._recv_exact(4)
        (length,) = struct.unpack(">I", raw)
        blob = self._recv_exact(length)
        # header JSON is NUL-terminated inside the blob
        sep = blob.find(b"\x00")
        if sep < 0:
            # The length prefix and the header must agree; anything else means
            # the stream desynchronised (or an old bridge answered). Raise so
            # the caller can log the raw blob and reconnect cleanly.
            raise OSError(
                "malformed response header: no NUL separator after "
                f"{length}-byte blob; first bytes {blob[:24]!r}")
        meta = json.loads(blob[:sep].decode("utf-8"))
        return meta, blob[sep + 1:]

    def _recv_exact(self, n: int) -> bytes:
        assert self.sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise OSError("Blender closed the connection")
            buf += chunk
        return bytes(buf)


class LoopbackRenderer(Renderer):
    """Stands in for a real Blender instance using the software rasterizer.

    Used by tests and by ``--renderer blender`` on machines with no Blender, so
    the *bridge protocol path* is still exercised end to end.
    """

    name = "blender-loopback"

    def __init__(self, quiet: bool = True):
        self.inner = SoftwareRenderer()
        self.frames = 0

    def render_eye(self, request: RenderRequest) -> np.ndarray:
        self.frames += 1
        return self.inner.render_eye(request)

    def info(self) -> Dict[str, object]:
        return {"backend": self.name, "frames": self.frames,
                "delegating_to": self.inner.name}


class NullRenderer(Renderer):
    """Renders a flat colour. Used to measure pure pipeline overhead."""

    name = "null"

    def render_eye(self, request: RenderRequest) -> np.ndarray:
        h, w = request.eye.height, request.eye.width
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, 2] = 60
        return img
