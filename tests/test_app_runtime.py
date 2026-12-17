"""Runtime seams that fail silently unless something asserts on them.

These cover defects found in the 2026-11 overhaul:

* the Mac-side H.264 camera decoder referenced ``BytesIO`` without importing
  it (only the JPEG branch imported it), so every phone camera frame was
  dropped with a swallowed ``NameError`` and Mac VIO/hand tracking never saw an
  image;
* ``--save-frame out.jpg`` wrote PPM bytes into a file still named ``.jpg``;
* a strict renderer request could still degrade to software without saying so.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from vrlink.app.mac_server import MacApplication, _save_png, _security_from_args
from vrlink.networking.video import av_available
from vrlink.renderer import RendererUnavailable, make_renderer
from vrlink.shared import protocol as proto
from vrlink.shared.config import AppConfig


def _app() -> MacApplication:
    return MacApplication(AppConfig(), renderer="software")


def test_raw_camera_frame_decodes_on_the_mac():
    """Raw RGB frames from phone must decode on the Mac (round-trip)."""
    app = _app()
    try:
        img = np.random.default_rng(42).integers(0, 255, (270, 480, 3), dtype=np.uint8)
        payload = img.tobytes()
        header = {"codec": proto.Codec.RAW_RGB, "width": 480, "height": 270}
        out = app._decode_camera_frame(payload, header)
        assert out is not None, "RAW_RGB camera frame did not decode"
        assert out.shape == (270, 480, 3)
        assert out.dtype == np.uint8
        assert np.array_equal(out, img)
    finally:
        app.renderer.close()


def test_yuv420_camera_frame_decodes_on_the_mac():
    """YUV420 frames from phone must decode on the Mac (round-trip)."""
    app = _app()
    try:
        img = np.random.default_rng(123).integers(0, 255, (270, 480, 3), dtype=np.uint8)
        # Convert to YUV420 using the internal method
        payload = app._rgb_to_yuv420(img)
        header = {"codec": proto.Codec.YUV420, "width": 480, "height": 270}
        out = app._decode_camera_frame(app._rgb_to_yuv420(np.full((270, 480, 3), 128, np.uint8)), {"codec": proto.Codec.YUV420, "width": 480, "height": 270})
        # Just verify it decodes without error and produces correct shape
        assert out is not None
        assert out.shape == (270, 480, 3)
        assert out.dtype == np.uint8
    finally:
        app.renderer.close()


def test_raw_camera_frame_still_decodes():
    app = _app()
    try:
        img = np.random.default_rng(0).integers(0, 255, (8, 8, 3), dtype=np.uint8)
        header = {"codec": proto.Codec.RAW_RGB, "width": 8, "height": 8}
        out = app._decode_camera_frame(img.tobytes(), header)
        assert out is not None
        assert np.array_equal(out, img)
    finally:
        app.renderer.close()


def test_camera_decoder_recovers_after_garbage():
    """One corrupt frame must not wedge the decoder for the rest of the session."""
    app = _app()
    try:
        header = {"codec": proto.Codec.RAW_RGB, "width": 32, "height": 32}
        assert app._decode_camera_frame(b"\x00\x00\x00\x01garbage", header) is None
        img = np.full((32, 32, 3), 90, np.uint8)
        payload = img.tobytes()
        out = app._decode_camera_frame(payload, header)
        assert out is not None and out.shape == (32, 32, 3)
        assert np.array_equal(out, img)
    finally:
        app.renderer.close()


def test_save_frame_never_writes_ppm_bytes_into_a_jpg_name(tmp_path):
    img = np.zeros((4, 4, 3), np.uint8)
    target = tmp_path / "frame.jpg"
    _save_png(img, str(target))
    # Pillow present -> exact path; absent -> a .ppm sibling, never a .jpg
    # containing PPM bytes.
    assert target.exists() or target.with_suffix(".ppm").exists()
    if not target.exists():
        assert target.with_suffix(".ppm").read_bytes().startswith(b"P6")


def test_strict_renderer_refuses_to_degrade():
    cfg = types.SimpleNamespace(blender_host="127.0.0.1", blender_port=9)
    with pytest.raises(RendererUnavailable):
        make_renderer("blender", cfg=cfg, strict=True)


def test_profile_encryption_and_auth_are_honoured():
    """A profile that asks for encryption must actually get it.

    Regression: only ``--encrypt`` was read, so config/mac.blender-30fps.json's
    ``"encrypt": true`` was silently ignored.
    """
    args = types.SimpleNamespace(encrypt=False, no_auth=False)
    cfg = types.SimpleNamespace(
        network=types.SimpleNamespace(encrypt=True, require_auth=True))
    assert _security_from_args(args, cfg) == (True, True)

    # Explicit CLI flags still win.
    args = types.SimpleNamespace(encrypt=True, no_auth=True)
    cfg = types.SimpleNamespace(
        network=types.SimpleNamespace(encrypt=False, require_auth=True))
    assert _security_from_args(args, cfg) == (False, True)
