"""H.264 display-stream encoding: payload format, round trip, and the app seam.

The encoder is optional (PyAV, the ``video`` extra), so the fallback half of
these tests runs on a bare checkout and the codec half is skipped instead of
failing.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vrlink.app.mac_server import MacApplication
from vrlink.networking import video
from vrlink.shared import protocol as proto
from vrlink.shared.config import AppConfig

needs_av = pytest.mark.skipif(not video.av_available(),
                              reason="PyAV (the 'video' extra) is not installed")


def _cfg(**kw) -> AppConfig:
    c = AppConfig()
    c.render.eye_width = 96
    c.render.eye_height = 96
    c.display.per_eye_width_px = 96
    c.display.per_eye_height_px = 96
    c.network.video_codec = kw.pop("codec", "raw")
    for k, v in kw.items():
        setattr(c.network, k, v)
    c.validate()
    return c


def _image(w=192, h=96, seed=0):
    """Something with edges and motion, not a flat colour."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = (xx * 255 // max(1, w - 1)).astype(np.uint8)
    img[..., 1] = (yy * 255 // max(1, h - 1)).astype(np.uint8)
    img[(xx // 8 + yy // 8 + seed) % 2 == 0] = 230
    return img


# --------------------------------------------------------------------------- #
# Selecting an encoder from config
# --------------------------------------------------------------------------- #
def test_raw_is_the_default_and_builds_no_encoder():
    assert video.make_encoder(_cfg()) is None


@needs_av
def test_h264_builds_an_encoder_the_size_of_the_composite():
    enc = video.make_encoder(_cfg(codec="h264"))
    assert enc is not None
    assert (enc.width, enc.height) == (192, 96)      # two eyes side by side


@needs_av
def test_an_explicit_frame_size_wins():
    enc = video.make_encoder(_cfg(codec="h264"), width=320, height=200)
    assert enc is not None
    assert (enc.width, enc.height) == (320, 200)


def test_unknown_codec_is_rejected():
    with pytest.raises(ValueError):
        video.make_encoder(_cfg(codec="vp9"))


def test_missing_pyav_degrades_to_raw_instead_of_raising(monkeypatch):
    def boom(*a, **kw):
        raise video.VideoUnavailable("no PyAV here")

    monkeypatch.setattr(video, "H264Encoder", boom)
    assert video.make_encoder(_cfg(codec="h264")) is None


def test_odd_sizes_are_refused_by_the_encoder():
    with pytest.raises(ValueError):
        video.H264Encoder(1, 96)


# --------------------------------------------------------------------------- #
# Payload format: what the phone's MediaCodec has to be able to consume
# --------------------------------------------------------------------------- #
@needs_av
def test_payload_is_annexb_and_carries_sps_pps_with_the_keyframe():
    enc = video.H264Encoder(192, 96)
    frame = enc.encode(_image())
    assert frame is not None and frame.keyframe
    assert frame.codec == proto.Codec.H264
    assert frame.data.startswith(b"\x00\x00\x00\x01") or \
        frame.data.startswith(b"\x00\x00\x01")
    # NAL types: 7 = SPS, 8 = PPS, 5 = IDR slice.
    assert b"\x00\x00\x01\x67" in frame.data or b"\x00\x00\x00\x01\x67" in frame.data
    assert b"\x00\x00\x01\x68" in frame.data or b"\x00\x00\x00\x01\x68" in frame.data
    assert b"\x65" in frame.data


@needs_av
def test_first_frame_is_a_keyframe_and_the_next_ones_are_not():
    enc = video.H264Encoder(192, 96)
    kinds = []
    for i in range(5):
        frame = enc.encode(_image(seed=i))
        assert frame is not None
        kinds.append(frame.keyframe)
    assert kinds[0] is True
    assert not any(kinds[1:])
    assert enc.keyframes == 1


@needs_av
def test_a_keyframe_can_be_forced_mid_stream():
    enc = video.H264Encoder(192, 96, gop=1000)   # no automatic IDR for a while
    still = _image(seed=4)                       # identical frames: no scene cut
    assert enc.encode(still).keyframe is True    # a stream always opens on an IDR
    for _ in range(3):
        assert enc.encode(still).keyframe is False
    forced = enc.encode(still, keyframe=True)
    assert forced is not None and forced.keyframe
    assert b"\x67" in forced.data


@needs_av
def test_the_phone_can_decrypt_nothing_and_decode_from_a_single_keyframe():
    """Decode with no encoder state at all: exactly what joining mid-stream is."""
    src = _image(seed=3)
    frame = video.H264Encoder(192, 96).encode(src)
    decoded = video.decode_annexb(frame.data)
    assert len(decoded) == 1
    out = decoded[0]
    assert out.shape == src.shape
    mae = float(np.abs(out.astype(np.int16) - src.astype(np.int16)).mean())
    assert mae < 20.0, f"round trip lost the picture (MAE {mae:.1f}/255)"


@needs_av
def test_the_encoded_stream_is_far_smaller_than_the_raw_pixels():
    enc = video.H264Encoder(192, 96)
    sizes = []
    for i in range(8):
        frame = enc.encode(_image(seed=i))
        assert frame is not None
        sizes.append(len(frame.data))
    raw = 192 * 96 * 3
    assert max(sizes) < raw / 4
    assert sum(sizes[1:]) / 7 < raw / 10    # steady state, not just the IDR


@needs_av
def test_a_frame_of_the_wrong_size_is_an_error_not_a_silent_resize():
    enc = video.H264Encoder(192, 96)
    with pytest.raises(ValueError):
        enc.encode(np.zeros((96, 96, 3), np.uint8))
    with pytest.raises(ValueError):
        enc.encode(np.zeros((96, 192), np.uint8))


@needs_av
def test_flush_returns_any_buffered_packets_and_never_raises():
    enc = video.H264Encoder(192, 96)
    enc.encode(_image())
    assert isinstance(enc.flush(), list)


# --------------------------------------------------------------------------- #
# The app seam: the header the phone receives must name the codec it is sent
# --------------------------------------------------------------------------- #
class _FakeSession:
    def is_alive(self):
        return True


class _FakeLink:
    def __init__(self):
        self.session = _FakeSession()
        self.sent = []

    def send_frame(self, data, **kwargs):
        self.sent.append((data, kwargs))
        return 3


class _StubEncoder:
    def __init__(self, size=(192, 96), fail=False, empty=False, keyframe=False):
        self.width, self.height = size
        self.fail = fail
        self.empty = empty
        self.keyframe = keyframe
        self.calls = 0

    def encode(self, rgb, keyframe=False):
        self.calls += 1
        if self.fail:
            raise RuntimeError("encoder exploded")
        if self.empty:
            return None
        return video.EncodedFrame(data=b"\x00\x00\x00\x01\x67stub",
                                  keyframe=self.keyframe,
                                  width=self.width, height=self.height)


def _frame(w=192, h=96):
    rgb = np.zeros((h, w, 3), np.uint8)
    return SimpleNamespace(composite=lambda: rgb, timestamp_ns=12345)


def _app(**kw):
    return MacApplication(_cfg(), renderer="null", tracking="simulated",
                          physics_enabled=False, **kw)


def test_without_an_encoder_the_app_sends_raw_rgb():
    app = _app()
    app.link = _FakeLink()
    app._send_frame(_frame())
    payload, kw = app.link.sent[0]
    assert kw["codec"] == proto.Codec.RAW_RGB
    assert kw["keyframe"] is True
    assert len(payload) == 192 * 96 * 3


def test_with_an_encoder_the_app_declares_h264_and_the_encoder_keyframe_flag():
    app = _app()
    app.link = _FakeLink()
    app.encoder = _StubEncoder(keyframe=False)
    app._send_frame(_frame())
    payload, kw = app.link.sent[0]
    assert payload == b"\x00\x00\x00\x01\x67stub"
    assert kw["codec"] == proto.Codec.H264
    assert kw["keyframe"] is False
    assert app.stats.frames_encoded == 1


def test_a_failed_encode_falls_back_to_raw_instead_of_dropping_the_frame():
    app = _app()
    app.link = _FakeLink()
    app.encoder = _StubEncoder(fail=True)
    app._send_frame(_frame())
    payload, kw = app.link.sent[0]
    assert kw["codec"] == proto.Codec.RAW_RGB
    assert len(payload) == 192 * 96 * 3


def test_a_buffered_frame_sends_nothing_but_keeps_the_counter_honest():
    app = _app()
    app.link = _FakeLink()
    app.encoder = _StubEncoder(empty=True)
    app._send_frame(_frame())
    assert app.link.sent == []
    assert app.stats.frames_sent == 0


def test_an_odd_composite_stays_raw_because_h264_cannot_hold_it():
    app = _app()
    app.link = _FakeLink()
    app.encoder = _StubEncoder(size=(191, 95))
    app._send_frame(_frame(w=191, h=95))
    _payload, kw = app.link.sent[0]
    assert kw["codec"] == proto.Codec.RAW_RGB


def test_a_resized_composite_rebuilds_the_encoder():
    app = _app()
    app.link = _FakeLink()
    app.encoder = _StubEncoder(size=(64, 64))
    app.cfg.network.video_codec = "raw"        # rebuild lands on raw: no encoder
    app._send_frame(_frame())
    _payload, kw = app.link.sent[0]
    assert kw["codec"] == proto.Codec.RAW_RGB
    assert app.encoder is None


def test_the_report_names_the_codec_and_the_encode_cost():
    app = _app()
    app.encoder = _StubEncoder()
    rep = app.report()
    assert rep["video_codec"] == "h264"
    assert "encode_ms" in rep and "frames_encoded" in rep
