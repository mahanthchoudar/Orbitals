"""Wire protocol: framing, round-trips and hostile input."""
from __future__ import annotations

import struct

import numpy as np
import pytest

from vrlink.shared import protocol as proto
from vrlink.shared.protocol import FrameAssembler, fragment_count, fragment_meta


class TestFraming:
    def test_header_is_exactly_32_bytes(self):
        assert proto.HEADER_SIZE == 32
        assert proto.HEADER.size == 32

    def test_roundtrip_all_fields(self):
        data = proto.encode(proto.MsgType.POSE, b"payload", sequence=42,
                            timestamp_ns=123456789, session_id=7, flags=proto.FLAG_KEYFRAME)
        pkt = proto.decode(data)
        assert pkt.type is proto.MsgType.POSE
        assert pkt.header.sequence == 42
        assert pkt.header.timestamp_ns == 123456789
        assert pkt.header.session_id == 7
        assert pkt.header.flags == proto.FLAG_KEYFRAME
        assert pkt.payload == b"payload"

    def test_empty_payload(self):
        pkt = proto.decode(proto.encode(proto.MsgType.HEARTBEAT))
        assert pkt.payload == b""
        assert pkt.type is proto.MsgType.HEARTBEAT

    def test_sequence_wraps_at_32_bits(self):
        data = proto.encode(proto.MsgType.PING, b"", sequence=0x1_0000_0001)
        assert proto.decode(data).header.sequence == 1


class TestMalformedInput:
    def test_truncated_header_is_rejected(self):
        with pytest.raises(proto.ProtocolError):
            proto.decode(b"VRLK\x01")

    def test_bad_magic_is_rejected(self):
        data = bytearray(proto.encode(proto.MsgType.PING))
        data[0:4] = b"XXXX"
        with pytest.raises(proto.ProtocolError, match="magic"):
            proto.decode(bytes(data))

    def test_unsupported_version_is_rejected(self):
        data = bytearray(proto.encode(proto.MsgType.PING))
        data[4] = 99
        with pytest.raises(proto.ProtocolError, match="version"):
            proto.decode(bytes(data))

    def test_unknown_message_type_is_rejected(self):
        data = bytearray(proto.encode(proto.MsgType.PING))
        data[5] = 200
        with pytest.raises(proto.ProtocolError, match="unknown message type"):
            proto.decode(bytes(data))

    def test_length_mismatch_is_rejected(self):
        data = proto.encode(proto.MsgType.PING, b"abcd") + b"extra"
        with pytest.raises(proto.ProtocolError, match="length mismatch"):
            proto.decode(data)

    def test_absurd_payload_length_is_rejected(self):
        header = proto.Header(proto.MsgType.PING, payload_len=0xFFFFFFF)
        with pytest.raises(proto.ProtocolError):
            proto.Header.unpack(header.pack())

    def test_empty_datagram_is_rejected(self):
        with pytest.raises(proto.ProtocolError):
            proto.decode(b"")


class TestPayloads:
    def test_pose_roundtrip(self):
        body = proto.encode_pose([1.5, -2.5, 3.5], [0.5, 0.5, 0.5, 0.5],
                                 state=proto.TrackingState.TRACKING,
                                 velocity=[0.1, 0.2, 0.3])
        out = proto.decode_pose(body)
        assert np.allclose(out["position"], [1.5, -2.5, 3.5])
        assert np.allclose(out["quaternion_wxyz"], [0.5, 0.5, 0.5, 0.5])
        assert out["state"] is proto.TrackingState.TRACKING
        assert np.allclose(out["velocity"], [0.1, 0.2, 0.3])

    def test_imu_batch_packs_many_samples(self):
        samples = [(i * 5_000_000, 0.0, 9.81, 0.0, 0.01, 0.02, 0.03) for i in range(20)]
        body = proto.encode_imu_batch(samples)
        out = proto.decode_imu_batch(body)
        assert len(out) == 20
        assert out[0]["t_ns"] == 0
        assert abs(out[5]["accel"][1] - 9.81) < 1e-4
        # 20 samples must fit comfortably in one datagram.
        assert len(body) < 1500

    def test_imu_batch_truncation_is_detected(self):
        body = proto.encode_imu_batch([(1, 0, 1, 0, 0, 0, 0)] * 5)
        with pytest.raises(proto.ProtocolError):
            proto.decode_imu_batch(body[:-10])

    def test_hello_roundtrip_preserves_full_name(self):
        body = proto.encode_hello("Samsung Galaxy M06", capabilities=1)
        out = proto.decode_hello(body)
        assert out["device_name"] == "Samsung Galaxy M06"   # not "amsung..."
        assert out["capabilities"] == 1

    def test_frame_header_roundtrip(self):
        body = proto.encode_frame_header(1280, 720, proto.Codec.H264, 999, True)
        out = proto.decode_frame_header(body)
        assert out["width"] == 1280 and out["height"] == 720
        assert out["codec"] is proto.Codec.H264
        assert out["pts_ns"] == 999 and out["keyframe"] is True

    def test_gesture_roundtrip(self):
        body = proto.encode_gesture("grab_begin", 1, 0.88, [0.5, 0.4, -0.2], 0.7)
        out = proto.decode_gesture(body)
        assert out["name"] == "grab_begin"
        assert out["hand"] == 1
        assert abs(out["confidence"] - 0.88) < 1e-6
        assert np.allclose(out["position"], [0.5, 0.4, -0.2], atol=1e-6)

    def test_auth_body_validation(self):
        with pytest.raises(proto.ProtocolError):
            proto.encode_auth(b"short", b"x" * 32)
        with pytest.raises(proto.ProtocolError):
            proto.decode_auth(b"tiny")


class TestFragmentation:
    """A frame bigger than one datagram must survive the trip.

    A raw 1280x720 composite is ~2.7 MB, about 42 UDP datagrams. Sending it in
    one ``sendto`` raises EMSGSIZE, so without fragmentation the phone silently
    shows nothing -- which is exactly the failure this class pins down.
    """

    def test_fragment_count(self):
        assert fragment_count(0) == 1
        assert fragment_count(1) == 1
        assert fragment_count(proto.MAX_DATAGRAM_PAYLOAD) == 1
        assert fragment_count(proto.MAX_DATAGRAM_PAYLOAD + 1) == 2
        assert fragment_count(2_764_800) == 43          # 1280x720x3 bytes

    def test_metadata_is_exact_in_float32(self):
        meta = fragment_meta(17, 43, 2_764_800, 12345)
        assert meta.dtype == np.float32
        assert proto.parse_fragment_meta(meta) == (17, 43, 2_764_800, 12345)

    def test_absent_metadata_means_a_whole_frame(self):
        assert proto.parse_fragment_meta(None) == (0, 1, 0, 0)
        assert proto.parse_fragment_meta(np.zeros(4)) == (0, 1, 0, 0)

    def test_single_part_payload_passes_straight_through(self):
        asm = FrameAssembler()
        header = {"meta": fragment_meta(0, 1, 5, 1)}
        assert asm.add(header, b"hello") == b"hello"
        assert asm.completed == 1

    def test_reassembles_in_order(self):
        asm = FrameAssembler()
        parts = [b"aaa", b"bbb", b"ccc"]
        total = b"".join(parts)
        out = None
        for i, part in enumerate(parts):
            out = asm.add({"meta": fragment_meta(i, 3, len(total), 7)}, part)
        assert out == total
        assert asm.completed == 1

    def test_reassembles_out_of_order(self):
        """UDP may reorder, so fragments 1 and 2 can arrive before fragment 0."""
        asm = FrameAssembler()
        parts = [b"aaa", b"bbb", b"ccc"]
        total = b"".join(parts)
        assert asm.add({"meta": fragment_meta(1, 3, len(total), 7)}, parts[1]) is None
        assert asm.add({"meta": fragment_meta(2, 3, len(total), 7)}, parts[2]) is None
        assert asm.add({"meta": fragment_meta(0, 3, len(total), 7)}, parts[0]) == total

    def test_a_lost_fragment_drops_the_frame_only(self):
        asm = FrameAssembler()
        total = b"aaabbbccc"
        assert asm.add({"meta": fragment_meta(0, 3, len(total), 7)}, b"aaa") is None
        # Fragment 1 is lost; fragment 2 is not enough to finish the frame.
        assert asm.add({"meta": fragment_meta(2, 3, len(total), 7)}, b"ccc") is None
        assert asm.completed == 0

        # The next frame has a fresh serial and goes through untouched.
        fresh = b"112233"
        assert asm.add({"meta": fragment_meta(0, 2, len(fresh), 8)}, b"112") is None
        assert asm.add({"meta": fragment_meta(1, 2, len(fresh), 8)}, b"233") == fresh

    def test_same_size_consecutive_frames_do_not_mix(self):
        """Two frames of identical size must not merge into one. Only the
        serial distinguishes them, which is why it is on the wire."""
        asm = FrameAssembler()
        first, second = b"AAABBBCCC", b"XXXYYYZZZ"
        asm.add({"meta": fragment_meta(0, 3, len(first), 1)}, b"AAA")
        asm.add({"meta": fragment_meta(1, 3, len(first), 1)}, b"BBB")
        # The next frame starts before frame 1 finished.
        assert asm.add({"meta": fragment_meta(0, 3, len(second), 2)}, b"XXX") is None
        assert asm.add({"meta": fragment_meta(1, 3, len(second), 2)}, b"YYY") is None
        assert asm.add({"meta": fragment_meta(2, 3, len(second), 2)}, b"ZZZ") == second
        assert asm.completed == 1
        assert asm.dropped == 1          # the abandoned first frame

    def test_a_tail_fragment_alone_is_never_emitted(self):
        asm = FrameAssembler()
        assert asm.add({"meta": fragment_meta(2, 3, 9, 1)}, b"ccc") is None
        assert asm.completed == 0
        # Starting a new frame abandons the incomplete one.
        assert asm.add({"meta": fragment_meta(0, 2, 6, 2)}, b"123") is None
        assert asm.dropped == 1
        assert asm.add({"meta": fragment_meta(1, 2, 6, 2)}, b"456") == b"123456"

    def test_length_mismatch_is_dropped(self):
        asm = FrameAssembler()
        asm.add({"meta": fragment_meta(0, 2, 999, 1)}, b"aa")
        assert asm.add({"meta": fragment_meta(1, 2, 999, 1)}, b"bb") is None
        assert asm.dropped == 1

    def test_absurd_fragment_count_is_rejected(self):
        asm = FrameAssembler()
        assert asm.add({"meta": fragment_meta(0, 1_000_000, 10, 1)}, b"x") is None
        assert asm.dropped == 1
