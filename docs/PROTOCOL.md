# Wire protocol

Two implementations, one byte layout: `src/vrlink/shared/protocol.py` and
`android/app/src/main/java/com/vrlink/phone/Protocol.kt`. They are kept in step by
tests on the Python side and by keeping the Kotlin side's constants explicit
(`Protocol.IMU_SAMPLE_BYTES`, `GESTURE_BODY_BYTES`, `POSE_BODY_BYTES`,
`FRAME_HEADER_BYTES`) rather than derived.

## Header: 32 bytes, little endian

```
offset  size  field
0       4     magic    = b'VRLK'
4       1     version  = 1
5       1     message type
6       1     flags
7       1     reserved
8       4     sequence number      (uint32)
12      8     capture timestamp    (int64 nanoseconds)
20      4     payload length       (uint32)
24      8     sender session id    (uint64)
---- 32 bytes ----
```

Python: `struct.Struct("<4sBBBBIQIQ")`. A datagram is exactly `header + payload`.

Three design points, each of which was a bug at some stage:

* **The timestamp is int64 in the header, not a float in the payload.** It used to
  ride in a float32 `meta` slot, so nanosecond epoch timestamps lost precision and
  measured latency came out as garbage (-42 s). It is now an integer field, and
  end-to-end latency is a trustworthy 42 ms p50.
* **Payload length is authoritative.** `decode()` rejects a datagram whose actual
  payload does not match the header, so a truncated read cannot be parsed as
  something plausible.
* **`MAX_PAYLOAD` is bounded** (4 MiB) so a malformed or hostile packet cannot
  make the receiver allocate wildly.

## Message types

| Value | Name | Direction | Notes |
| --- | --- | --- | --- |
| 1 | `HELLO` | phone → Mac | `caps(u8)`, `name_len(u16)`, name |
| 2 | `HELLO_ACK` | Mac → phone | reserved |
| 3 | `AUTH` | phone → Mac | `nonce(16)` + `tag(32)` |
| 4 | `AUTH_RESULT` | Mac → phone | `mac_nonce(16)` + `status(u8)` + `encryption(u8)` |
| 5 / 6 | `PING` / `PONG` | both | sequence is mirrored for RTT pairing |
| 7 | `HEARTBEAT` | both | |
| 8 | `CONTROL` | both | UTF-8 JSON: `{"command": "calibrate", ...}` |
| 9 | `ERROR` | both | UTF-8, truncated to 256 bytes |
| 10 | `DISCONNECT` | both | |
| 20 | `IMU_BATCH` | phone → Mac | `count(u16)` then `count * 33` bytes |
| 21 | `POSE` | phone → Mac | 41 bytes |
| 22 | `CAMERA_HEADER` | phone → Mac | 40 bytes |
| 23 | `CAMERA_FRAME` | phone → Mac | encoded video bytes |
| 24 | `HAND_LANDMARKS` | phone → Mac | raw landmarks, if the phone runs CV |
| 25 | `GESTURE` | phone → Mac | `name`, `hand`, `confidence`, position |
| 40 | `VR_FRAME_HEADER` | Mac → phone | 40 bytes |
| 41 | `VR_FRAME` | Mac → phone | encoded or raw frame bytes |
| 42 / 43 | `UI_STATE` / `STATS` | Mac → phone | |

### Bodies

* **`IMU_BATCH`** — a batch, not a sample. At 200 Hz a per-sample datagram would
  spend most of its bytes on a 32-byte header; batching 4 samples per packet cuts
  the syscall rate 4x for ~20 ms of buffering. Sample layout
  `"<Q6fB"` = `t_ns`, `ax ay az`, `gx gy gz`, accuracy.
* **`POSE`** — `"<3f4fB3f"` = position(3 float), quaternion `wxyz`(4 float),
  tracking state(1 byte), velocity(3 float). 41 bytes.
* **Frame header** — `"<IIIQI4f"` = width, height, codec, `pts_ns`, keyframe,
  four float slots. 40 bytes. Codecs: 1 H.264, 2 H.265, 3 JPEG, 4 raw RGB.

**H.264 payload (codec 1).** The reassembled payload is an **Annex-B** byte
stream — NAL units separated by 3- or 4-byte start codes — with **SPS and PPS
emitted inside every IDR packet**. The phone creates its `MediaCodec` decoder
without `csd-0`/`csd-1`, so in-band parameter sets are what let it start at the
next keyframe, including when it joins mid-stream. There are no B-frames
(`max_b_frames = 0`) and no container: one frame header plus its fragments is one
access unit, and `keyframe=1` marks an IDR. `width`/`height` are the *decoded*
picture size (the composite), not the coded size after cropping.

## Frame fragmentation

A 1280x720 raw RGB composite is **2.77 MB**, roughly 42 times the largest UDP
datagram. Sending it in one `sendto` raises `EMSGSIZE`; the send fails, and the
phone shows nothing while everything looks healthy.

So frame payloads are split. The bookkeeping rides in the frame header's **four
reserved float slots**, which is why the 40-byte layout did not have to change and
both implementations kept parsing the same bytes:

```
meta[0] = fragment index     (0 .. count-1)
meta[1] = fragment count
meta[2] = total payload bytes
meta[3] = frame serial
```

float32 represents all four exactly — they are far below 2²⁴ — so there is no
precision loss. A header is sent before **every** fragment, each carrying the same
`width`, `height`, `codec`, `pts_ns` and `keyframe`, and the payload is split at
`SAFE_DATAGRAM_PAYLOAD = 9216 - 32 = 9184` bytes.

**Why 9216 and not 65507.** 65507 is the largest datagram UDP/IPv4 *permits*, but
it is not what the platforms we run on will **send**: macOS caps a datagram at
`net.inet.udp.maxdgram` (9216 on this Mac) and refuses anything larger with
`EMSGSIZE` (errno 40). Measured on the dev machine: 9216 bytes sends, 9500 and
65475 both raise `EMSGSIZE`. Fragmenting at the theoretical limit therefore pro-
duced frames that never left the Mac. `MAX_DATAGRAM`/`MAX_DATAGRAM_PAYLOAD` are
retained as the protocol's absolute bounds (the receiver still accepts anything up
to them); senders chunk at `SAFE_DATAGRAM_PAYLOAD` minus `SEAL_OVERHEAD`.

**Why `serial` exists.** Fragments can arrive out of order, so the receiver cannot
assume the first fragment it sees is index 0. And two consecutive frames of
identical size are otherwise indistinguishable: without a serial, a half-received
frame could be "completed" by the next frame's fragments, producing a corrupted
image. The serial makes a clean boundary.

**What the receiver does** (`FrameAssembler` / `LinkClient.handleVrFrame`):

* a fragment for a new serial discards whatever was buffered — a partial frame is
  never emitted;
* fragments are stored by index and concatenated when all are present;
* a length mismatch against `meta[2]` is dropped, not delivered;
* absurd counts are rejected rather than allocated for.

A lost fragment therefore costs **a frame**, never a corrupted picture. That is
asserted both directly (`test_one_lost_fragment_drops_only_that_frame`) and under
random loss through the whole pipeline.

`Meta`-based fragmentation is applied to **both** directions: `VR_FRAME` from the
Mac, and `CAMERA_FRAME` from the phone, because an H.264 keyframe can exceed one
datagram just as a raw frame does.

## Pairing and the secure channel

Threat model: a shared local network. Goals — only a device holding the pairing
code may drive the Mac; pose/gesture traffic cannot be spoofed or replayed; frame
traffic cannot be read by a passive sniffer when encryption is on.

This is **not** AES-GCM, and the documentation says so rather than implying
otherwise. It is a standard-library-only construction that is fully unit-tested:

1. **Pairing code** — 6 digits, shown by the Mac.
2. **Challenge** — on `HELLO`, the Mac replies `AUTH_RESULT(status = 0)` with its
   16-byte `mac_nonce`.
3. **AUTH** — the phone sends its own 16-byte nonce and
   `HMAC-SHA256(code, phone_nonce || mac_nonce || "vrlink-auth")`.
   Sent **in the clear** on purpose: the Mac cannot read the phone's ciphertext
   until it has verified this very message.
4. **Verify** — the Mac compares in constant time. Wrong code →
   `AUTH_RESULT(status = 2)`; right → `AUTH_RESULT(status = 1)`.
5. **Keys** — `expand_key(code, phone_nonce || mac_nonce, "vrlink-session", 96)`
   yields `mac_to_phone` (first 32 bytes) and `phone_to_mac` (next 32).
6. **Traffic** — `SHA256`-CTR keystream with encrypt-then-MAC:
   `nonce(8) || ciphertext || tag(32)`, where `tag = HMAC-SHA256(key, nonce || ct)`.
   Replayed counters are rejected.

### The status and encryption bytes

```python
status:     0 = challenge, 1 = accepted, 2 = rejected
encryption: 0 = plaintext, 1 = encrypted
```

`Handshake.authenticated` means *"we hold the keys and may read sealed traffic"*;
`Handshake.can_seal` means *"we may write sealed traffic"*. Keeping these separate
is what stops the phone from encrypting its own `AUTH` before the Mac has keys —
that was the bug that broke the first implementation.

The **`encryption` byte is what a real device needs.** The phone cannot know
whether the Mac has encryption switched on; guessing wrong means either sending
plaintext the Mac refuses to open, or sealing traffic the Mac reads as ciphertext.
Either way the link never comes up. So the Mac advertises the state on the wire,
in the challenge (which is necessarily plaintext), and the phone adopts it. When
the 18th byte is absent — an older peer, or the in-process simulator which is
constructed with the right value already — the local setting stays authoritative,
so nothing regresses.

`test_pairing_where_phone_learns_encryption_from_the_wire` is the regression test:
a phone that believes encryption is *off* must still end up with a working sealed
channel against a Mac that has it *on*.

## Reliability policy

* **UDP** for pose, IMU, gestures and frames. A retransmit stall on a pose packet
  is strictly worse than losing it, because the next pose supersedes it within
  milliseconds. Head-of-line blocking is the enemy of a headset.
* Reliability is layered only where it earns its keep: a heartbeat, ping-based RTT
  and loss accounting, session timeout, and reconnect backoff.
* Frames older than `render.drop_stale_ms` are **dropped, not shown**, so a stale
  pose cannot fight the predictor.
