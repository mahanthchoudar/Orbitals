# Security policy

## Supported versions

VRLink is pre-1.0. Security fixes land on `main`; there are no maintained
release branches yet. Check the release notes for the version you run.

## Reporting a vulnerability

Please **do not open a public issue** for a vulnerability. Use the repository's
private reporting channel: GitHub → **Security** → **Report a vulnerability**
(Security Advisories). If that is unavailable, open a minimal public issue
asking a maintainer to contact you, without exploit details.

Include the version/commit, what an attacker gains, and the smallest
reproduction you have. You will get an acknowledgement, an assessment, and a
credit in the advisory unless you prefer otherwise.

## What the design protects

This is a **LAN system**, not an internet service. The threat model is a shared
local network: someone on the same Wi-Fi trying to drive the Mac, spoof pose or
gesture traffic, or read the display stream.

| Property | Mechanism |
| --- | --- |
| Only a device with the pairing code may drive the Mac | 6-digit code, HMAC-SHA256 challenge/response over a Mac nonce + phone nonce |
| Session keys are per pairing | HKDF-style `SHA256` expansion of `code ‖ phone_nonce ‖ mac_nonce`, split into directional keys |
| Traffic is authenticated | Encrypt-then-MAC: every sealed datagram carries an 8-byte counter and a 32-byte HMAC-SHA256 tag, verified before decryption |
| Replays are rejected | Per-direction counter set (bounded to 4096 entries) |
| Media is not readable on the wire | SHA-256 counter-mode keystream, enabled with `--encrypt` (and negotiated with the phone) |
| Secrets are not written to disk | The phone does not persist the pairing code; the Mac prints a fresh one per run |
| No public exposure by default | The server binds the LAN interface only; there is no cloud relay, no UPnP, no port forwarding |

## Known limitations (read these)

1. **The cipher is home-grown.** `SHA256(key ‖ nonce ‖ counter)` as a keystream
   with HMAC-SHA256 is a sound construction *shape*, but it is not a reviewed
   AEAD such as AES-GCM or ChaCha20-Poly1305. It has not been independently
   audited. Treat confidentiality as "better than plaintext on a shared Wi-Fi",
   not as a guarantee against a determined attacker.
2. **No forward secrecy.** Session keys are derived from the pairing code and
   nonces; compromising the code compromises past recorded sessions that used
   encryption.
3. **Six digits is a small secret, and guessing is not rate-limited.** A wrong
   code is rejected and logged, but there is no attempt counter, lockout or
   backoff per address, so an attacker on the LAN can keep trying. Restart the
   server to invalidate the code if you suspect exposure, and pair only on a
   network you trust.
4. **Encryption is opt-in** (`vrlink-server --encrypt`). Without it, pose,
   gesture and IMU traffic is plaintext; only authentication is guaranteed.
5. **No device attestation.** Any device that learns the code can pair. There is
   no per-device identity, revocation list or certificate.
6. **The pairing code is printed to the terminal and the log**, so anyone who
   can read the Mac's console during a session can pair. Do not share logs from
   a live session.
7. **Denial of service is possible on a LAN**: a flood of UDP traffic can starve
   the frame loop. This is a local-network tool; do not bind it to an untrusted
   interface.

## Dependency security

The Python runtime depends on `numpy` only; `av` (PyAV) is optional for H.264.
The Android app depends on ARCore and the platform codecs. Run
`pip-audit` and the Android dependency report before a release:

```bash
.venv/bin/python -m pip install pip-audit && .venv/bin/python -m pip-audit
cd android && ./gradlew :app:dependencies --configuration debugRuntimeClasspath
```

Reports of vulnerable transitive dependencies are welcome as normal issues.
