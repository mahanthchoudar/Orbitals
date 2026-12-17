# Hardware

## What "Samsung Galaxy M6" means here

"Samsung Galaxy M6" is not an unambiguous model name. The closest real device is
the **Samsung Galaxy M06 / M06 5G**. Everything below describes that phone, and
the working assumption for this project is:

> **Samsung Galaxy M06 5G, model SM-M066B.**

If your phone is a different M-series device, the system still works — but change
`config/*.json` → `display.panel_width_px` / `panel_height_px` / `refresh_hz` to
match your panel, because the stereo geometry depends on them and
`AppConfig.validate()` will refuse a configuration whose eyes cannot fit.

## Verified specifications

| | |
| --- | --- |
| Display | 6.74" PLS LCD, **720 x 1600**, ~260 ppi, **90 Hz**, 800 nits (HBM) |
| SoC | MediaTek **Dimensity 6300** (6 nm) |
| CPU | 2x Cortex-A76 @ 2.4 GHz + 6x Cortex-A55 @ 2.0 GHz |
| GPU | Mali-G57 MC2 |
| Memory / storage | 4 or 6 GB RAM, 64 or 128 GB |
| OS | Android 15, up to 4 major updates, One UI Core 7.0 |
| Rear camera | 50 MP f/1.8 PDAF + auxiliary; 1080p30 video |
| Front camera | 8 MP |
| USB | Type-C **2.0** (no DisplayPort alt mode), OTG |
| Wi-Fi | 802.11 a/b/g/n/ac, dual-band |
| Bluetooth | 5.3 |
| Sensors | accelerometer, gyroscope, proximity, compass, side fingerprint |

### What that means for this project

* **The panel is the display.** 720x1600 used in landscape as 1600x720, split into
  two 640x720 eyes plus margin. 90 Hz gives 3x headroom over the 30 FPS target.
* **Gyro + accelerometer are present**, which is the minimum for real 6DoF
  orientation. The manifest makes both *required*, so the app cannot be installed
  somewhere it cannot work. There is no magnetometer-only or accel-only mode that
  would quietly become 3DoF.
* **The codec hardware is not the bottleneck.** The Dimensity 6300 carries a
  2160p-class H.264/H.265 block with 4K30 capability. 720p30 is trivial for it.
  Encoding on the phone is *free* in the sense that it does not compete with the
  CPU work.
* **USB 2.0 has no video alt mode.** There is no wired display path; the link is
  Wi-Fi. USB is for charging and ADB only.
* **Wi-Fi 5 (802.11ac) dual-band is the real constraint.** See the bandwidth
  section below.

## ARCore support: **unresolved**

Whether the Galaxy M06 / M06 5G is on Google's ARCore certification list could not
be confirmed. Google's device list page returned a truncated list that did not
reach the M06, and searches found no authoritative confirmation either way.
Comparisons that mention "Gyro (Support ARCore)" next to other phones are not
evidence.

**This is deliberately not a blocker.** The design treats ARCore as an
*optimisation*, not a requirement:

| | ARCore available | ARCore unavailable |
| --- | --- | --- |
| 6DoF source | phone, ARCore pose | Mac-side VIO (IMU + camera) |
| Wire traffic | one 41-byte pose per frame | 200 Hz IMU batches + 2 Mbps H.264 camera |
| Phone CPU | ARCore is a hardware/OS-optimised path | camera encode only |
| Mac CPU | almost nothing for tracking | the VIO pipeline |
| Quality | Google-tuned, relocalises | depends on scene texture and light |

How to settle it on real hardware:

```bash
adb install android/app/build/outputs/apk/debug/app-debug.apk
adb logcat -s VrLink.ARCore VrLink.Main
```

The app logs its probe result at startup:

* `ARCore session started` → ARCore works; the phone is sending poses.
* `ARCore not installed`, `ARCore unsupported here`, or `ARCore probe
  inconclusive` → the Mac is running VIO.

The status line on the phone's setup panel says the same thing in words, so you
can read it inside the headset. The `Availability` mapping is exact rather than
using `isSupported()`, because that method is also true for
*not installed* devices and would send us into a session that throws.

## Bandwidth: the one genuinely tight constraint

This is the physics of the link, and no code should pretend otherwise.

| Stream | Size | At 30 FPS |
| --- | --- | --- |
| 720p stereo composite, **raw RGB** | 1280x720x3 = **2.77 MB/frame** | **~83 MB/s (665 Mbps)** |
| 720p stereo, **H.264 @ ~12 Mbps** | ~50 KB/frame | **~1.5 MB/s (12 Mbps)** |
| Phone camera, H.264 @ 2 Mbps | ~8 KB/frame | **~0.25 MB/s (2 Mbps)** |

802.11ac in practice delivers tens to a few hundred Mbps. Raw RGB at 720p is
therefore **not viable over Wi-Fi**, and the project says so rather than shipping a
path that mysteriously shows a black screen.

What actually happens:

* The wire format **does** fragment frames correctly (see `docs/PROTOCOL.md`), so
  raw RGB works at reduced resolutions — this is what the end-to-end tests use,
  and it is verified over real UDP sockets.
* For full-resolution 720p, the Mac must encode with H.264/H.265 and the phone
  decodes onto the display surface with `MediaCodec`. `StereoRenderer` already
  implements that receive path.
* The Mac-side encoder **is** implemented: `network.video_codec = h264` makes
  `MacApplication._send_frame` send libx264 Annex-B access units (PyAV, the
  `video` extra) instead of raw pixels — measured 0.33 MB for 24 frames over real
  UDP versus 24.6 MB raw. What remains unverified is the phone side: the M06's
  `MediaCodec` has never been handed this stream.

## Optics (DIY, not measured)

The lens model is a **generic cardboard-class** headset, not a calibration of your
specific lenses:

| Parameter | Value | Where |
| --- | --- | --- |
| IPD | 63 mm | `display.ipd_mm` |
| Lens FOV | 90° | `display.lens_fov_deg` |
| Eye-to-screen | 45 mm | `display.lens_eye_to_screen_mm` |
| Barrel distortion | k1 = 0.22, k2 = 0.10 | `display.lens_distortion_k` |
| Chromatic aberration | 0.006 | `display.chromatic_aberration` |

The vertical FOV is the lens FOV; the horizontal FOV is derived from the per-eye
aspect (83.3° for a 640x720 eye).

If the image looks pincushioned, `k1`/`k2` are too strong; if it looks
barrel-distorted through the lens, they are too weak. `vr/lens.py` also exports
`radial_undistort_lookup()`, which returns the same map as a `(H, W, 2)` array so
the identical calibrated numbers can drive a shader later without re-deriving
anything.
