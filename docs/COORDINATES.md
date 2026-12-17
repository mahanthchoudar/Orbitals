# Coordinates and rotation conventions

Conventions are the classic source of invisible VR bugs: the world looks right
until you turn around, and then everything is mirrored. So they are fixed once,
written down, and funnelled through a single module.

## The world frame

**Right-handed, Y-up, looking down -Z.**

| Axis | Direction |
| --- | --- |
| +X | right |
| +Y | **up** |
| -Z | forward (the direction the camera looks) |

This is the same convention as OpenGL, WebXR, and ARCore, which is why almost
nothing needs converting. `WORLD_UP = (0, 1, 0)`.

Deliberately **not** Z-up. A Z-up world (common in robotics and some game engines)
would require a rotation everywhere a camera is built, and an earlier version of
this project had exactly that bug in the orientation filter: it corrected against
"gravity points down -Z" while the phone was reporting gravity along +Y, so the
horizon tilted whenever you turned. The fix was not a patch but a rewrite of the
filter to take an explicit `world_up`.

## Quaternions

* Stored **`(w, x, y, z)`** — scalar first.
* Rotations compose **left to right**: `q = q_a * q_b` means "apply `b`, then `a`".
* `Pose.orientation` maps **body axes → world frame**. `Pose.position` is in the
  world frame.
* `android_arc_to_vr_world()` reorders ARCore's `(x, y, z, w)` to `(w, x, y, z)`.
  That reordering is the only work it does, because the axes already agree.

`Quaternion.from_euler(roll, pitch, yaw, order)` and `to_euler(order)` round-trip
**exactly** for the supported orders. An earlier version composed the rotations in
the reverse order relative to `to_euler`, so a value that went out did not come
back; that is now a regression test.

## Euler order: `YXZ` for the Y-up world

For a Y-up world, the natural decomposition is:

| Component | Axis | Name |
| --- | --- | --- |
| x | X | pitch |
| y | **Y** | yaw |
| z | Z | roll |

So the project's helper order is **`YXZ`** (`quat_from_ypr` / `quat_to_ypr` in
`shared/mathx.py`). The `ZYX` order that is also supported is the *aeronautical*
convention (x=roll, y=pitch, z=yaw) and is used where a caller explicitly wants
it — but it is not the default, because applying it in a Y-up world silently
mislabels pitch as roll.

Confusingly, both orders have "yaw about Y". The difference is which of the two
remaining axes is applied first, and therefore which one a non-zero magnitude
"reads" as. Pick `YXZ` unless you specifically want aerospace semantics.

## Sign conventions worth stating

* `Pose.forward()` is `orientation.rotate((0, 0, -1))` — the **-Z** axis.
* `Pose.up()` is the rotated **+Y** axis.
* Gravity reported by an Android accelerometer at rest, held level, is
  approximately **`(0, +9.81, 0)`** in body axes (the accelerometer measures the
  proper acceleration supporting the device, i.e. up, not the gravity vector's
  "down"). The filter corrects against the explicit `world_up`, so it never
  assumes Z-up.
* Yaw is about the world's **+Y** axis, and positive yaw turns to the right.

## Hand landmark space

Hand landmarks live in **normalised camera space**: `x, y ∈ [0, 1]` across the
image, plus a relative `z` depth. They are *not* world units. Two things follow:

1. **Thresholds are normalised by palm width** (index MCP ↔ pinky MCP), not by
   wrist distance or image size. Palm width is the closest thing to a scale
   invariant available from landmarks alone, so a small hand near the camera and a
   large hand far away produce the same pinch decision.
2. **A ray, not a point, does the grabbing.** `HandRayMapper` turns the
   normalised point into a world ray from the eye, and the scene is raycast
   against it. This is why grabbing works no matter how far away the object is.

Drag movement uses a **fixed plane at the grab distance** rather than the raw
per-frame depth, because landmark depth is by far the noisiest component and
using it directly makes grabbed objects jitter along the view axis.

## Where the conversions live

| Conversion | Module | Notes |
| --- | --- | --- |
| ARCore pose → VR world | `shared/pose.py` | quaternion reorder + origin rebase |
| Body → world rotations | `shared/mathx.py` | one composition order |
| Euler ↔ quaternion | `shared/mathx.py` | `YXZ` default, exact round-trip |
| Normalised hand → world ray | `spatial/interaction.py` | needs the current head pose |
| World → camera view matrix | `shared/pose.py` | `view_matrix()`, camera looks down -Z |
| Per-eye projection | `vr/stereo.py` | lens FOV vertical, aspect-derived horizontal |
| Distortion maps | `vr/lens.py` | `(H, W)` per-channel source coordinates |

Nothing else in the codebase is allowed to do axis surgery. If you find yourself
writing a `-1` in front of a Z somewhere else, the conversion is in the wrong
place.
