"""Vector / quaternion / matrix primitives.

Conventions used everywhere in the project (fixed once, here):

* Right-handed coordinate system.
* ``X`` = right, ``Y`` = up, ``Z`` = toward the viewer (so ``-Z`` = forward).
* Quaternions are stored ``(w, x, y, z)`` and rotate a vector as ``q v q*``.
* Rotations compose left-to-right: ``(a * b)`` applies ``b`` first, then ``a``.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

EPS = 1e-9


# --------------------------------------------------------------------------- #
# Vec3
# --------------------------------------------------------------------------- #
class Vec3:
    """A 3-component vector. Lightweight wrapper over an ``np.ndarray``."""

    __slots__ = ("v",)

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.v = np.array([x, y, z], dtype=float)

    @staticmethod
    def from_array(a: Iterable[float]) -> "Vec3":
        out = Vec3()
        out.v = np.asarray(a, dtype=float).reshape(3).copy()
        return out

    @staticmethod
    def zero() -> "Vec3":
        return Vec3(0.0, 0.0, 0.0)

    @property
    def x(self) -> float:
        return float(self.v[0])

    @property
    def y(self) -> float:
        return float(self.v[1])

    @property
    def z(self) -> float:
        return float(self.v[2])

    def __add__(self, o: "Vec3") -> "Vec3":
        return Vec3.from_array(self.v + o.v)

    def __sub__(self, o: "Vec3") -> "Vec3":
        return Vec3.from_array(self.v - o.v)

    def __mul__(self, s: float) -> "Vec3":
        return Vec3.from_array(self.v * s)

    __rmul__ = __mul__

    def __neg__(self) -> "Vec3":
        return Vec3.from_array(-self.v)

    def dot(self, o: "Vec3") -> float:
        return float(np.dot(self.v, o.v))

    def cross(self, o: "Vec3") -> "Vec3":
        return Vec3.from_array(np.cross(self.v, o.v))

    def norm(self) -> float:
        return float(np.linalg.norm(self.v))

    def normalized(self) -> "Vec3":
        n = self.norm()
        return Vec3.from_array(self.v / n) if n > EPS else Vec3.zero()

    def to_array(self) -> np.ndarray:
        return self.v.copy()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Vec3({self.x:.4f}, {self.y:.4f}, {self.z:.4f})"

    def __eq__(self, o: object) -> bool:
        return isinstance(o, Vec3) and bool(np.allclose(self.v, o.v))


# --------------------------------------------------------------------------- #
# Quaternion
# --------------------------------------------------------------------------- #
class Quaternion:
    """Unit quaternion ``(w, x, y, z)`` representing an orientation."""

    __slots__ = ("w", "x", "y", "z")

    def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.w, self.x, self.y, self.z = float(w), float(x), float(y), float(z)

    # -- constructors ---------------------------------------------------- #
    @staticmethod
    def identity() -> "Quaternion":
        return Quaternion(1.0, 0.0, 0.0, 0.0)

    @staticmethod
    def from_array(a: Iterable[float]) -> "Quaternion":
        w, x, y, z = np.asarray(a, dtype=float).reshape(4)
        return Quaternion(w, x, y, z)

    @staticmethod
    def from_axis_angle(axis: Vec3, angle_rad: float) -> "Quaternion":
        ax = axis.normalized()
        h = angle_rad * 0.5
        s = math.sin(h)
        return Quaternion(math.cos(h), ax.x * s, ax.y * s, ax.z * s)

    @staticmethod
    def from_euler(x: float, y: float, z: float, order: str = "ZYX") -> "Quaternion":
        """Euler angles in radians.

        ``order`` names the axes from outermost (applied last / leftmost in the
        matrix product) to innermost. The default ``ZYX`` therefore yields
        ``R = Rz(yaw) * Ry(pitch) * Rx(roll)`` -- the standard aeronautical
        yaw-pitch-roll convention, and the exact inverse of :meth:`to_euler`.
        ``x``, ``y``, ``z`` are always roll, pitch, yaw about X, Y, Z.
        """
        q = Quaternion.identity()
        half = {"X": x * 0.5, "Y": y * 0.5, "Z": z * 0.5}
        axis = {
            "X": Quaternion(math.cos(half["X"]), math.sin(half["X"]), 0.0, 0.0),
            "Y": Quaternion(math.cos(half["Y"]), 0.0, math.sin(half["Y"]), 0.0),
            "Z": Quaternion(math.cos(half["Z"]), 0.0, 0.0, math.sin(half["Z"])),
        }
        for ch in reversed(order):
            q = axis[ch] * q
        return q

    # -- algebra --------------------------------------------------------- #
    def __mul__(self, o: "Quaternion") -> "Quaternion":
        return Quaternion(
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        )

    def conjugate(self) -> "Quaternion":
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def norm(self) -> float:
        return math.sqrt(self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z)

    def normalized(self) -> "Quaternion":
        n = self.norm()
        if n < EPS:
            return Quaternion.identity()
        return Quaternion(self.w / n, self.x / n, self.y / n, self.z / n)

    def dot(self, o: "Quaternion") -> float:
        return self.w * o.w + self.x * o.x + self.y * o.y + self.z * o.z

    def inverse(self) -> "Quaternion":
        return self.conjugate().normalized()

    def rotate(self, v: Vec3) -> Vec3:
        """Rotate vector ``v`` by this quaternion."""
        qv = Quaternion(0.0, v.x, v.y, v.z)
        r = self * qv * self.conjugate()
        return Vec3(r.x, r.y, r.z)

    def to_array(self) -> np.ndarray:
        return np.array([self.w, self.x, self.y, self.z], dtype=float)

    def to_matrix(self) -> np.ndarray:
        return quat_to_matrix(self)

    def to_euler(self, order: str = "ZYX") -> np.ndarray:
        """Return ``[x, y, z]`` Euler angles (radians) for the given order.

        ``order`` names the outer-to-inner axes, matching :meth:`from_euler`
        exactly (round-trips are exact for non-gimbal configurations).

        * ``ZYX`` - aeronautical, Z-up world (x=roll, y=pitch, z=yaw).
        * ``YXZ`` - the Y-up VR world used by this project
          (x=pitch, y=yaw, z=roll).  This is what :func:`ypr` uses.
        """
        R = self.to_matrix()
        if order == "ZYX":  # R = Rz(yaw) Ry(pitch) Rx(roll)
            sy = max(-1.0, min(1.0, -R[2, 0]))
            py = math.asin(sy)
            if abs(sy) < 1.0 - 1e-6:
                rx = math.atan2(R[2, 1], R[2, 2])
                rz = math.atan2(R[1, 0], R[0, 0])
            else:  # gimbal lock
                rx = math.atan2(-R[1, 2], R[1, 1])
                rz = 0.0
            return np.array([rx, py, rz])
        if order == "YXZ":  # R = Ry(yaw) Rx(pitch) Rz(roll)
            sp = max(-1.0, min(1.0, -R[1, 2]))
            pitch = math.asin(sp)
            if abs(sp) < 1.0 - 1e-6:
                yaw = math.atan2(R[0, 2], R[2, 2])
                roll = math.atan2(R[1, 0], R[1, 1])
            else:  # gimbal lock (looking straight up/down)
                yaw = math.atan2(-R[2, 0], R[0, 0])
                roll = 0.0
            return np.array([pitch, yaw, roll])
        raise ValueError(f"unsupported Euler order {order!r}")

    @staticmethod
    def slerp(a: "Quaternion", b: "Quaternion", t: float) -> "Quaternion":
        d = a.dot(b)
        if d < 0.0:  # take the short way round
            b = Quaternion(-b.w, -b.x, -b.y, -b.z)
            d = -d
        if d > 1.0 - 1e-6:
            return a.normalized()
        theta = math.acos(max(-1.0, min(1.0, d)))
        s = math.sin(theta)
        wa = math.sin((1.0 - t) * theta) / s
        wb = math.sin(t * theta) / s
        return Quaternion(
            a.w * wa + b.w * wb,
            a.x * wa + b.x * wb,
            a.y * wa + b.y * wb,
            a.z * wa + b.z * wb,
        ).normalized()

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Quaternion(w={self.w:.4f}, x={self.x:.4f}, y={self.y:.4f}, z={self.z:.4f})"


# --------------------------------------------------------------------------- #
# Matrix helpers
# --------------------------------------------------------------------------- #
def quat_to_matrix(q: Quaternion) -> np.ndarray:
    """Rotation matrix (3x3) from a quaternion."""
    q = q.normalized()
    w, x, y, z = q.w, q.x, q.y, q.z
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def matrix_to_quat(m: np.ndarray) -> Quaternion:
    """Quaternion from a rotation matrix (Shepperd's method - numerically stable)."""
    m = np.asarray(m, dtype=float).reshape(3, 3)
    tr = float(np.trace(m))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return Quaternion(w, x, y, z).normalized()


def rotation_matrix_to_euler_zyx(m: np.ndarray) -> np.ndarray:
    return matrix_to_quat(m).to_euler("ZYX")


#: Up direction of the VR world. Y-up, matching OpenGL / WebXR.
WORLD_UP = np.array([0.0, 1.0, 0.0])


def quat_from_ypr(yaw: float, pitch: float, roll: float) -> Quaternion:
    """Build an orientation from yaw (about Y), pitch (about X), roll (about Z)."""
    return Quaternion.from_euler(pitch, yaw, roll, order="YXZ")


def quat_to_ypr(q: Quaternion) -> tuple:
    """Return ``(yaw, pitch, roll)`` for the Y-up world."""
    pitch, yaw, roll = q.to_euler("YXZ")
    return float(yaw), float(pitch), float(roll)


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """OpenGL-style view matrix (world -> camera, camera looks down -Z)."""
    eye = np.asarray(eye, dtype=float).reshape(3)
    target = np.asarray(target, dtype=float).reshape(3)
    up = np.asarray(up, dtype=float).reshape(3)
    f = target - eye
    n = np.linalg.norm(f)
    f = f / n if n > EPS else np.array([0.0, 0.0, -1.0])
    s = np.cross(f, up)
    n = np.linalg.norm(s)
    s = s / n if n > EPS else np.array([1.0, 0.0, 0.0])
    u = np.cross(s, f)
    view = np.eye(4)
    view[0, :3], view[1, :3], view[2, :3] = s, u, -f
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def perspective(fovy_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Standard OpenGL perspective projection."""
    f = 1.0 / math.tan(fovy_rad * 0.5)
    proj = np.zeros((4, 4), dtype=float)
    proj[0, 0] = f / aspect
    proj[1, 1] = f
    proj[2, 2] = (far + near) / (near - far)
    proj[2, 3] = (2.0 * far * near) / (near - far)
    proj[3, 2] = -1.0
    return proj
