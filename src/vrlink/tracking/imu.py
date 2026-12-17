"""Inertial tracking: a complementary AHRS plus a dead-reckoning position stage.

Orientation is drift-corrected and usable on its own. Position from an IMU
alone *always* drifts (double integration of a noisy accelerometer); that is
physics, not a bug. This module therefore exposes two clearly-labelled
products:

* :class:`ComplementaryAHRS` - attitude, corrected by gravity (and optionally
  the magnetometer). This is the reliable part.
* :class:`ImuIntegrator` - attitude plus dead-reckoned velocity/position with
  zero-velocity updates and continuous gyro bias estimation. Its position is a
  *prediction*, which the VIO stage (``vio.py``) corrects.

Convention note (this is where naive implementations break): the VR world is
**Y-up**, and an Android phone's accelerometer reads roughly ``(0, +9.81, 0)``
at rest. The filter therefore corrects against an explicit ``world_up`` of
``(0, 1, 0)`` rather than hard-coding a Z-up assumption. Getting this wrong
makes the filter fight gravity and injects phantom roll/pitch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..shared.mathx import WORLD_UP, Quaternion, Vec3

GRAVITY = 9.80665


def _unit3(a) -> Optional[np.ndarray]:
    a = np.asarray(a, dtype=float).reshape(3)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-9 else None


class ComplementaryAHRS:
    """Mahony-style explicit complementary filter (body -> world).

    ``update`` takes a body-frame gyro (rad/s) and accelerometer; the
    accelerometer is used only to correct the gravity-aligned components, which
    is exactly what a gyroscope cannot observe for free.

    Now includes continuous gyro bias estimation for long-term yaw stability.
    """

    def __init__(self, kp: float = 1.5, ki: float = 0.005,
                 world_up=WORLD_UP, sample_hz: float = 200.0,
                 use_magnetometer: bool = False,
                 bias_kp: float = 0.001):
        self.kp = float(kp)
        self.ki = float(ki)
        self.bias_kp = float(bias_kp)  # Gyro bias correction gain
        self.world_up = np.asarray(world_up, dtype=float).reshape(3)
        n = np.linalg.norm(self.world_up)
        self.world_up = self.world_up / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])
        self.sample_hz = float(sample_hz)
        self.use_magnetometer = bool(use_magnetometer)
        self.q = Quaternion.identity()
        self.integral = np.zeros(3)
        self.gyro_bias = np.zeros(3)  # Continuous gyro bias estimate
        self.last_t_ns: Optional[int] = None

    def reset(self) -> None:
        self.q = Quaternion.identity()
        self.integral[:] = 0.0
        self.gyro_bias[:] = 0.0
        self.last_t_ns = None

    def update(self, gyro, accel, mag=None, dt: Optional[float] = None) -> Quaternion:
        dt = 1.0 / self.sample_hz if dt is None else float(dt)
        dt = max(1e-6, dt)

        gyro = np.asarray(gyro, dtype=float).reshape(3)
        # Subtract estimated gyro bias
        g = gyro - self.gyro_bias
        correction = np.zeros(3)

        a_hat = _unit3(accel)
        if a_hat is not None:
            # Body-frame direction the filter currently believes is "up".
            up_est = self.q.conjugate().rotate(Vec3.from_array(self.world_up)).v
            correction += np.cross(a_hat, up_est)

        if self.use_magnetometer and mag is not None:
            m_hat = _unit3(mag)
            if m_hat is not None:
                # Horizontal magnetic reference cancels tilt but keeps yaw.
                m_body = m_hat
                up_est = self.q.conjugate().rotate(Vec3.from_array(self.world_up)).v
                m_h = m_body - up_est * float(np.dot(m_body, up_est))
                m_world_ref = self.q.rotate(Vec3.from_array(m_h)).v
                ref_up = self.world_up
                m_world_ref = m_world_ref - ref_up * float(np.dot(m_world_ref, ref_up))
                if np.linalg.norm(m_world_ref) > 1e-6:
                    ref_body = self.q.conjugate().rotate(Vec3.from_array(m_world_ref)).v
                    correction += np.cross(m_h, ref_body) * 0.5

        if self.ki > 0.0:
            self.integral += self.ki * correction * dt
            g = g + self.kp * correction + self.integral
        else:
            g = g + self.kp * correction

        # dq/dt = 0.5 * q (x) (0, omega_body) for a body->world quaternion.
        q = self.q
        dq = Quaternion(
            -q.x * g[0] - q.y * g[1] - q.z * g[2],
            q.w * g[0] + q.y * g[2] - q.z * g[1],
            q.w * g[1] - q.x * g[2] + q.z * g[0],
            q.w * g[2] + q.x * g[1] - q.y * g[0],
        )
        self.q = Quaternion(
            q.w + 0.5 * dq.w * dt,
            q.x + 0.5 * dq.x * dt,
            q.y + 0.5 * dq.y * dt,
            q.z + 0.5 * dq.z * dt,
        ).normalized()

        # Continuous gyro bias estimation: when stationary, the residual
        # correction after convergence is the bias. Use a slow integrator.
        if self.bias_kp > 0.0:
            a_mag = float(np.linalg.norm(accel))
            is_stationary = abs(a_mag - GRAVITY) < 0.05 * GRAVITY and np.linalg.norm(gyro) < 0.1
            if is_stationary and self.ki > 0.0:
                # The integral term converges to the negative of the bias
                self.gyro_bias += self.bias_kp * self.integral * dt
                # Clamp bias to reasonable values
                self.gyro_bias = np.clip(self.gyro_bias, -0.5, 0.5)

        return self.q


# Backwards-friendly alias. The implementation is Mahony (explicit
# complementary); it replaces an earlier Madgwick port whose Z-up gravity
# assumption was wrong for Android and for this project's Y-up world.
MadgwickAHRS = ComplementaryAHRS


@dataclass
class ImuSample:
    t_ns: int
    accel: np.ndarray   # m/s^2, device frame
    gyro: np.ndarray    # rad/s, device frame
    mag: Optional[np.ndarray] = None


class ImuIntegrator:
    """Attitude + dead-reckoned pose with zero-velocity update (ZUPT).

    Position is explicitly opaque: callers must treat it as a prediction that
    VIO/ARCore refines. The ``dynamic`` gate keeps gravity correction from
    firing during strong motion, where the accelerometer is not measuring
    gravity at all.

    Now includes continuous gyro bias estimation for improved long-term stability.
    """

    def __init__(self, kp: float = 1.5, ki: float = 0.005, sample_hz: float = 200.0,
                 zero_velocity_update: bool = True, accel_reject_g: float = 0.35,
                 use_magnetometer: bool = False,
                 bias_kp: float = 0.001):
        self.ahrs = ComplementaryAHRS(kp, ki, WORLD_UP, sample_hz, use_magnetometer, bias_kp)
        self.sample_hz = float(sample_hz)
        self.zupt = bool(zero_velocity_update)
        self.accel_reject_g = float(accel_reject_g)
        self.velocity = np.zeros(3)
        self.position = np.zeros(3)
        self.last_t_ns: Optional[int] = None
        # Gravity points *down* in a Y-up world. The accelerometer reads the
        # reaction, so at rest it measures +up; we remove that below.
        self.gravity_world = np.array([0.0, GRAVITY, 0.0])
        self._rest_mag: Optional[float] = None

    def reset(self, position=None) -> None:
        self.ahrs.reset()
        self.velocity[:] = 0.0
        self.position = np.zeros(3) if position is None else np.asarray(position, float).reshape(3)
        self.last_t_ns = None
        self._rest_mag = None

    def update(self, sample: ImuSample) -> tuple:
        if self.last_t_ns is None:
            dt = 1.0 / self.sample_hz
        else:
            dt = max(1e-4, min(0.1, (sample.t_ns - self.last_t_ns) / 1e9))
        self.last_t_ns = sample.t_ns

        accel = np.asarray(sample.accel, dtype=float).reshape(3)
        gyro = np.asarray(sample.gyro, dtype=float).reshape(3)
        mag = None if sample.mag is None else np.asarray(sample.mag, dtype=float).reshape(3)

        a_mag = float(np.linalg.norm(accel))
        if self._rest_mag is None and a_mag > 1e-3:
            self._rest_mag = a_mag
        rest = self._rest_mag if self._rest_mag else GRAVITY
        dynamic = abs(a_mag - rest) > self.accel_reject_g * GRAVITY

        kp_backup = self.ahrs.kp
        if dynamic:
            self.ahrs.kp = kp_backup * 0.1
        q = self.ahrs.update(gyro, accel, mag, dt)
        self.ahrs.kp = kp_backup

        a_world = q.rotate(Vec3.from_array(accel)).v - self.gravity_world
        gyro_mag = float(np.linalg.norm(gyro))

        if self.zupt and not dynamic and gyro_mag < 0.15:
            self.velocity *= max(0.0, 1.0 - 8.0 * dt)
            if np.linalg.norm(self.velocity) < 1e-3:
                self.velocity[:] = 0.0
            a_world[:] = 0.0

        self.velocity += a_world * dt
        self.position += self.velocity * dt
        return q, self.position.copy(), self.velocity.copy()
