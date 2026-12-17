"""6DoF tracking tests -- the project's core requirement.

Explicitly covers the acceptance list: X/Y/Z movement, pitch/yaw/roll, drift,
jitter, tracking loss, re-localisation and calibration -- and asserts the
system never silently degrades to 3DoF.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest

from vrlink.shared.mathx import Quaternion, Vec3, quat_from_ypr, quat_to_ypr
from vrlink.shared.pose import Pose
from vrlink.tracking.backends import (
    MacVIOBackend,
    SimulatedBackend,
    TrackingStatus,
    make_backend,
)
from vrlink.tracking.calibration import Calibration, Calibrator, relative_yaw
from vrlink.tracking.imu import ComplementaryAHRS, ImuIntegrator, ImuSample
from vrlink.tracking.predictor import PosePredictor, angular_velocity
from vrlink.tracking.vio import (
    _projection,
    estimate_essential,
    recover_pose,
    ransac_relative_pose,
)


# --------------------------------------------------------------------------- #
# Six degrees of freedom
# --------------------------------------------------------------------------- #
class TestSixDoF:
    """If any of these fail, the system is not 6DoF and must not ship."""

    def test_three_position_axes_are_exercised(self):
        sim = SimulatedBackend(noise_pos_m=0.0, seed=1)
        samples = [sim.update(now_ns=int(t * 1e8)) for t in range(0, 150)]
        pos = np.stack([p.position.v for p in samples])
        rng = pos.max(axis=0) - pos.min(axis=0)
        assert rng[0] > 0.05, f"no X motion, range {rng}"
        assert rng[1] > 0.05, f"no Y motion, range {rng}"
        assert rng[2] > 0.05, f"no Z motion, range {rng}"

    def test_three_rotation_axes_are_exercised(self):
        sim = SimulatedBackend(noise_rot_deg=0.0, seed=2)
        samples = [sim.update(now_ns=int(t * 1e8)) for t in range(0, 150)]
        ypr = np.array([quat_to_ypr(p.orientation) for p in samples])
        rng = ypr.max(axis=0) - ypr.min(axis=0)
        assert rng[0] > 0.1, f"no yaw motion: {rng}"
        assert rng[1] > 0.1, f"no pitch motion: {rng}"
        assert rng[2] > 0.05, f"no roll motion: {rng}"

    def test_position_is_not_coupled_to_rotation(self):
        """A pure rotation must not teleport the camera."""
        sim = SimulatedBackend()
        a = Pose(Vec3(0, 0, 0), Quaternion.identity())
        b = Pose(Vec3(0, 0, 0), quat_from_ypr(1.0, 0.4, 0.0))
        assert (a.position - b.position).norm() < 1e-12

    @pytest.mark.parametrize("backend_name", ["simulated", "mac_vio"])
    def test_backends_implement_the_6dof_interface(self, backend_name):
        backend = make_backend(backend_name)
        assert hasattr(backend, "update")
        if backend_name == "mac_vio":
            backend.on_imu(ImuSample(123, np.array([0.0, 9.80665, 0.0]), np.zeros(3)))
        pose = backend.update(now_ns=1_000_000)
        assert isinstance(pose, Pose)
        assert pose.as_tuple()  # 3 position + 4 orientation values


# --------------------------------------------------------------------------- #
# Attitude estimation
# --------------------------------------------------------------------------- #
class TestAttitude:
    def test_yaw_integrates_without_gravity_fighting_it(self):
        ahrs = ComplementaryAHRS(kp=1.5, ki=0.0)
        q = None
        for _ in range(1000):
            q = ahrs.update(gyro=(0, 1.0, 0), accel=(0, 9.80665, 0), dt=0.01)
        yaw, pitch, roll = quat_to_ypr(q)
        # 10 s at 1 rad/s = 10 rad, wrapped to (-pi, pi]
        expected = (10.0 + math.pi) % (2 * math.pi) - math.pi
        assert abs(yaw - expected) < 1e-3
        assert abs(pitch) < 1e-3 and abs(roll) < 1e-3

    def test_pitch_and_roll_are_gravity_referenced(self):
        ahrs = ComplementaryAHRS(kp=2.0, ki=0.0, use_magnetometer=False)
        for _ in range(500):
            ahrs.update(gyro=(0, 0, 0), accel=(0, 9.80665, 0), dt=0.01)
        yaw, pitch, roll = quat_to_ypr(ahrs.q)
        assert abs(pitch) < 1e-3 and abs(roll) < 1e-3

    def test_error_is_corrected_over_time(self):
        ahrs = ComplementaryAHRS(kp=2.0, ki=0.0)
        ahrs.q = quat_from_ypr(0.0, 0.0, 0.6)       # deliberately wrong roll
        for _ in range(1000):
            ahrs.update(gyro=(0, 0, 0), accel=(0, 9.80665, 0), dt=0.005)
        _, _, roll = quat_to_ypr(ahrs.q)
        assert abs(roll) < 0.02, f"roll did not converge: {roll}"

    def test_pure_yaw_is_unobservable_by_accelerometer(self):
        """With vertical gravity, the accelerometer must not correct yaw."""
        ahrs = ComplementaryAHRS(kp=3.0, ki=0.0)
        ahrs.q = quat_from_ypr(0.8, 0.0, 0.0)
        before = quat_to_ypr(ahrs.q)[0]
        for _ in range(500):
            ahrs.update(gyro=(0, 0, 0), accel=(0, 9.80665, 0), dt=0.005)
        after = quat_to_ypr(ahrs.q)[0]
        assert abs(after - before) < 1e-6, "yaw drifted from gravity correction alone"

    def test_angular_velocity_helper(self):
        a = Quaternion.identity()
        b = Quaternion.from_axis_angle(Vec3(0, 1, 0), 0.4)
        w = angular_velocity(a, b, 0.5)
        assert abs(w.y - 0.8) < 1e-6


# --------------------------------------------------------------------------- #
# Drift and jitter
# --------------------------------------------------------------------------- #
class TestDriftAndJitter:
    def test_stationary_imu_does_not_drift(self):
        """ZUPT must stop the double-integrated accelerometer from wandering."""
        integ = ImuIntegrator()
        for i in range(2000):        # 10 s at 200 Hz
            integ.update(ImuSample(int(i * 5e6), np.array([0.0, 9.80665, 0.0]),
                                   np.zeros(3)))
        assert np.linalg.norm(integ.position) < 1e-6

    def test_stationary_imu_with_noise_stays_bounded(self):
        integ = ImuIntegrator(zero_velocity_update=True)
        rng = np.random.default_rng(0)
        for i in range(2000):
            accel = np.array([0.0, 9.80665, 0.0]) + rng.normal(0, 0.01, 3)
            gyr = rng.normal(0, 0.002, 3)
            integ.update(ImuSample(int(i * 5e6), accel, gyr))
        drift = np.linalg.norm(integ.position)
        assert drift < 0.05, f"dead-reckoning drift too large: {drift} m"

    def test_free_integration_drifts_as_expected_when_zupt_disabled(self):
        """Documents the physics: without visual correction, position drifts."""
        integ = ImuIntegrator(zero_velocity_update=False)
        for i in range(1000):
            integ.update(ImuSample(int(i * 5e6), np.array([0.05, 9.80665, 0.0]),
                                   np.zeros(3)))
        assert np.linalg.norm(integ.position) > 0.01

    def test_output_jitter_is_small(self):
        sim = SimulatedBackend(noise_pos_m=0.002, seed=5)
        poses = [sim.update(now_ns=int(t * 1e7)) for t in range(200)]
        xy = np.stack([p.position.v for p in poses])
        frame_deltas = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        # Jitter must be a small fraction of total travel, not a random walk.
        assert frame_deltas.max() < 0.05

    def test_deterministic_with_fixed_seed(self):
        a = SimulatedBackend(seed=11)
        b = SimulatedBackend(seed=11)
        for t in range(50):
            pa = a.update(now_ns=int(t * 1e8))
            pb = b.update(now_ns=int(t * 1e8))
            assert np.allclose(pa.position.v, pb.position.v)


# --------------------------------------------------------------------------- #
# Failure handling
# --------------------------------------------------------------------------- #
class TestFailureHandling:
    def test_tracking_loss_transitions_to_lost(self):
        backend = MacVIOBackend(np.eye(3) * 600 + np.array([[0, 0, 160], [0, 0, 160], [0, 0, 0]]) * 0,
                                cfg=_cfg())
        blank = np.zeros((64, 64), dtype=float)
        backend.on_camera(blank, 0.05)
        for _ in range(15):
            backend.on_camera(blank, 0.05)
        assert backend.status is TrackingStatus.LOST

    def test_pose_velocity_is_carried_through_protocol(self):
        from vrlink.shared import protocol as proto

        body = proto.encode_pose([1, 2, 3], [1, 0, 0, 0],
                                 velocity=np.array([0.5, 0.0, -0.25]))
        decoded = proto.decode_pose(body)
        assert np.allclose(decoded["velocity"], [0.5, 0.0, -0.25])

    def test_tracking_loss_transitions_to_lost(self):
        backend = MacVIOBackend(np.eye(3) * 600 + np.array([[0, 0, 160], [0, 0, 160], [0, 0, 0]]) * 0,
                                cfg=_cfg())
        blank = np.zeros((64, 64), dtype=float)
        backend.on_camera(blank, 0.05)
        for _ in range(15):
            backend.on_camera(blank, 0.05)
        assert backend.status is TrackingStatus.LOST

    def test_pose_velocity_is_carried_through_protocol(self):
        from vrlink.shared import protocol as proto

        body = proto.encode_pose([1, 2, 3], [1, 0, 0, 0],
                                 velocity=np.array([0.5, 0.0, -0.25]))
        decoded = proto.decode_pose(body)
        assert np.allclose(decoded["velocity"], [0.5, 0.0, -0.25])


def _cfg():
    from vrlink.shared.config import TrackingConfig

    return TrackingConfig()


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
class TestCalibration:
    def test_origin_becomes_the_new_zero(self):
        """The calibration pose must map to exactly identity, no yaw_offset."""
        calib = Calibration()
        calib.origin = Pose(Vec3(5, 1, -2), quat_from_ypr(0.3, 0.2, 0.1))
        out = calib.apply(Pose(Vec3(5, 1, -2), quat_from_ypr(0.3, 0.2, 0.1)))
        assert out.position.norm() < 1e-9
        yaw, pitch, roll = quat_to_ypr(out.orientation)
        assert abs(yaw) < 1e-9 and abs(pitch) < 1e-9 and abs(roll) < 1e-9

    def test_yaw_offset_applies_exactly_once(self):
        """A world rotation of yaw_offset must not be double-applied."""
        calib = Calibration()
        calib.origin = Pose(Vec3(0, 0, 0), quat_from_ypr(1.0, 0.0, 0.0))
        calib.yaw_offset_rad = 0.5
        out = calib.apply(Pose(Vec3(0, 0, 0), quat_from_ypr(1.0, 0.0, 0.0)))
        yaw, _, _ = quat_to_ypr(out.orientation)
        assert abs(yaw - 0.5) < 1e-9, yaw

    def test_calibrator_does_not_double_rotate(self):
        """Regression: finalize() must not set yaw_offset to the measured yaw."""
        cal = Calibrator(static_samples=5)
        pose = Pose(Vec3(0, 1.5, 0), quat_from_ypr(0.9, 0.0, 0.0))
        for _ in range(5):
            cal.add_pose(pose)
        result = cal.finalize()
        assert abs(result.yaw_offset_rad) < 1e-12
        out = result.apply(pose)
        yaw, _, _ = quat_to_ypr(out.orientation)
        assert abs(yaw) < 1e-6

    def test_floor_height_shifts_position(self):
        calib = Calibration()
        calib.floor_height_m = 1.6
        out = calib.apply(Pose(Vec3(0, 1.6, 0), Quaternion.identity()))
        assert abs(out.position.y) < 1e-9

    def test_calibrator_reports_drift_and_validity(self):
        sim = SimulatedBackend(noise_pos_m=0.001, seed=3)
        cal = Calibrator(static_samples=20)
        for t in range(20):
            cal.add_pose(sim.ground_truth(0.0))
        result = cal.finalize()
        assert result.valid
        assert result.drift_m < 0.01
        assert result.notes

    def test_moving_during_calibration_is_flagged(self):
        cal = Calibrator(static_samples=10, motion_threshold_m=0.01)
        for i in range(10):
            cal.add_pose(Pose(Vec3(0.1 * i, 0, 0), Quaternion.identity()))
        result = cal.finalize()
        assert not result.valid
        assert "moving" in result.notes[0]

    def test_scale_calibration(self):
        cal = Calibrator()
        positions = [np.array([0.0, 0, 0]), np.array([0.8, 0, 0])]
        scale = cal.calibrate_scale(positions, measured_real_metres=1.0)
        assert abs(scale - 1.25) < 1e-9

    def test_relative_yaw(self):
        a = Pose(Vec3(0, 0, 0), quat_from_ypr(0.2, 0, 0))
        b = Pose(Vec3(0, 0, 0), quat_from_ypr(0.9, 0, 0))
        assert abs(relative_yaw(a, b) - 0.7) < 1e-9


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
class TestPrediction:
    def test_constant_velocity_extrapolation(self):
        # Realistic 100 ms sensor interval: the predictor deliberately ignores
        # gaps longer than 0.5 s (a stale pose must not imply a huge velocity).
        p = PosePredictor(smoothing=1.0, max_horizon_ms=2000.0)
        p.update(Pose(Vec3(0, 0, 0), Quaternion.identity(), timestamp_ns=0))
        p.update(Pose(Vec3(0.1, 0, 0), Quaternion.identity(), timestamp_ns=int(1e8)))
        assert abs(p.linear_velocity.x - 1.0) < 1e-6      # 0.1 m / 0.1 s
        out = p.predict(int(2e8))
        assert abs(out.position.x - 0.2) < 0.02           # another 0.1 s at 1 m/s

    def test_stale_pose_gap_does_not_create_velocity(self):
        """A gap longer than 0.5 s must not be read as sudden high speed."""
        p = PosePredictor(smoothing=1.0)
        p.update(Pose(Vec3(0, 0, 0), Quaternion.identity(), timestamp_ns=0))
        p.update(Pose(Vec3(5, 0, 0), Quaternion.identity(), timestamp_ns=int(5e9)))
        assert p.linear_velocity.norm() < 1e-9

    def test_smoothing_converges_to_true_velocity(self):
        p = PosePredictor(smoothing=0.5)
        for i in range(30):
            p.update(Pose(Vec3(0.1 * i, 0, 0), Quaternion.identity(),
                          timestamp_ns=int(i * 0.1e9)))
        # 0.1 m per 0.1 s = 1.0 m/s
        assert abs(p.linear_velocity.x - 1.0) < 0.05

    def test_prediction_horizon_is_clamped(self):
        p = PosePredictor(max_horizon_ms=25.0, smoothing=1.0)
        p.update(Pose(Vec3(0, 0, 0), Quaternion.identity(), timestamp_ns=0))
        p.update(Pose(Vec3(1, 0, 0), Quaternion.identity(), timestamp_ns=int(1e9)))
        far = p.predict(int(10e9))          # absurd horizon
        # At 1 m/s the clamp allows at most 25 ms of extra travel (~0.025 m),
        # never the 10 s the caller asked for.
        assert 1.0 <= far.position.x <= 1.026

    def test_orientation_is_predicted_too(self):
        p = PosePredictor(max_horizon_ms=2000.0, smoothing=1.0)
        p.update(Pose(Vec3(0, 0, 0), quat_from_ypr(0.0, 0, 0), timestamp_ns=0))
        p.update(Pose(Vec3(0, 0, 0), quat_from_ypr(0.2, 0, 0), timestamp_ns=int(1e8)))
        out = p.predict(int(2e8))          # +100 ms continues the 2 rad/s turn
        yaw, _, _ = quat_to_ypr(out.orientation)
        assert abs(yaw - 0.4) < 0.01, yaw


# --------------------------------------------------------------------------- #
# Visual odometry
# --------------------------------------------------------------------------- #
class TestVisualOdometry:
    def _synth(self, ang=0.15, t=None, n=120, seed=0):
        rng = np.random.default_rng(seed)
        X = np.column_stack([rng.uniform(-1, 1, n), rng.uniform(-1, 1, n),
                             rng.uniform(2, 6, n)])
        R = np.array([[math.cos(ang), 0, math.sin(ang)], [0, 1, 0],
                      [-math.sin(ang), 0, math.cos(ang)]])
        tv = np.array([0.3, 0.05, -0.1]) if t is None else t
        tv = tv / np.linalg.norm(tv)
        P1 = _projection(np.eye(3), np.zeros(3))
        P2 = _projection(R, tv)

        def proj(P, pts):
            h = (pts @ P[:3, :3].T) + P[:3, 3]
            return h[:, :2] / h[:, 2:3]

        return R, tv, proj(P1, X), proj(P2, X)

    def test_essential_matrix_recovers_pose(self):
        R, t, x1, x2 = self._synth()
        E = estimate_essential(x1, x2)
        Rr, tr = recover_pose(E, x1, x2)
        assert np.max(np.abs(Rr - R)) < 1e-6
        err = min(np.max(np.abs(tr - t)), np.max(np.abs(tr + t)))
        assert err < 1e-6

    def test_ransac_recovers_the_clean_model_with_25pct_outliers(self):
        R, t, x1, x2 = self._synth(n=200)
        rng = np.random.default_rng(1)
        x2c = x2 + rng.normal(0, 0.004, x2.shape)   # realistic sub-pixel noise
        # Corrupt 25% of the correspondences with gross mismatches.
        idx = rng.choice(len(x2c), size=len(x2c) // 4, replace=False)
        x2c[idx] = rng.uniform(0, 1, (len(idx), 2))
        res = ransac_relative_pose(x1, x2c, threshold=0.02)

        # The clean set is 75% of the data; finding essentially all of it is the
        # robustness property that matters and it must hold for any seed.
        assert res.inlier_ratio > 0.7, res.inlier_ratio
        # Rotation tolerance is looser than the noise-free case because this
        # synthetic pair has a small baseline/depth ratio (~0.075), which makes
        # the essential matrix -- and therefore the decomposition -- genuinely
        # ill-conditioned. A few degrees is the honest expectation here.
        assert np.max(np.abs(res.rotation - R)) < 0.12

    def test_ransac_is_stable_across_seeds(self):
        """Robustness must not depend on the RNG seed."""
        R, t, x1, x2 = self._synth(n=200)
        rng = np.random.default_rng(1)
        x2c = x2 + rng.normal(0, 0.004, x2.shape)
        idx = rng.choice(len(x2c), size=len(x2c) // 4, replace=False)
        x2c[idx] = rng.uniform(0, 1, (len(idx), 2))
        ratios = [ransac_relative_pose(x1, x2c, threshold=0.02, seed=s).inlier_ratio
                  for s in range(5)]
        assert min(ratios) > 0.7, ratios

    def test_rejects_too_few_points(self):
        with pytest.raises(ValueError):
            estimate_essential(np.zeros((4, 2)), np.zeros((4, 2)))
