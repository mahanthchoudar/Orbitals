"""Math correctness: the foundation everything else trusts."""
from __future__ import annotations

import math

import numpy as np
import pytest

from vrlink.shared.mathx import (
    Quaternion,
    Vec3,
    matrix_to_quat,
    quat_from_ypr,
    quat_to_matrix,
    quat_to_ypr,
)
from vrlink.shared.pose import Pose, android_arc_to_vr_world


class TestVec3:
    def test_arithmetic(self):
        a, b = Vec3(1, 2, 3), Vec3(4, 5, 6)
        assert (a + b) == Vec3(5, 7, 9)
        assert (b - a) == Vec3(3, 3, 3)
        assert (a * 2) == Vec3(2, 4, 6)
        assert a.dot(b) == 32

    def test_cross_is_right_handed(self):
        assert Vec3(1, 0, 0).cross(Vec3(0, 1, 0)) == Vec3(0, 0, 1)

    def test_normalize(self):
        assert abs(Vec3(3, 4, 0).normalized().norm() - 1.0) < 1e-12

    def test_zero_normalize_is_safe(self):
        assert Vec3.zero().normalized().norm() == 0.0


class TestQuaternion:
    def test_identity_rotation(self):
        q = Quaternion.identity()
        assert (q.rotate(Vec3(1, 2, 3)) - Vec3(1, 2, 3)).norm() < 1e-12

    def test_right_handed_yaw(self):
        """+90 deg about Y maps forward (-Z) to -X... check the sign convention."""
        q = Quaternion.from_axis_angle(Vec3(0, 1, 0), math.pi / 2)
        r = q.rotate(Vec3(1, 0, 0))
        assert abs(r.z + 1.0) < 1e-9, r

    def test_composition_order(self):
        qx = Quaternion.from_axis_angle(Vec3(1, 0, 0), math.pi / 2)
        qy = Quaternion.from_axis_angle(Vec3(0, 1, 0), math.pi / 2)
        combined = qy * qx          # apply qx first, then qy
        step = qy.rotate(qx.rotate(Vec3(0, 0, -1)))
        direct = combined.rotate(Vec3(0, 0, -1))
        assert (step - direct).norm() < 1e-9

    def test_inverse_and_normalization(self):
        q = Quaternion(0.3, 0.5, -0.2, 0.7).normalized()
        assert abs((q * q.inverse()).w - 1.0) < 1e-9

    def test_slerp_endpoints_and_midpoint(self):
        a = Quaternion.identity()
        b = Quaternion.from_axis_angle(Vec3(0, 1, 0), math.pi / 2)
        assert Quaternion.slerp(a, b, 0.0).dot(a) > 0.9999
        assert Quaternion.slerp(a, b, 1.0).dot(b) > 0.9999
        mid = Quaternion.slerp(a, b, 0.5)
        yaw, _, _ = quat_to_ypr(mid)
        assert abs(abs(yaw) - math.pi / 4) < 1e-6

    @pytest.mark.parametrize("euler", [(0.2, -0.3, 0.5), (-0.7, 0.1, 1.2), (0, 0, 0)])
    def test_zyx_roundtrip(self, euler):
        q = Quaternion.from_euler(*euler, order="ZYX")
        back = q.to_euler("ZYX")
        assert np.allclose(back, euler, atol=1e-9)

    @pytest.mark.parametrize("ypr", [(0.5, 0.2, -0.1), (-1.2, 0.3, 0.4), (0.0, 0.0, 0.0)])
    def test_ypr_roundtrip(self, ypr):
        q = quat_from_ypr(*ypr)
        assert np.allclose(quat_to_ypr(q), ypr, atol=1e-9)

    def test_matrix_roundtrip(self):
        q = quat_from_ypr(0.4, -0.2, 0.7)
        assert np.allclose(matrix_to_quat(quat_to_matrix(q)).to_array(), q.to_array(), atol=1e-12)

    def test_matrix_is_orthonormal(self):
        m = quat_to_matrix(quat_from_ypr(0.3, 0.6, -0.2))
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(m) - 1.0) < 1e-12


class TestPose:
    def test_coerces_raw_arrays(self):
        p = Pose(np.array([1.0, 2.0, 3.0]), np.array([1.0, 0, 0, 0]))
        assert isinstance(p.position, Vec3)
        assert p.position.y == 2.0

    def test_forward_is_minus_z(self):
        p = Pose()
        assert (p.forward() - Vec3(0, 0, -1)).norm() < 1e-12

    def test_compose_and_inverse(self):
        a = Pose(Vec3(1, 0, 0), Quaternion.from_axis_angle(Vec3(0, 1, 0), 0.5))
        b = Pose(Vec3(0, 2, 0), Quaternion.from_axis_angle(Vec3(1, 0, 0), 0.3))
        assert (a.inverse().compose(a).compose(b).position - b.position).norm() < 1e-9

    def test_view_matrix_places_camera_at_origin(self):
        p = Pose(Vec3(3, 1, -2), quat_from_ypr(0.4, 0.1, 0.0))
        view = p.view_matrix()
        # The camera's own position must map to the view-space origin.
        assert np.allclose(view[:3, :3] @ p.position.v + view[:3, 3], 0, atol=1e-9)

    def test_lerp_endpoints(self):
        a = Pose(Vec3(0, 0, 0), Quaternion.identity())
        b = Pose(Vec3(2, 0, 0), Quaternion.identity())
        assert np.allclose(a.lerp(b, 0.0).position.v, a.position.v)
        assert np.allclose(a.lerp(b, 1.0).position.v, b.position.v)
        assert abs(a.lerp(b, 0.5).position.x - 1.0) < 1e-12


class TestCoordinateConversion:
    def test_arc_pose_preserves_axes(self):
        """ARCore and the VR world share axes, so 6DoF must pass through intact."""
        pos = np.array([1.0, 2.0, 3.0])
        quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0])   # identity in xyzw order
        pose = android_arc_to_vr_world(pos, quat_xyzw)
        assert np.allclose(pose.position.v, pos)
        assert abs(pose.orientation.w - 1.0) < 1e-12

    def test_rebasing_to_origin(self):
        origin = android_arc_to_vr_world(np.array([10.0, 0.0, 0.0]),
                                         np.array([0, 0, 0, 1]))
        moved = android_arc_to_vr_world(np.array([11.0, 0.0, 0.0]),
                                        np.array([0, 0, 0, 1]), origin=origin)
        assert np.allclose(moved.position.v, [1.0, 0.0, 0.0], atol=1e-9)
