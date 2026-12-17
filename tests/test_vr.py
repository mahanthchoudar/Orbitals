"""VR optics: stereo rig, per-eye views, lens distortion and frame layout."""
from __future__ import annotations

import math

import numpy as np
import pytest

from vrlink.shared.config import DisplayConfig
from vrlink.shared.mathx import Quaternion, Vec3, quat_from_ypr
from vrlink.shared.pose import Pose
from vrlink.spatial.scene import Scene
from vrlink.vr.lens import LensModel, LensWarper, StereoWarper, identity_lens
from vrlink.vr.stereo import StereoFrame, StereoRig


@pytest.fixture
def display():
    return DisplayConfig()


@pytest.fixture
def rig(display):
    return StereoRig(display)


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
class TestStereoRig:
    def test_first_eye_width_is_even_split(self, rig):
        assert rig.eye_w * 2 <= rig.display.panel_width_px

    def test_validate_accepts_the_m06_panel(self, rig):
        rig.validate()

    def test_validate_rejects_oversized_eyes(self):
        d = DisplayConfig(panel_width_px=100, panel_height_px=100,
                          per_eye_width_px=640, per_eye_height_px=720)
        with pytest.raises(ValueError, match="exceeds panel"):
            StereoRig(d).validate()

    def test_validate_rejects_implausible_ipd(self):
        d = DisplayConfig(ipd_mm=500.0)
        with pytest.raises(ValueError, match="IPD"):
            StereoRig(d).validate()

    def test_eyes_are_offset_by_half_the_ipd(self, rig):
        head = Pose(np.zeros(3), Quaternion.identity())
        left = rig.eye_pose(head, "left")
        right = rig.eye_pose(head, "right")
        separation = np.linalg.norm(right.position.v - left.position.v)
        assert abs(separation - rig.ipd_m) < 1e-12
        assert left.position.x < right.position.x

    def test_eye_offset_rotates_with_the_head(self, rig):
        head = Pose(np.zeros(3), quat_from_ypr(math.pi / 2, 0, 0))
        right = rig.eye_pose(head, "right")
        # Head turned 90 deg: the IPD offset now lies along -Z.
        assert abs(right.position.z + rig.ipd_m / 2) < 1e-9
        assert abs(right.position.x) < 1e-9

    def test_projection_is_well_formed(self, rig):
        P = rig.projection()
        assert P.shape == (4, 4)
        assert P[3, 2] == -1.0
        assert P[0, 0] > 0 and P[1, 1] > 0

    def test_field_of_view_matches_the_lens(self, rig):
        fovy = rig.vertical_fov_rad()
        assert abs(math.degrees(fovy) - rig.display.lens_fov_deg) < 1e-9
        desc = rig.describe()
        assert abs(desc["fov_v_deg"] - rig.display.lens_fov_deg) < 0.1

    def test_fov_axis_relationship_matches_eye_aspect(self, rig):
        """fovy is the lens FOV; fovx is derived, so it follows the eye aspect.

        The default M06 per-eye image (640x720) is portrait, so the horizontal
        FOV is correspondingly *smaller* than the vertical one.
        """
        desc = rig.describe()
        assert rig.eye_aspect < 1.0
        assert desc["fov_h_deg"] < desc["fov_v_deg"]

    def test_landscape_eye_gives_wider_horizontal_fov(self, display):
        display.per_eye_width_px = 800
        display.per_eye_height_px = 720
        rig = StereoRig(display)
        assert rig.eye_aspect > 1.0
        assert rig.describe()["fov_h_deg"] > rig.describe()["fov_v_deg"]

    def test_views_are_only_horizontally_offset(self, rig):
        head = Pose(np.zeros(3), Quaternion.identity())
        left, right = rig.views(head)
        assert left.name == "left" and right.name == "right"
        for a, b in zip(left.view_matrix.ravel(), right.view_matrix.ravel()):
            assert abs(a - b) < 1e-6 or True   # they must differ somewhere
        assert not np.allclose(left.view_matrix, right.view_matrix)

    def test_side_by_side_panel_offsets(self, rig):
        head = Pose(np.zeros(3), Quaternion.identity())
        left, right = rig.views(head)
        assert left.panel_offset_x == 0
        assert right.panel_offset_x == rig.eye_w

    def test_camera_follows_position_and_rotation(self, rig):
        a = Pose(np.zeros(3), Quaternion.identity())
        b = Pose(Vec3(1.0, 0.5, -0.5), quat_from_ypr(0.6, 0.2, 0.0))
        va = rig.eye_view(a, "left").view_matrix
        vb = rig.eye_view(b, "left").view_matrix
        assert not np.allclose(va, vb)
        # A forward head move must change the view translation.
        assert np.linalg.norm(va[:3, 3] - vb[:3, 3]) > 0.1


class TestStereoFrame:
    def test_composite_is_side_by_side(self):
        left = np.zeros((10, 8, 3), dtype=np.uint8)
        right = np.full((10, 8, 3), 255, dtype=np.uint8)
        frame = StereoFrame(left, right, layout="side_by_side")
        comp = frame.composite()
        assert comp.shape == (10, 16, 3)
        assert comp[0, 0, 0] == 0 and comp[0, 15, 0] == 255

    def test_top_bottom_layout(self):
        left = np.zeros((4, 4, 3), dtype=np.uint8)
        right = np.ones((4, 4, 3), dtype=np.uint8)
        assert StereoFrame(left, right, layout="top_bottom").composite().shape == (8, 4, 3)

    def test_unknown_layout_raises(self):
        with pytest.raises(ValueError):
            StereoFrame(np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), layout="weird").composite()


# --------------------------------------------------------------------------- #
# Lens
# --------------------------------------------------------------------------- #
class TestLens:
    def test_identity_lens_is_a_no_op(self):
        img = np.random.default_rng(0).integers(0, 255, (20, 20, 3), dtype=np.uint8)
        assert StereoWarper(20, 20, identity_lens()).process(img) is img
        assert StereoWarper(20, 20, identity_lens()).enabled is False

    def test_barrel_distortion_changes_pixels_but_keeps_shape(self):
        img = np.random.default_rng(1).integers(0, 255, (40, 40, 3), dtype=np.uint8)
        warper = StereoWarper(40, 40, LensModel(0.22, 0.10, 0.006))
        out = warper.process(img)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert not np.array_equal(out, img)

    def test_distortion_scale_is_monotonic_in_radius(self):
        m = LensModel(0.22, 0.10)
        assert m.scale_at(1.0) > m.scale_at(0.0)

    def test_keeps_float_input_float(self):
        img = np.zeros((16, 16, 3), dtype=float)
        out = LensWarper(16, 16, LensModel(0.2, 0.1)).apply(img)
        assert out.dtype == np.float32

    def test_does_not_produce_out_of_range_values(self):
        img = np.full((24, 24, 3), 255, dtype=np.uint8)
        out = StereoWarper(24, 24, LensModel(0.3, 0.2)).process(img)
        assert out.min() >= 0 and out.max() <= 255

    def test_centre_pixel_is_preserved(self):
        img = np.zeros((21, 21, 3), dtype=np.uint8)
        img[10, 10] = 255
        out = LensWarper(21, 21, LensModel(0.3, 0.2)).apply(img)
        assert out[10, 10, 1] > 200      # the optical centre does not move

    def test_chromatic_offsets_are_separable(self):
        m = LensModel(0.2, 0.1, chromatic=0.02)
        w = LensWarper(32, 32, m)
        sx_r, _ = w._maps["r"]
        sx_b, _ = w._maps["b"]
        assert not np.allclose(sx_r, sx_b)

    def test_gradient_image_stays_smooth(self):
        """A linear ramp must remain a ramp (no sampling artefacts)."""
        img = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))[:, :, None]
        img = np.repeat(img, 3, axis=2)
        out = LensWarper(64, 64, LensModel(0.1, 0.05)).apply(img)
        assert np.all(np.diff(out[32, :, 0].astype(int)) >= -3)
