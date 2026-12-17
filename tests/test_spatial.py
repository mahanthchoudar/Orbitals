"""3D environment: scene graph, ray casting, physics and object manipulation."""
from __future__ import annotations

import math

import numpy as np
import pytest

from vrlink.gestures.recognizer import GestureEvent, GestureType
from vrlink.gestures.trackers import MockHandTracker
from vrlink.gestures.recognizer import GestureRecognizer
from vrlink.shared.mathx import Quaternion, Vec3, quat_from_ypr, quat_to_ypr
from vrlink.shared.pose import Pose
from vrlink.spatial.interaction import HandRayMapper, InteractionManager
from vrlink.spatial.physics import PhysicsWorld
from vrlink.spatial.scene import (
    BoxGeometry,
    Node,
    PlaneGeometry,
    Scene,
    SphereGeometry,
    raycast,
)


# --------------------------------------------------------------------------- #
# Scene graph
# --------------------------------------------------------------------------- #
class TestSceneGraph:
    def test_child_inherits_parent_transform(self):
        parent = Node("p", position=np.array([1.0, 0.0, 0.0]))
        child = Node("c", position=np.array([0.0, 1.0, 0.0]))
        parent.add(child)
        assert np.allclose(child.world_position, [1.0, 1.0, 0.0])

    def test_rotation_composes_down_the_tree(self):
        parent = Node("p", rotation=quat_from_ypr(math.pi / 2, 0, 0))
        child = Node("c", position=np.array([1.0, 0.0, 0.0]))
        parent.add(child)
        # +90 deg yaw maps +X to -Z
        assert np.allclose(child.world_position, [0.0, 0.0, -1.0], atol=1e-9)

    def test_world_scale_multiplies(self):
        parent = Node("p", scale=np.array([2.0, 2.0, 2.0]))
        child = Node("c", scale=np.array([3.0, 1.0, 1.0]))
        parent.add(child)
        assert np.allclose(child.world_scale, [6.0, 2.0, 2.0])

    def test_reparenting(self):
        a, b, c = Node("a"), Node("b"), Node("c")
        a.add(c)
        b.add(c)
        assert c.parent is b and c not in a.children

    def test_traverse_covers_all_nodes(self):
        root = Scene()
        root.add(Node("a"))
        nested = Node("b")
        nested.add(Node("c"))
        root.add(nested)
        names = {n.name for n in root.root.traverse()}
        assert {"root", "a", "b", "c"} <= names

    def test_find_by_name(self):
        scene = Scene()
        scene.add_box("target")
        assert scene.find("target") is not None
        assert scene.find("missing") is None


class TestGeometry:
    def test_box_has_12_triangles(self):
        assert len(BoxGeometry((1, 1, 1)).triangles) == 12

    def test_sphere_is_closed_enough(self):
        g = SphereGeometry(0.5, segments=16, rings=10)
        assert len(g.triangles) == 16 * 10 * 2
        assert np.all(np.linalg.norm(g.vertices, axis=1) - 0.5 < 1e-9)

    def test_normals_are_unit_length(self):
        g = SphereGeometry(0.5)
        assert np.allclose(np.linalg.norm(g.normals, axis=1), 1.0, atol=1e-9)

    def test_plane_has_two_triangles(self):
        assert len(PlaneGeometry((2, 2)).triangles) == 2


# --------------------------------------------------------------------------- #
# Ray casting
# --------------------------------------------------------------------------- #
class TestRaycast:
    def test_hits_a_cube_dead_ahead(self):
        scene = Scene()
        scene.add_box("cube", size=(0.4, 0.4, 0.4), position=(0, 0, -2))
        hit = raycast(scene, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]))
        assert hit is not None
        node, point, dist = hit
        assert node.name == "cube"
        assert abs(dist - 1.8) < 0.05

    def test_misses_when_aimed_away(self):
        scene = Scene()
        scene.add_box("cube", position=(0, 0, -2))
        assert raycast(scene, np.array([0.0, 0.0, 0.0]),
                       np.array([0.0, 1.0, 0.0])) is None

    def test_nearest_object_wins(self):
        scene = Scene()
        scene.add_box("far", size=(0.3, 0.3, 0.3), position=(0, 0, -3))
        scene.add_box("near", size=(0.3, 0.3, 0.3), position=(0, 0, -1))
        node, _, dist = raycast(scene, np.zeros(3), np.array([0.0, 0.0, -1.0]))
        assert node.name == "near"

    def test_non_interactive_objects_are_ignored(self):
        scene = Scene()
        scene.add(Node("floor", geometry=PlaneGeometry((5, 5)),
                       position=np.array([0.0, 0.0, -2.0]), interactive=False))
        assert raycast(scene, np.zeros(3), np.array([0.0, 0.0, -1.0])) is None

    def test_invisible_objects_are_ignored(self):
        scene = Scene()
        scene.add_box("ghost", position=(0, 0, -1), visible=False)
        assert raycast(scene, np.zeros(3), np.array([0.0, 0.0, -1.0])) is None

    def test_respects_max_distance(self):
        scene = Scene()
        scene.add_box("cube", size=(0.3, 0.3, 0.3), position=(0, 0, -10))
        assert raycast(scene, np.zeros(3), np.array([0.0, 0.0, -1.0]),
                       max_distance=1.0) is None


# --------------------------------------------------------------------------- #
# Object manipulation
# --------------------------------------------------------------------------- #
class TestObjectTransforms:
    def test_translate(self):
        n = Node("n")
        n.translate((1, 2, 3))
        assert np.allclose(n.position, [1, 2, 3])

    def test_rotate_by(self):
        n = Node("n")
        n.rotate_by(quat_from_ypr(0.5, 0, 0))
        assert abs(quat_to_ypr(n.rotation)[0] - 0.5) < 1e-9

    def test_scale_is_clamped(self):
        n = Node("n")
        for _ in range(50):
            n.scale_by(0.1)
        assert np.all(n.scale >= 0.02)

    def test_animation_runs_each_update(self):
        scene = Scene()
        node = scene.add(Node("a", geometry=BoxGeometry()))
        node.animation = lambda nd, t: setattr(nd, "position", np.array([t, 0.0, 0.0]))
        scene.update(0.5)
        scene.update(0.5)
        assert abs(node.position[0] - 1.0) < 1e-9

    def test_render_items_are_world_space(self):
        scene = Scene()
        scene.add_box("cube", position=(1, 2, 3))
        items = scene.render_items()
        node, V, tris, N = items[0]
        assert np.allclose(V.mean(axis=0), [1, 2, 3], atol=1e-9)


# --------------------------------------------------------------------------- #
# Physics
# --------------------------------------------------------------------------- #
class TestPhysics:
    def test_gravity_pulls_a_body_down(self):
        scene = Scene()
        node = scene.add(Node("ball", position=np.array([0.0, 5.0, 0.0]),
                              geometry=SphereGeometry(0.1)))
        world = PhysicsWorld(scene, ground_y=0.0)
        world.add(node, mass=1.0)
        for _ in range(60):
            world.step(1 / 60)
        assert node.position[1] < 5.0

    def test_body_rests_on_the_ground(self):
        scene = Scene()
        node = scene.add(Node("ball", position=np.array([0.0, 3.0, 0.0]),
                              geometry=SphereGeometry(0.1)))
        world = PhysicsWorld(scene, ground_y=0.0)
        world.add(node, mass=1.0)
        for _ in range(400):
            world.step(1 / 60)
        assert node.position[1] >= 0.1 - 1e-6
        assert node.position[1] < 0.15

    def test_bounce_loses_energy(self):
        scene = Scene()
        node = scene.add(Node("ball", position=np.array([0.0, 2.0, 0.0]),
                              geometry=SphereGeometry(0.1)))
        world = PhysicsWorld(scene, ground_y=0.0)
        body = world.add(node, mass=1.0, restitution=0.5)
        for _ in range(240):
            world.step(1 / 60)
        assert world.energy() < 1.0

    def test_sphere_sphere_collision_separates_bodies(self):
        scene = Scene()
        a = scene.add(Node("a", position=np.array([0.0, 1.0, 0.0]),
                           geometry=SphereGeometry(0.2)))
        b = scene.add(Node("b", position=np.array([0.05, 1.0, 0.0]),
                           geometry=SphereGeometry(0.2)))
        world = PhysicsWorld(scene, ground_y=-10.0)
        world.add(a, radius=0.2)
        world.add(b, radius=0.2)
        for _ in range(60):
            world.step(1 / 60)
        assert np.linalg.norm(a.position - b.position) > 0.39

    def test_kinematic_bodies_are_immovable(self):
        scene = Scene()
        node = scene.add(Node("held", position=np.array([0.0, 1.0, 0.0]),
                              geometry=SphereGeometry(0.1)))
        world = PhysicsWorld(scene, ground_y=0.0)
        world.add(node, mass=1.0)
        world.sync_kinematic(node, True)
        for _ in range(60):
            world.step(1 / 60)
        assert abs(node.position[1] - 1.0) < 1e-9

    def test_energy_is_reported(self):
        scene = Scene()
        node = scene.add(Node("ball", position=np.array([0.0, 5.0, 0.0]),
                              geometry=SphereGeometry(0.1)))
        world = PhysicsWorld(scene, ground_y=0.0)
        body = world.add(node, mass=2.0)
        body.linear_velocity = np.array([0.0, 0.0, 3.0])
        assert abs(world.energy() - 9.0) < 1e-6


# --------------------------------------------------------------------------- #
# Interaction
# --------------------------------------------------------------------------- #
class TestInteraction:
    def _scene_with_cube(self):
        scene = Scene()
        scene.add_box("cube", size=(0.25, 0.25, 0.25), position=(0, 0, -1))
        return scene

    def test_grab_begin_attaches_to_the_hit_object(self):
        scene = self._scene_with_cube()
        im = InteractionManager(scene)
        head = Pose(np.zeros(3), Quaternion.identity())
        ev = GestureEvent(GestureType.GRAB_BEGIN, position_norm=np.array([0.5, 0.5, 0.0]))
        actions = im.update([ev], head)
        assert actions and "grab cube" in actions[0]
        assert scene.find("cube").grabbed_by == "right"
        assert im.stats.grabs == 1

    def test_move_translates_the_grabbed_object(self):
        scene = self._scene_with_cube()
        im = InteractionManager(scene)
        head = Pose(np.zeros(3), Quaternion.identity())
        im.update([GestureEvent(GestureType.GRAB_BEGIN,
                                position_norm=np.array([0.5, 0.5, 0.0]))], head)
        start = scene.find("cube").position.copy()
        for i in range(5):
            im.update([GestureEvent(GestureType.GRAB_MOVE,
                                    position_norm=np.array([0.5 + 0.02 * (i + 1), 0.5, 0.0]))],
                      head)
        assert np.linalg.norm(scene.find("cube").position - start) > 0.01

    def test_rotate_changes_orientation(self):
        scene = self._scene_with_cube()
        im = InteractionManager(scene)
        head = Pose(np.zeros(3), Quaternion.identity())
        im.update([GestureEvent(GestureType.GRAB_BEGIN, roll=0.0,
                                position_norm=np.array([0.5, 0.5, 0.0]))], head)
        before = scene.find("cube").rotation.to_array().copy()
        for r in np.linspace(0.1, 0.6, 6):
            im.update([GestureEvent(GestureType.GRAB_ROTATE, roll=float(r),
                                    position_norm=np.array([0.5, 0.5, 0.0]))], head)
        assert not np.allclose(before, scene.find("cube").rotation.to_array())
        assert im.stats.rotations > 0

    def test_release_clears_the_grab(self):
        scene = self._scene_with_cube()
        im = InteractionManager(scene)
        head = Pose(np.zeros(3), Quaternion.identity())
        im.update([GestureEvent(GestureType.GRAB_BEGIN,
                                position_norm=np.array([0.5, 0.5, 0.0]))], head)
        im.update([GestureEvent(GestureType.GRAB_END,
                                position_norm=np.array([0.5, 0.5, 0.0]))], head)
        assert scene.find("cube").grabbed_by is None
        assert im.stats.releases == 1
        assert im.grabbed_nodes() == []

    def test_two_hand_scale_resizes(self):
        scene = self._scene_with_cube()
        im = InteractionManager(scene)
        head = Pose(np.zeros(3), Quaternion.identity())
        im.update([GestureEvent(GestureType.GRAB_BEGIN,
                                position_norm=np.array([0.5, 0.5, 0.0]))], head)
        before = scene.find("cube").scale.copy()
        im.update([GestureEvent(GestureType.TWO_HAND_SCALE, scale_delta=1.5)], head)
        assert np.all(scene.find("cube").scale > before)

    def test_miss_is_counted(self):
        scene = self._scene_with_cube()
        im = InteractionManager(scene)
        head = Pose(np.zeros(3), Quaternion.identity())
        # Aim far off to the side, where nothing exists.
        im.update([GestureEvent(GestureType.GRAB_BEGIN,
                                position_norm=np.array([0.5, 0.05, 0.0]))], head)
        assert im.stats.misses == 1
        assert im.stats.grabs == 0

    def test_release_all_on_disconnect(self):
        scene = self._scene_with_cube()
        im = InteractionManager(scene)
        head = Pose(np.zeros(3), Quaternion.identity())
        im.update([GestureEvent(GestureType.GRAB_BEGIN,
                                position_norm=np.array([0.5, 0.5, 0.0]))], head)
        im.release_all()
        assert scene.find("cube").grabbed_by is None
        assert im.grabbed_nodes() == []

    def test_full_mock_cycle_manipulates_the_cube(self):
        """The whole chain: mock hand -> recognizer -> interaction -> scene."""
        scene = self._scene_with_cube()
        cube = scene.find("cube")
        head = Pose(np.zeros(3), Quaternion.identity())
        im = InteractionManager(scene)
        rec = GestureRecognizer()
        tracker = MockHandTracker(loop_s=8.0)
        t = 0.0
        for _ in range(int(8.0 * 60)):
            t += 1 / 60
            events = rec.update(tracker.detect(timestamp_ns=int(t * 1e9)), now_s=t)
            im.update(events, head)
        assert im.stats.grabs >= 1
        assert im.stats.releases >= 1
        assert im.stats.moves > 0
        assert im.stats.rotations > 0
        assert cube.grabbed_by is None       # released by the end of the cycle


class TestHandRayMapper:
    def test_centre_of_view_points_forward(self):
        mapper = HandRayMapper(fov_deg=90.0, aspect=1.0)
        head = Pose(np.zeros(3), Quaternion.identity())
        origin, direction = mapper.ray(np.array([0.5, 0.5, 0.0]), head)
        assert np.allclose(origin, [0, 0, 0])
        assert np.allclose(direction, [0, 0, -1], atol=1e-9)

    def test_ray_rotates_with_the_head(self):
        mapper = HandRayMapper()
        head = Pose(np.zeros(3), quat_from_ypr(math.pi / 2, 0, 0))
        _, direction = mapper.ray(np.array([0.5, 0.5, 0.0]), head)
        # Yawing 90 deg left must rotate the gaze from -Z to -X.
        assert np.allclose(direction, [-1, 0, 0], atol=1e-9)
