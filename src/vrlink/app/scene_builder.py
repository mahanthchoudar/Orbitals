"""The default VR environment.

This is a *VR scene*, not a virtual desktop: a floor, scattered manipulable
objects, a couple of animated pieces, and physics. Every object is
``interactive`` so the gesture system can grab it, and each is a real node in
the scene graph, so Blender/Eevee receives the same description.
"""
from __future__ import annotations

import math

import numpy as np

from ..shared.mathx import Quaternion, Vec3, quat_from_ypr
from ..spatial.physics import PhysicsWorld
from ..spatial.scene import Light, Material, Node, PlaneGeometry, Scene, SphereGeometry, BoxGeometry


def build_demo_scene(name: str = "vrlink-demo", with_physics: bool = True):
    """Return ``(scene, physics, interaction_targets)``."""
    scene = Scene(name)
    scene.sky_color = np.array([0.05, 0.07, 0.11])

    # -- lighting ------------------------------------------------------- #
    scene.lights = [
        Light("directional", color=(1.0, 0.98, 0.92), intensity=1.0,
              direction=(-0.45, -1.0, -0.35)),
        Light("point", color=(0.4, 0.6, 1.0), intensity=0.5, position=(-2.0, 2.5, 1.0)),
    ]

    # -- floor ---------------------------------------------------------- #
    # "environment" marks scenery that exists for VR depth cues. Camera
    # passthrough hides it so the real room stays visible; the virtual objects
    # above remain, composited over the camera feed.
    floor = Node("floor", position=np.array([0.0, -0.02, -2.0]),
                 geometry=PlaneGeometry((8.0, 8.0)),
                 material=Material(base_color=(0.22, 0.25, 0.30), roughness=0.9),
                 interactive=False, tags=["environment"])
    scene.add(floor)

    # A subtle back wall gives the scene depth cues for head movement.
    wall = Node("wall", position=np.array([0.0, 1.5, -4.0]),
                geometry=PlaneGeometry((8.0, 3.0)),
                material=Material(base_color=(0.14, 0.16, 0.22), roughness=1.0),
                interactive=False, tags=["environment"])
    wall.rotation = quat_from_ypr(0.0, math.pi / 2, 0.0)
    scene.add(wall)

    # -- interactive objects -------------------------------------------- #
    targets = []

    cube = Node("cube", position=np.array([0.0, 1.0, -1.2]),
                geometry=BoxGeometry((0.28, 0.28, 0.28)),
                material=Material(base_color=(0.92, 0.36, 0.18), roughness=0.4))
    scene.add(cube)
    targets.append(cube)

    cube2 = Node("cube_blue", position=np.array([-0.7, 1.1, -1.6]),
                 geometry=BoxGeometry((0.24, 0.24, 0.24)),
                 material=Material(base_color=(0.20, 0.55, 0.95), roughness=0.3))
    scene.add(cube2)
    targets.append(cube2)

    ball = Node("ball", position=np.array([0.65, 1.0, -1.7]),
                geometry=SphereGeometry(0.16),
                material=Material(base_color=(0.30, 0.85, 0.55), roughness=0.25))
    scene.add(ball)
    targets.append(ball)

    pillar = Node("pillar", position=np.array([1.2, 1.35, -2.6]),
                  geometry=BoxGeometry((0.22, 0.9, 0.22)),
                  material=Material(base_color=(0.75, 0.75, 0.8), roughness=0.6))
    scene.add(pillar)
    targets.append(pillar)

    # A larger statue piece: easier to grab from across the room.
    ped = Node("pedestal", position=np.array([-1.5, 0.4, -2.4]),
               geometry=BoxGeometry((0.6, 0.8, 0.6)),
               material=Material(base_color=(0.35, 0.33, 0.4), roughness=0.8))
    scene.add(ped)
    targets.append(ped)

    # -- animated objects ----------------------------------------------- #
    spinner = Node("spinner", position=np.array([0.0, 1.9, -2.6]),
                   geometry=BoxGeometry((0.5, 0.06, 0.06)),
                   material=Material(base_color=(0.95, 0.85, 0.25), emissive=0.05),
                   tags=["animated"])
    scene.add(spinner)

    def spin(node: Node, t: float) -> None:
        node.rotation = Quaternion.from_axis_angle(Vec3(0, 1, 0), t * 1.1)

    spinner.animation = spin

    bob = Node("bob", position=np.array([0.0, 1.2, -3.4]),
               geometry=SphereGeometry(0.12),
               material=Material(base_color=(0.85, 0.35, 0.85), emissive=0.08),
               tags=["animated"])
    scene.add(bob)

    def hover(node: Node, t: float) -> None:
        node.position = np.array([0.45 * math.sin(t * 0.8), 1.2 + 0.25 * math.sin(t * 1.6), -3.4])

    bob.animation = hover

    # -- physics -------------------------------------------------------- #
    physics = None
    if with_physics:
        physics = PhysicsWorld(scene, ground_y=0.0)
        for node in targets:
            physics.add(node, mass=1.0, restitution=0.3)
        physics.add(ball, mass=0.6, restitution=0.6, radius=0.16)

    return scene, physics, targets


def build_minimal_scene() -> Scene:
    """Tiny scene used by performance and correctness tests."""
    scene = Scene("minimal")
    scene.lights = [Light("directional", intensity=1.0)]
    scene.add(Node("floor", position=np.array([0.0, -0.02, -1.0]),
                   geometry=PlaneGeometry((4.0, 4.0)),
                   material=Material(base_color=(0.25, 0.28, 0.32)),
                   interactive=False))
    scene.add(Node("cube", position=np.array([0.0, 0.9, -1.0]),
                   geometry=BoxGeometry((0.25, 0.25, 0.25)),
                   material=Material(base_color=(0.9, 0.4, 0.2))))
    return scene
