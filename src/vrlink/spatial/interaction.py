"""Interaction: gestures -> manipulation of scene objects.

The pipeline here is the crux of the whole project's *feel*:

    hand (normalized image space)
        -> ray cast from the head pose through the eye frustum
        -> hit an object
        -> drag on a plane at the grab distance (stable, no depth ambiguity)
        -> rotate about the view axis when the wrist rolls
        -> release

Dragging on a fixed plane, rather than mapping raw depth, is what keeps grabs
from jittering in and out along the view direction -- the same trick desktop
3D tools use and the reason this feels precise instead of floaty.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..gestures.recognizer import GestureEvent, GestureType
from ..shared.logging_setup import get_logger
from ..shared.mathx import Quaternion, Vec3
from ..shared.pose import Pose
from .scene import Node, Scene, raycast

log = get_logger("spatial.interaction")


def _plane_intersect(origin: np.ndarray, direction: np.ndarray,
                     plane_point: np.ndarray, plane_normal: np.ndarray) -> Optional[np.ndarray]:
    denom = float(np.dot(direction, plane_normal))
    if abs(denom) < 1e-6:
        return None
    t = float(np.dot(plane_point - origin, plane_normal) / denom)
    if t < 0:
        return None
    return origin + direction * t


@dataclass
class HandRayMapper:
    """Maps a normalized hand point to a world ray for the current head pose."""

    fov_deg: float = 90.0
    aspect: float = 640 / 720
    depth_scale: float = 2.0

    def ray(self, position_norm: np.ndarray, head: Pose):
        """``position_norm`` is the pinch point in normalized camera space.

        It uses the same image convention as the landmarks: x right, y down,
        origin at the centre. Depth comes from the third component.
        """
        p = np.asarray(position_norm, dtype=float).reshape(3)
        cx = (p[0] - 0.5)
        cy = (p[1] - 0.5)
        t = math.tan(math.radians(self.fov_deg) * 0.5)
        cam_dir = np.array([cx * 2.0 * t * self.aspect, -cy * 2.0 * t, -1.0])
        n = np.linalg.norm(cam_dir)
        cam_dir = cam_dir / n
        world_dir = head.orientation.rotate(Vec3.from_array(cam_dir)).v
        origin = head.position.v
        return origin, world_dir


@dataclass
class GrabState:
    node: Node
    hand: str
    distance: float
    plane_point: np.ndarray
    plane_normal: np.ndarray
    last_world_point: np.ndarray
    node_start_position: np.ndarray
    node_start_rotation: Quaternion
    roll_origin: float = 0.0
    last_applied_roll: float = 0.0
    moves: int = 0
    rotations: int = 0


@dataclass
class InteractionStats:
    grabs: int = 0
    releases: int = 0
    moves: int = 0
    rotations: int = 0
    scales: int = 0
    misses: int = 0


class InteractionManager:
    """Consumes gesture events and manipulates scene nodes."""

    def __init__(self, scene: Scene, *, mapper: Optional[HandRayMapper] = None,
                 move_gain: float = 1.0, rotate_gain: float = 1.0,
                 min_scale: float = 0.15, max_scale: float = 6.0,
                 max_reach_m: float = 6.0):
        self.scene = scene
        self.mapper = mapper or HandRayMapper()
        self.move_gain = move_gain
        self.rotate_gain = rotate_gain
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.max_reach = max_reach_m
        self.grabs: Dict[str, GrabState] = {}
        self.stats = InteractionStats()
        self.hovered: Optional[Node] = None
        self.events_log: List[str] = []

    # -- main entry ----------------------------------------------------- #
    def update(self, events: List[GestureEvent], head: Pose) -> List[str]:
        """Apply gesture events for this frame; return human-readable actions."""
        actions: List[str] = []
        for ev in events:
            origin, direction = self.mapper.ray(ev.position_norm, head)
            if ev.type is GestureType.GRAB_BEGIN:
                a = self._begin(ev, origin, direction)
            elif ev.type is GestureType.GRAB_MOVE:
                a = self._move(ev, origin, direction, head)
            elif ev.type is GestureType.GRAB_ROTATE:
                a = self._rotate(ev, head)
            elif ev.type is GestureType.GRAB_END:
                a = self._end(ev)
            elif ev.type is GestureType.TWO_HAND_SCALE:
                a = self._scale(ev)
            elif ev.type in (GestureType.POINT, GestureType.OPEN_PALM):
                a = self._hover(origin, direction)
            else:
                a = None
            if a:
                actions.append(a)
                self.events_log.append(a)
        return actions

    # -- handlers ------------------------------------------------------- #
    def _begin(self, ev: GestureEvent, origin, direction) -> Optional[str]:
        hit = raycast(self.scene, origin, direction, self.max_reach)
        if hit is None:
            self.stats.misses += 1
            return None
        node, point, distance = hit
        if node.grabbed_by is not None:
            return None
        node.grabbed_by = ev.hand
        self.grabs[ev.hand] = GrabState(
            node=node, hand=ev.hand, distance=distance, plane_point=point.copy(),
            plane_normal=-direction / (np.linalg.norm(direction) + 1e-9),
            last_world_point=point.copy(),
            node_start_position=node.position.copy(),
            node_start_rotation=node.rotation,
            roll_origin=ev.roll, last_applied_roll=ev.roll,
        )
        self.stats.grabs += 1
        ev.world_point = point
        return f"grab {node.name} at {distance:.2f} m"

    def _move(self, ev: GestureEvent, origin, direction, head: Pose) -> Optional[str]:
        g = self.grabs.get(ev.hand)
        if g is None:
            return None
        hit = _plane_intersect(origin, direction, g.plane_point, g.plane_normal)
        if hit is None:
            return None
        delta = (hit - g.last_world_point) * self.move_gain
        g.node.translate(delta)
        g.last_world_point = hit
        g.moves += 1
        self.stats.moves += 1
        if g.moves % 10 == 1:
            return f"move {g.node.name} -> {np.round(g.node.position, 3)}"
        return None

    def _rotate(self, ev: GestureEvent, head: Pose) -> Optional[str]:
        g = self.grabs.get(ev.hand)
        if g is None:
            return None
        delta = (ev.roll - g.last_applied_roll) * self.rotate_gain
        g.last_applied_roll = ev.roll
        if abs(delta) < 1e-4:
            return None
        # Rotate about the view axis: turning the wrist turns the object the
        # way the user sees it, which is the intuitive mapping in VR.
        axis_world = head.forward().v
        q = Quaternion.from_axis_angle(Vec3.from_array(axis_world), -delta)
        g.node.rotation = (q * g.node.rotation).normalized()
        g.rotations += 1
        self.stats.rotations += 1
        return f"rotate {g.node.name} by {math.degrees(delta):.1f} deg"

    def _scale(self, ev: GestureEvent) -> Optional[str]:
        node = None
        for g in self.grabs.values():
            node = g.node
            break
        if node is None:
            return None
        before = node.world_scale.copy()
        node.scale_by(ev.scale_delta)
        self.stats.scales += 1
        return f"scale {node.name} x{ev.scale_delta:.2f}"

    def _end(self, ev: GestureEvent) -> Optional[str]:
        g = self.grabs.pop(ev.hand, None)
        if g is None:
            return None
        g.node.grabbed_by = None
        self.stats.releases += 1
        return f"release {g.node.name}"

    def _hover(self, origin, direction) -> Optional[str]:
        hit = raycast(self.scene, origin, direction, self.max_reach)
        self.hovered = hit[0] if hit else None
        return None

    def grabbed_nodes(self) -> List[Node]:
        return [g.node for g in self.grabs.values()]

    def release_all(self) -> None:
        for g in self.grabs.values():
            g.node.grabbed_by = None
        self.grabs.clear()
