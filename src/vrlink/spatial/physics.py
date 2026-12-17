"""Lightweight rigid-body physics.

Deliberately small: spheres with gravity, restitution, damping, a ground plane
and sphere-sphere collisions. That is enough to make grabbing and dropping
objects feel physical without dragging a full physics engine (and its build
dependencies) into a latency-sensitive loop. Grabbed bodies are marked
kinematic, so the hand always wins and objects cannot fight the user.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..shared.mathx import Quaternion, Vec3
from .scene import Node, Scene

GRAVITY = np.array([0.0, -9.80665, 0.0])


@dataclass
class RigidBody:
    node: Node
    radius: float = 0.12
    mass: float = 1.0
    restitution: float = 0.35
    friction: float = 0.85
    linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    kinematic: bool = False
    sleeping: bool = False
    gravity_scale: float = 1.0

    @property
    def position(self) -> np.ndarray:
        return self.node.position

    def apply_impulse(self, impulse: np.ndarray) -> None:
        if self.kinematic or self.mass <= 0:
            return
        self.linear_velocity = self.linear_velocity + np.asarray(impulse, float) / self.mass
        self.sleeping = False


class PhysicsWorld:
    """Integrates bodies and resolves ground + sphere collisions."""

    def __init__(self, scene: Scene, ground_y: float = 0.0, substeps: int = 2,
                 sleep_threshold: float = 0.02):
        self.scene = scene
        self.ground_y = ground_y
        self.substeps = max(1, substeps)
        self.sleep_threshold = sleep_threshold
        self.bodies: List[RigidBody] = []

    def add(self, node: Node, **kw) -> RigidBody:
        body = RigidBody(node, **kw)
        if "radius" not in kw and node.geometry is not None:
            body.radius = float(np.max(np.linalg.norm(node.geometry.vertices, axis=1)))
        self.bodies.append(body)
        return body

    def remove(self, node: Node) -> None:
        self.bodies = [b for b in self.bodies if b.node is not node]

    def step(self, dt: float) -> None:
        dt = max(0.0, min(dt, 0.05))
        if dt <= 0.0:
            return
        step = dt / self.substeps
        for _ in range(self.substeps):
            self._integrate(step)
            self._resolve_ground()
            self._resolve_pairs()

    # -- integration ---------------------------------------------------- #
    def _integrate(self, dt: float) -> None:
        for b in self.bodies:
            if b.kinematic:
                b.linear_velocity[:] = 0.0
                b.angular_velocity[:] = 0.0
                continue
            if b.sleeping:
                continue
            b.linear_velocity = b.linear_velocity + GRAVITY * b.gravity_scale * dt
            # air drag, frame-rate independent
            b.linear_velocity *= max(0.0, 1.0 - 0.15 * dt)
            b.node.translate(b.linear_velocity * dt)

            w = b.angular_velocity
            speed = float(np.linalg.norm(w))
            if speed > 1e-6:
                axis = w / speed
                q = Quaternion.from_axis_angle(Vec3.from_array(axis), speed * dt)
                b.node.rotation = (q * b.node.rotation).normalized()
                b.angular_velocity *= max(0.0, 1.0 - 0.6 * dt)

    # -- collisions ----------------------------------------------------- #
    def _resolve_ground(self) -> None:
        for b in self.bodies:
            if b.kinematic:
                continue
            floor = self.ground_y + b.radius
            y = float(b.node.position[1])
            if y < floor:
                b.node.position[1] = floor
                if b.linear_velocity[1] < 0:
                    b.linear_velocity[1] = -b.linear_velocity[1] * b.restitution
                # tangential friction
                b.linear_velocity[0] *= b.friction
                b.linear_velocity[2] *= b.friction
                if abs(b.linear_velocity[1]) < self.sleep_threshold:
                    b.linear_velocity[1] = 0.0
                    b.sleeping = True

    def _resolve_pairs(self) -> None:
        n = len(self.bodies)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = self.bodies[i], self.bodies[j]
                if a.kinematic and b.kinematic:
                    continue
                delta = b.node.position - a.node.position
                dist = float(np.linalg.norm(delta))
                min_dist = a.radius + b.radius
                if dist >= min_dist or dist < 1e-9:
                    continue
                normal = delta / dist
                overlap = min_dist - dist

                # positional correction weighted by inverse mass
                ma = 0.0 if a.kinematic else 1.0 / max(a.mass, 1e-6)
                mb = 0.0 if b.kinematic else 1.0 / max(b.mass, 1e-6)
                total = ma + mb
                if total <= 0.0:
                    continue
                if ma > 0:
                    a.node.translate(-normal * overlap * (ma / total))
                if mb > 0:
                    b.node.translate(normal * overlap * (mb / total))

                rel = b.linear_velocity - a.linear_velocity
                vn = float(np.dot(rel, normal))
                if vn > 0:
                    continue
                e = min(a.restitution, b.restitution)
                impulse = -(1.0 + e) * vn / total
                if ma > 0:
                    a.linear_velocity = a.linear_velocity - normal * impulse * ma
                    a.sleeping = False
                if mb > 0:
                    b.linear_velocity = b.linear_velocity + normal * impulse * mb
                    b.sleeping = False

    def sync_kinematic(self, node: Node, kinematic: bool) -> None:
        for b in self.bodies:
            if b.node is node:
                b.kinematic = kinematic
                if kinematic:
                    b.linear_velocity[:] = 0.0

    def energy(self) -> float:
        return float(sum(
            0.5 * b.mass * float(np.dot(b.linear_velocity, b.linear_velocity))
            for b in self.bodies
        ))
