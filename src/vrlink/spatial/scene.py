"""Scene graph: the 3D environment the Mac renders and the hands manipulate.

Deliberately renderer-agnostic. The software renderer and the Blender/Eevee
backend both consume :meth:`Scene.render_items`, so a scene is described once
and drawn by whichever backend is configured -- that is what makes the renderer
replaceable rather than tightly coupled to Blender.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..shared.mathx import Quaternion, Vec3, quat_from_ypr


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
class Geometry:
    """Triangle soup in local space: ``vertices`` (N,3) and ``triangles`` (M,3)."""

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray,
                 normals: Optional[np.ndarray] = None):
        self.vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
        self.triangles = np.asarray(triangles, dtype=int).reshape(-1, 3)
        if normals is None:
            self.normals = self._face_normals()
        else:
            self.normals = np.asarray(normals, dtype=float).reshape(-1, 3)

    def _face_normals(self) -> np.ndarray:
        n = np.zeros(len(self.triangles))
        normals = np.zeros((len(self.triangles), 3))
        for i, (a, b, c) in enumerate(self.triangles):
            v = np.cross(self.vertices[b] - self.vertices[a],
                         self.vertices[c] - self.vertices[a])
            ln = np.linalg.norm(v)
            normals[i] = v / ln if ln > 1e-12 else np.array([0.0, 1.0, 0.0])
        return normals

    @property
    def centroid(self) -> np.ndarray:
        return self.vertices.mean(axis=0)


class BoxGeometry(Geometry):
    def __init__(self, size=(1.0, 1.0, 1.0)):
        sx, sy, sz = (0.5 * s for s in size)
        v = np.array([
            [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
            [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz],
        ])
        t = np.array([
            [0, 1, 2], [0, 2, 3], [5, 4, 7], [5, 7, 6],
            [4, 0, 3], [4, 3, 7], [1, 5, 6], [1, 6, 2],
            [3, 2, 6], [3, 6, 7], [4, 5, 1], [4, 1, 0],
        ])
        super().__init__(v, t)


class SphereGeometry(Geometry):
    def __init__(self, radius: float = 0.5, segments: int = 16, rings: int = 10):
        verts: List[List[float]] = []
        for i in range(rings + 1):
            theta = math.pi * i / rings
            for j in range(segments):
                phi = 2 * math.pi * j / segments
                verts.append([
                    radius * math.sin(theta) * math.cos(phi),
                    radius * math.cos(theta),
                    radius * math.sin(theta) * math.sin(phi),
                ])
        tris: List[List[int]] = []
        for i in range(rings):
            for j in range(segments):
                a = i * segments + j
                b = i * segments + (j + 1) % segments
                c = (i + 1) * segments + (j + 1) % segments
                d = (i + 1) * segments + j
                tris.append([a, b, c])
                tris.append([a, c, d])
        super().__init__(np.array(verts), np.array(tris))


class PlaneGeometry(Geometry):
    def __init__(self, size=(4.0, 4.0)):
        sx, sy = 0.5 * size[0], 0.5 * size[1]
        v = np.array([[-sx, 0, -sy], [sx, 0, -sy], [sx, 0, sy], [-sx, 0, sy]])
        t = np.array([[0, 1, 2], [0, 2, 3]])
        super().__init__(v, t)


# --------------------------------------------------------------------------- #
# Material / light
# --------------------------------------------------------------------------- #
@dataclass
class Material:
    base_color: Tuple[float, float, float] = (0.8, 0.8, 0.85)
    metallic: float = 0.0
    roughness: float = 0.5
    emissive: float = 0.0
    opacity: float = 1.0
    wireframe: bool = False


@dataclass
class Light:
    kind: str = "directional"           # directional | point | ambient
    color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = 1.0
    direction: Tuple[float, float, float] = (-0.4, -1.0, -0.3)
    position: Tuple[float, float, float] = (0.0, 3.0, 2.0)


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #
@dataclass
class Node:
    name: str = "node"
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: Quaternion = field(default_factory=Quaternion.identity)
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    geometry: Optional[Geometry] = None
    material: Material = field(default_factory=Material)
    children: List["Node"] = field(default_factory=list)
    parent: Optional["Node"] = None
    visible: bool = True
    interactive: bool = True
    tags: List[str] = field(default_factory=list)
    #: optional per-frame update ``fn(node, t_seconds)``
    animation: Optional[Callable[["Node", float], None]] = None
    #: set by the interaction layer while grabbed
    grabbed_by: Optional[str] = None
    metadata: Dict[str, object] = field(default_factory=dict)

    # -- hierarchy ------------------------------------------------------ #
    def add(self, child: "Node") -> "Node":
        # Detach from any previous parent first: otherwise the node stays in two
        # children lists at once, which double-renders it and makes world
        # transforms depend on traversal order.
        if child.parent is not None and child.parent is not self:
            child.parent.remove(child)
        if child not in self.children:
            self.children.append(child)
        child.parent = self
        return child

    def remove(self, child: "Node") -> None:
        if child in self.children:
            self.children.remove(child)
        if child.parent is self:
            child.parent = None

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float).reshape(3)
        self.scale = np.asarray(self.scale, dtype=float).reshape(3)

    # -- transforms ----------------------------------------------------- #
    @property
    def world_position(self) -> np.ndarray:
        if self.parent is None:
            return self.position.copy()
        return self.parent.world_position + self.parent.world_rotation.rotate(
            Vec3.from_array(self.position)
        ).v

    @property
    def world_rotation(self) -> Quaternion:
        if self.parent is None:
            return self.rotation
        return (self.parent.world_rotation * self.rotation).normalized()

    @property
    def world_scale(self) -> np.ndarray:
        if self.parent is None:
            return self.scale.copy()
        return self.parent.world_scale * self.scale

    def local_matrix(self) -> np.ndarray:
        m = self.world_rotation.to_matrix() * self.scale
        out = np.eye(4)
        out[:3, :3] = m
        out[:3, 3] = self.position
        return out

    def world_matrix(self) -> np.ndarray:
        if self.parent is None:
            return self.local_matrix()
        return self.parent.world_matrix() @ self.local_matrix()

    # -- helpers -------------------------------------------------------- #
    def translate(self, delta) -> None:
        self.position = self.position + np.asarray(delta, dtype=float).reshape(3)

    def rotate_by(self, quat: Quaternion) -> None:
        self.rotation = (quat * self.rotation).normalized()

    def scale_by(self, factor: float) -> None:
        f = max(0.05, float(factor))
        self.scale = np.clip(self.scale * f, 0.02, 50.0)

    def bounding_radius(self) -> float:
        if self.geometry is None:
            return 0.1
        r = float(np.max(np.linalg.norm(self.geometry.vertices, axis=1)))
        return r * float(np.max(self.world_scale))

    def traverse(self) -> Iterable["Node"]:
        yield self
        for c in list(self.children):
            yield from c.traverse()


# --------------------------------------------------------------------------- #
# Scene
# --------------------------------------------------------------------------- #
class Scene:
    def __init__(self, name: str = "scene"):
        self.name = name
        self.root = Node("root")
        self.lights: List[Light] = []
        self.sky_color = np.array([0.05, 0.06, 0.09])
        self._index: Dict[str, Node] = {}
        self.time_s = 0.0
        self.revision = 0

    # -- construction --------------------------------------------------- #
    def add(self, node: Node) -> Node:
        self.root.add(node)
        self._index[node.name] = node
        self.revision += 1
        return node

    def add_box(self, name: str, size=(0.2, 0.2, 0.2), position=(0, 1, -1),
                color=(0.9, 0.4, 0.2), **kw) -> Node:
        return self.add(Node(name, np.asarray(position, float), geometry=BoxGeometry(size),
                             material=Material(base_color=color), **kw))

    def add_sphere(self, name: str, radius: float = 0.12, position=(0, 1, -1),
                   color=(0.3, 0.7, 0.95), **kw) -> Node:
        return self.add(Node(name, np.asarray(position, float),
                             geometry=SphereGeometry(radius),
                             material=Material(base_color=color), **kw))

    def find(self, name: str) -> Optional[Node]:
        if name in self._index:
            return self._index[name]
        for n in self.root.traverse():
            if n.name == name:
                self._index[name] = n
                return n
        return None

    # -- frame ---------------------------------------------------------- #
    def update(self, dt: float) -> None:
        self.time_s += dt
        for node in list(self.root.traverse()):
            if node.animation and node.visible:
                node.animation(node, self.time_s)

    def render_items(self) -> List[Tuple[Node, np.ndarray, np.ndarray, np.ndarray]]:
        """World-space triangles ready for a renderer.

        Returns ``(node, V, tri, N)`` tuples: transformed vertices, triangle
        indices, and per-face normals.
        """
        items = []
        for node in self.root.traverse():
            if not node.visible or node.geometry is None:
                continue
            M = node.world_matrix()
            V = (node.geometry.vertices @ M[:3, :3].T) + M[:3, 3]
            R = M[:3, :3]
            N = node.geometry.normals @ np.linalg.inv(R).T
            norms = np.linalg.norm(N, axis=1, keepdims=True)
            N = N / np.maximum(norms, 1e-9)
            items.append((node, V, node.geometry.triangles, N))
        return items

    def reset_revision(self) -> None:
        self.revision = 0


# --------------------------------------------------------------------------- #
# Ray casting
# --------------------------------------------------------------------------- #
def ray_sphere(origin: np.ndarray, direction: np.ndarray, centre: np.ndarray,
               radius: float) -> Optional[float]:
    oc = origin - centre
    b = float(np.dot(oc, direction))
    c = float(np.dot(oc, oc)) - radius * radius
    disc = b * b - c
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    t0, t1 = -b - sq, -b + sq
    if t0 > 1e-4:
        return t0
    if t1 > 1e-4:
        return t1
    return None


def ray_triangle(origin: np.ndarray, direction: np.ndarray,
                 a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Optional[float]:
    """Moller-Trumbore ray/triangle intersection."""
    e1 = b - a
    e2 = c - a
    p = np.cross(direction, e2)
    det = float(np.dot(e1, p))
    if abs(det) < 1e-9:
        return None
    inv = 1.0 / det
    tvec = origin - a
    u = float(np.dot(tvec, p)) * inv
    if u < 0.0 or u > 1.0:
        return None
    q = np.cross(tvec, e1)
    v = float(np.dot(direction, q)) * inv
    if v < 0.0 or u + v > 1.0:
        return None
    t = float(np.dot(e2, q)) * inv
    return t if t > 1e-4 else None


def raycast(scene: Scene, origin, direction, max_distance: float = 50.0):
    """Nearest interactive hit: ``(node, point, distance)`` or ``None``."""
    o = np.asarray(origin, dtype=float).reshape(3)
    d = np.asarray(direction, dtype=float).reshape(3)
    n = np.linalg.norm(d)
    if n < 1e-9:
        return None
    d = d / n

    best = None
    for node in scene.root.traverse():
        if not node.visible or not node.interactive or node.geometry is None:
            continue
        centre = node.world_position
        radius = node.bounding_radius()
        t_sphere = ray_sphere(o, d, centre, radius + 1e-3)
        if t_sphere is None or t_sphere > max_distance:
            continue
        M = node.world_matrix()
        V = (node.geometry.vertices @ M[:3, :3].T) + M[:3, 3]
        for (i, j, k) in node.geometry.triangles:
            t = ray_triangle(o, d, V[i], V[j], V[k])
            if t is not None and t <= max_distance and (best is None or t < best[2]):
                best = (node, o + d * t, t)
    return best
