"""Software rasterizer: a real renderer with no GPU and no dependencies.

Why it exists: it makes the entire VR pipeline runnable and *verifiable* on any
machine (including CI and this development box, which has no Blender), and it
gives the Blender path a reference to compare against. It is a genuine
z-buffered triangle rasterizer with near-plane clipping and per-face shading,
not a stub.

Performance is CPU-scale, not GPU-scale, which is exactly why the Mac-side
Blender/Eevee backend exists for production; both produce the same stereo
frame interface.
"""
from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

import numpy as np

from ..shared.logging_setup import get_logger
from .base import RenderRequest, Renderer

log = get_logger("renderer.software")


def _clip_near(tri_view: np.ndarray, near: float) -> List[np.ndarray]:
    """Clip one triangle (in view space) against the plane ``z = -near``.

    Camera looks down -Z, so visible points satisfy ``z <= -near``. Returns a
    list of triangles (0, 1 or 2) covering the visible part.
    """
    inside = [v for v in tri_view if v[2] <= -near]
    if len(inside) == 3:
        return [tri_view]
    if len(inside) == 0:
        return []
    poly: List[np.ndarray] = []
    n = len(tri_view)
    for i in range(n):
        a = tri_view[i]
        b = tri_view[(i + 1) % n]
        a_in = a[2] <= -near
        b_in = b[2] <= -near
        if a_in:
            poly.append(a)
        if a_in != b_in:
            t = (-near - a[2]) / (b[2] - a[2])
            poly.append(a + (b - a) * t)
    out: List[np.ndarray] = []
    for i in range(1, len(poly) - 1):
        out.append(np.array([poly[0], poly[i], poly[i + 1]]))
    return out


class SoftwareRenderer(Renderer):
    name = "software"

    def __init__(self, ambient: float = 0.22, specular: float = 0.25,
                 cull_backfaces: bool = True, max_triangles: int = 20000,
                 near: float = 0.05):
        self.ambient = ambient
        self.specular = specular
        self.cull_backfaces = cull_backfaces
        self.max_triangles = max_triangles
        self.near = near
        self.frames = 0
        self.triangles_drawn = 0
        self.last_ms = 0.0

    # -- main entry ----------------------------------------------------- #
    def render_eye(self, request: RenderRequest) -> np.ndarray:
        t0 = time.perf_counter()
        view = request.eye.view_matrix
        proj = request.eye.projection
        w, h = request.eye.width, request.eye.height

        bg = np.array(request.background, dtype=float).reshape(3)
        image = np.empty((h, w, 3), dtype=np.uint8)
        backdrop = self._backdrop(request.background_image, w, h)
        if backdrop is None:
            image[:, :] = np.clip(bg * 255.0, 0, 255).astype(np.uint8)
        else:
            image[:, :] = backdrop

        zbuffer = np.full((h, w), np.inf, dtype=np.float64)
        cam_pos = np.linalg.inv(view)[:3, 3]
        light_dir, light_color, light_intensity = self._key_light(request.scene)

        items = request.scene.render_items()
        count = 0
        # With a camera backdrop this is AR passthrough: the virtual room shell
        # would occlude the real room, so only "environment" scenery is hidden.
        # Virtual objects still draw on top and occlude the camera correctly.
        hide_environment = request.background_image is not None
        for node, V_world, tris, face_normals in items:
            if node.material.wireframe:
                continue
            if hide_environment and "environment" in node.tags:
                continue
            color = np.array(node.material.base_color, dtype=float)
            emissive = float(node.material.emissive)
            for fi, (i, j, k) in enumerate(tris):
                if count >= self.max_triangles:
                    break
                count += 1
                tri_world = np.array([V_world[i], V_world[j], V_world[k]])

                # Face shading in world space (view-independent for diffuse).
                n = face_normals[fi] if fi < len(face_normals) else np.array([0.0, 1.0, 0.0])
                to_cam = cam_pos - tri_world.mean(axis=0)
                dist = np.linalg.norm(to_cam)
                if dist < 1e-9:
                    continue
                to_cam = to_cam / dist
                if self.cull_backfaces and float(np.dot(n, to_cam)) <= 0.0:
                    continue

                ndl = max(0.0, float(np.dot(n, -light_dir)))
                diffuse = ndl * light_intensity * light_color
                # Cheap Blinn-Phong specular on the face normal.
                half = -light_dir + to_cam
                hn = np.linalg.norm(half)
                spec = 0.0
                if hn > 1e-9:
                    spec = float(np.dot(n, half / hn)) ** 24 * self.specular * ndl
                shade = np.clip(self.ambient + diffuse + spec, 0.0, 4.0)
                face_color = np.clip(color * shade + emissive, 0.0, 1.0)

                tri_view = (tri_world @ view[:3, :3].T) + view[:3, 3]
                for piece in _clip_near(tri_view, self.near):
                    self._rasterize(image, zbuffer, piece, proj, w, h, face_color)

        self.triangles_drawn = count
        self.frames += 1
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return image

    # -- helpers -------------------------------------------------------- #
    def _backdrop(self, camera, w: int, h: int):
        """Scale a camera frame to cover one eye, centre-cropped.

        This is the AR passthrough background: the scene is rasterised over
        it, so opaque objects occlude the real world correctly. The index maps
        are cached per source size, making the per-frame cost one gather.
        """
        if camera is None:
            return None
        camera = np.asarray(camera)
        if camera.ndim != 3 or camera.shape[2] < 3 or camera.size == 0:
            return None
        src_h, src_w = camera.shape[:2]
        if src_h < 1 or src_w < 1:
            return None
        cache = getattr(self, "_backdrop_maps", None)
        if cache is None:
            cache = self._backdrop_maps = {}
        key = (src_h, src_w, h, w)
        maps = cache.get(key)
        if maps is None:
            scale = max(w / src_w, h / src_h)       # cover, never letterbox
            ys = ((np.arange(h) + 0.5 - h / 2.0) / scale + src_h / 2.0).astype(np.int32)
            xs = ((np.arange(w) + 0.5 - w / 2.0) / scale + src_w / 2.0).astype(np.int32)
            ys = np.clip(ys, 0, src_h - 1)
            xs = np.clip(xs, 0, src_w - 1)
            maps = (ys, xs)
            cache[key] = maps
        ys, xs = maps
        return camera[ys][:, xs, :3]

    def _key_light(self, scene) -> Tuple[np.ndarray, np.ndarray, float]:
        for light in scene.lights:
            if light.kind == "directional":
                d = np.array(light.direction, dtype=float)
                n = np.linalg.norm(d)
                return (d / n if n > 1e-9 else np.array([0.0, -1.0, 0.0]),
                        np.array(light.color, dtype=float), float(light.intensity))
        return np.array([-0.35, -0.9, -0.25]), np.array([1.0, 1.0, 1.0]), 0.9

    def _rasterize(self, image: np.ndarray, zbuffer: np.ndarray,
                   tri_view: np.ndarray, proj: np.ndarray,
                   w: int, h: int, color: np.ndarray) -> None:
        # view -> clip -> NDC
        clip = (tri_view @ proj[:3, :3].T) + proj[:3, 3]
        w_clip = -tri_view[:, 2]                 # w = -z_view for a standard projection
        if np.any(w_clip <= 1e-6):
            return
        ndc = clip / w_clip[:, None]
        sx = (ndc[:, 0] * 0.5 + 0.5) * w
        sy = (0.5 - ndc[:, 1] * 0.5) * h
        depth = -tri_view[:, 2]

        minx = max(0, int(math.floor(sx.min())))
        maxx = min(w - 1, int(math.ceil(sx.max())))
        miny = max(0, int(math.floor(sy.min())))
        maxy = min(h - 1, int(math.ceil(sy.max())))
        if minx > maxx or miny > maxy:
            return

        x0, y0, x1, y1, x2, y2 = sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-9:
            return

        xs = np.arange(minx, maxx + 1)
        ys = np.arange(miny, maxy + 1)
        px, py = np.meshgrid(xs + 0.5, ys + 0.5)

        w0 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / area
        w1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / area
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not mask.any():
            return

        z = w2 * depth[0] + w1 * depth[1] + w0 * depth[2]
        sub_z = zbuffer[miny:maxy + 1, minx:maxx + 1]
        better = mask & (z < sub_z)
        if not better.any():
            return
        sub_z[better] = z[better]
        sub_img = image[miny:maxy + 1, minx:maxx + 1]
        c = np.clip(color * 255.0, 0, 255).astype(np.uint8)
        sub_img[better] = c

    def info(self) -> dict:
        return {
            "backend": self.name,
            "frames": self.frames,
            "triangles_last_frame": self.triangles_drawn,
            "last_eye_ms": round(self.last_ms, 2),
        }
