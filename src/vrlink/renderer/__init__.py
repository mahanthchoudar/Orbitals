"""Rendering backends behind one interface (software | blender | null)."""
from __future__ import annotations

from .base import RenderRequest, Renderer  # noqa: F401
from .blender_bridge import BlenderRenderer, LoopbackRenderer, NullRenderer  # noqa: F401
from .software import SoftwareRenderer  # noqa: F401
from ..shared.logging_setup import get_logger

__all__ = [
    "Renderer",
    "RenderRequest",
    "SoftwareRenderer",
    "BlenderRenderer",
    "LoopbackRenderer",
    "NullRenderer",
    "RendererUnavailable",
    "make_renderer",
]

log = get_logger("renderer")


class RendererUnavailable(RuntimeError):
    """A renderer was requested explicitly and could not be reached."""


def make_renderer(name: str = "software", *, cfg=None, allow_loopback: bool = True,
                  strict: bool = False) -> Renderer:
    """Factory used by the app and the CLI.

    ``blender`` tries a real bridge first. If it cannot connect, the default is
    to keep working with the CPU rasteriser **and say so** -- a missing Blender
    is a degradation, not a crash. ``strict=True`` turns that degradation into
    :class:`RendererUnavailable`, which is what ``vrlink-server
    --strict-renderer`` uses so a production session cannot silently render at
    a fraction of the intended quality.

    ``allow_loopback`` is the historical test seam: it returns the in-process
    bridge stand-in, whose ``info()["backend"]`` is ``"blender-loopback"`` so no
    caller can mistake it for a real Eevee frame.
    """
    name = (name or "software").lower()
    if name == "software":
        return SoftwareRenderer()
    if name == "null":
        return NullRenderer()
    if name == "blender":
        if cfg is None:
            return LoopbackRenderer()
        renderer = BlenderRenderer(
            host=cfg.blender_host, port=cfg.blender_port,
            timeout_s=30.0,
            fallback=SoftwareRenderer(),
            # Quality knobs travel with every request (see RenderConfig).
            samples=getattr(cfg, "blender_samples", 8),
            shadows=getattr(cfg, "blender_shadows", True),
            engine=getattr(cfg, "blender_engine", "auto"),
            antialias=getattr(cfg, "blender_antialias", True),
            compress=getattr(cfg, "blender_compress", False),
        )
        if renderer.connect():
            return renderer
        where = f"{cfg.blender_host}:{cfg.blender_port}"
        if strict:
            raise RendererUnavailable(
                f"Blender render bridge unreachable at {where}. Start the VR Link "
                "add-on server (or blender/vrlink_render_worker.py), fix "
                "render.blender_host/blender_port, or drop --strict-renderer to "
                "render with the CPU rasteriser instead."
            )
        log.warning(
            "Blender bridge unreachable at %s; falling back to the CPU "
            "rasteriser. Frame rate and quality will be lower than the "
            "Blender profile in the docs.", where)
        if allow_loopback:
            return LoopbackRenderer()
        return renderer
    raise ValueError(f"unknown renderer backend {name!r}")
