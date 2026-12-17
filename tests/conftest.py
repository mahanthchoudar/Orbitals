"""Shared pytest fixtures."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vrlink.app.scene_builder import build_demo_scene, build_minimal_scene  # noqa: E402
from vrlink.shared.config import AppConfig  # noqa: E402


@pytest.fixture
def cfg() -> AppConfig:
    c = AppConfig()
    c.validate()
    return c


@pytest.fixture
def small_cfg() -> AppConfig:
    """A config optimised for fast tests, not for visual quality."""
    c = AppConfig()
    c.render.eye_width = 160
    c.render.eye_height = 160
    c.display.per_eye_width_px = 160
    c.display.per_eye_height_px = 160
    c.validate()
    return c


@pytest.fixture
def demo_scene():
    return build_demo_scene()


@pytest.fixture
def minimal_scene():
    return build_minimal_scene()
