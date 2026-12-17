"""vrlink - a low-cost phone-as-headset 6DoF VR/AR system.

The package is split into layers that only depend *downwards*:

    shared      math, units, protocol, config, logging   (no deps)
    networking  transport, sessions, security            (shared)
    tracking    IMU fusion, VIO, prediction, calibration (shared)
    gestures    hand landmarks -> gesture events         (shared)
    spatial     scene graph, interaction, physics        (shared)
    vr          stereo rig, lens model, frame pipeline   (shared, tracking)
    renderer    rendering backends (software, Blender)   (spatial, vr)
    app/tools   orchestration / CLIs                     (everything)

Nothing in `tracking` or `gestures` may import a renderer, and nothing
in `renderer` may import sensors. This keeps AR/VFX extensibility open.
"""

__version__ = "0.1.0"
