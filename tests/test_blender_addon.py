"""Blender add-on: panel wiring, engine choice and the port contract.

Blender is not a test dependency and is not installed in CI, so ``bpy`` and
``mathutils`` are stubbed. What is exercised here is everything about the
add-on that is *not* Blender-specific: which host/port the UI operators pass to
the server, which Eevee engine name is selected, the register/unregister
lifecycle, and the fact that the add-on's default port agrees with the Mac-side
``BlenderRenderer`` and the shipped config.

The panel bug these tests pin down: the *Start server* operator called
``start_server(context.scene.vrlink_port)``, passing the port as the ``host``
argument, so the server tried to bind a hostname of ``"47790"``.

Also covered here: the two ways the render server can be run -- in this Blender
(the default) or handed to the background worker (``blender_worker`` path), and
the fact that the worker's argument parsing tolerates Blender's own flags.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADDON_PATH = ROOT / "blender" / "vrlink_addon.py"


# --------------------------------------------------------------------------- #
# Stubs for the Blender-provided modules
# --------------------------------------------------------------------------- #
class _Operator:
    def report(self, *args, **kwargs):
        pass


class _Panel:
    pass


class _IntProperty(dict):
    """Stands in for bpy.props.IntProperty: just records the kwargs."""


class _EngineEnum:
    def __init__(self, engines):
        self._engines = engines

    @property
    def enum_items(self):
        return [types.SimpleNamespace(identifier=e, name=e) for e in self._engines]


class _TimerRegistry:
    """Stands in for ``bpy.app.timers``: records what was registered.

    Blender identifies a timer by the callback object it was given, so the
    add-on stores its bound method once and reuses it. Bound methods compare
    equal when they share ``__self__`` and ``__func__``, which is what makes
    list membership here behave like ``bpy.app.timers.is_registered``.
    """

    def __init__(self):
        self.calls = []
        self.registered = []

    def register(self, function, first_interval=0.0, persistent=False):
        if function not in self.registered:
            self.registered.append(function)
        self.calls.append({"function": function,
                           "first_interval": first_interval,
                           "persistent": persistent})

    def is_registered(self, function):
        return function in self.registered

    def unregister(self, function):
        self.registered = [f for f in self.registered if f != function]


def _bpy_stub(engines):
    bpy = types.ModuleType("bpy")
    registrar = types.SimpleNamespace(classes=[])

    def register_class(klass):
        registrar.classes.append(klass)

    def unregister_class(klass):
        registrar.classes = [c for c in registrar.classes if c is not klass]

    class _RenderSettings:
        bl_rna = types.SimpleNamespace(
            properties={"engine": _EngineEnum(engines)})

    # A fresh Scene class per load keeps `vrlink_port` from leaking between tests.
    bpy.types = types.SimpleNamespace(
        Operator=_Operator, Panel=_Panel, Scene=type("Scene", (), {}),
        RenderSettings=_RenderSettings)
    bpy.props = types.SimpleNamespace(IntProperty=_IntProperty)
    bpy.utils = types.SimpleNamespace(register_class=register_class,
                                      unregister_class=unregister_class)
    bpy.registrar = registrar
    bpy.app = types.SimpleNamespace(version_string="4.2.0", version=(4, 2, 0),
                                    timers=_TimerRegistry())
    bpy.ops = types.SimpleNamespace(
        wm=types.SimpleNamespace(read_factory_settings=lambda **k: None))
    bpy.data = types.SimpleNamespace(
        meshes=types.SimpleNamespace(new=lambda *a, **k: object()),
        objects=types.SimpleNamespace(new=lambda *a, **k: object()),
        cameras=types.SimpleNamespace(new=lambda *a, **k: object()),
        materials=types.SimpleNamespace(new=lambda *a, **k: object()))
    bpy.context = types.SimpleNamespace(scene=types.SimpleNamespace(
        collection=types.SimpleNamespace(
            objects=types.SimpleNamespace(link=lambda o: None))))
    return bpy


def _mathutils_stub():
    mod = types.ModuleType("mathutils")

    class _Vec(tuple):
        def __new__(cls, v=(0.0, 0.0, 0.0)):
            return super().__new__(cls, tuple(v))

    class Vector(_Vec):
        pass

    class Euler(_Vec):
        pass

    class Quaternion(_Vec):
        pass

    class Matrix(tuple):
        def __new__(cls, rows=(0.0,)):
            return super().__new__(cls, tuple(rows))

        def inverted(self):
            return self

        @property
        def transposed(self):
            return self

    mod.Vector, mod.Euler, mod.Quaternion, mod.Matrix = Vector, Euler, Quaternion, Matrix
    return mod


class _FakeServer:
    """Records how the add-on constructs its listening server."""

    def __init__(self, host, port):
        self.host = host
        self.port = port
        self.stats = {"clients": 0, "scene_builds": 0, "renders": 0, "errors": 0}
        self.alive = True
        self._timer = True
        self.repairs = 0

    def start(self):
        pass

    def is_alive(self):
        return self.alive

    def stop(self):
        self.alive = False

    # -- the main-thread timer, which Blender can drop ------------------ #
    def timer_registered(self):
        return self._timer

    def drop_timer(self):
        """What loading a ``.blend`` does to a non-persistent timer."""
        self._timer = False

    def ensure_timer(self):
        if self._timer:
            return False
        self._timer = True
        self.repairs += 1
        return True


class _Harness(types.SimpleNamespace):
    @property
    def last(self):
        return self.recorded[-1]

    def context(self, port):
        return types.SimpleNamespace(
            scene=types.SimpleNamespace(vrlink_port=port))


@pytest.fixture()
def addon(monkeypatch):
    """Load the add-on from disk against stubbed bpy/mathutils.

    monkeypatch installs the stubs in ``sys.modules`` and restores them after
    the test, so no real Blender is needed and nothing leaks between tests.
    """
    engines = ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"]

    def fake_server_factory(host, port):
        inst = _FakeServer(host, port)
        recorded.append((host, port))
        return inst

    recorded = []
    fake_server_factory.recorded = recorded

    monkeypatch.setitem(sys.modules, "bpy", _bpy_stub(engines))
    monkeypatch.setitem(sys.modules, "mathutils", _mathutils_stub())

    spec = importlib.util.spec_from_file_location("vrlink_addon_under_test",
                                                  ADDON_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    real_server = mod._Server
    mod._Server = fake_server_factory
    mod._server = None
    # The add-on writes to the user's real diagnostic log (~/Library/Logs/...).
    # Deliberately failing renders here must not fill the file people tail when
    # the bridge misbehaves. Tests that assert logging set their own path.
    mod.LOG_PATH = "-"

    return _Harness(mod=mod, recorded=recorded, engines=engines,
                    bpy=sys.modules["bpy"], server=fake_server_factory,
                    RealServer=real_server)


# --------------------------------------------------------------------------- #
# The regression this file exists for
# --------------------------------------------------------------------------- #
class TestPanelWiring:
    def test_start_operator_passes_host_and_port(self, addon):
        """The panel button must send the host separately from the port."""
        # The historical defect, reproduced by calling positionally: the port
        # lands in `host`, and the server then tries to bind "47790" as a name.
        addon.mod.start_server(47790)
        assert addon.recorded[0] == (47790, 47790), "historical bug shape"

        addon.mod._server = None
        addon.recorded.clear()
        result = addon.mod.VRLINK_OT_start().execute(
            addon.context(addon.mod.DEFAULT_PORT))

        assert result == {"FINISHED"}
        assert addon.last == ("127.0.0.1", 47790)

    def test_custom_port_from_the_scene_property_is_honoured(self, addon):
        addon.mod.VRLINK_OT_start().execute(addon.context(49000))
        assert addon.last == ("127.0.0.1", 49000)

    def test_unset_port_falls_back_to_the_default(self, addon):
        addon.mod.VRLINK_OT_start().execute(addon.context(0))
        assert addon.last == ("127.0.0.1", addon.mod.DEFAULT_PORT)

    def test_host_is_never_the_port(self, addon):
        """A numeric host would be a bind failure; guard against a regression."""
        addon.mod.VRLINK_OT_start().execute(addon.context(47790))
        host, port = addon.last
        assert isinstance(host, str) and not host.isdigit()
        assert isinstance(port, int)


class TestServerLifecycle:
    def test_start_reports_running_host_and_port(self, addon):
        status = addon.mod.start_server(port=47790)
        assert status["running"] is True
        assert status["host"] == "127.0.0.1"
        assert status["port"] == 47790
        assert status["clients"] == 0 and status["renders"] == 0

    def test_starting_twice_does_not_rebind(self, addon):
        addon.mod.start_server(port=47790)
        addon.mod.start_server(port=47790)
        assert len(addon.recorded) == 1, "a live server must be reused"

    def test_stop_clears_the_global_and_reports_stopped(self, addon):
        addon.mod.start_server(port=47790)
        assert addon.mod.stop_server() == {"running": False}
        assert addon.mod._server is None
        assert addon.mod.server_status() == {"running": False}
        # ...and starting again after a stop builds a fresh server.
        addon.mod.start_server(port=47791)
        assert len(addon.recorded) == 2

    def test_status_before_start(self, addon):
        assert addon.mod.server_status() == {"running": False}

    def test_starting_again_repairs_a_lost_timer(self, addon):
        """A .blend load kills the timer, not the socket: Start must fix it.

        The live failure: the panel still showed "Listening on 127.0.0.1:47790",
        so pressing Start again looked like it should help -- but this path used
        to return "already running" without touching the timer, and every
        request stayed queued forever.
        """
        addon.mod.start_server(port=47790)
        server = addon.mod._server
        server.drop_timer()

        status = addon.mod.start_server(port=47790)

        assert server.repairs == 1, "the live server is repaired, not replaced"
        assert status["repaired"] is True
        assert len(addon.recorded) == 1, "a second Start must not rebind"
        assert addon.mod.server_status()["timer"] is True


class TestRenderTimer:
    """A ``.blend`` load deletes non-persistent timers; the bridge must not die.

    Measured on the live Blender 5.1 GUI session: the add-on log ended at
    ``job 141: op=ping queued`` and never ticked again, the socket still
    accepted connections, and every request queued unanswered (a ``sample`` of
    the process shows the main thread idle in the event loop, not rendering).
    ``bpy.app.timers.register`` documents ``persistent`` as "Don't remove timer
    when a new file is loaded" -- and its default is False.
    """

    def test_the_tick_is_registered_persistent(self, addon):
        server = addon.RealServer("127.0.0.1", 0)   # ephemeral port, real bind
        try:
            server.start()
            call = addon.bpy.app.timers.calls[-1]
            assert call["persistent"] is True, (
                "a non-persistent timer is deleted when a .blend is loaded")
            assert server.timer_registered() is True
            assert server.is_alive() is True
        finally:
            server.stop()

    def test_a_lost_timer_is_reported_in_the_status(self, addon):
        addon.mod.start_server(port=47790)
        addon.mod._server.drop_timer()
        assert addon.mod.server_status()["timer"] is False


class TestStalledDispatch:
    """A request to a bridge whose tick is gone must fail fast, not hang."""

    def test_a_scene_job_with_no_tick_is_answered_with_the_repair(self, addon,
                                                                 monkeypatch):
        monkeypatch.setattr(addon.mod, "_STALL_GRACE_S", 0.05)
        server = addon.RealServer("127.0.0.1", 0)   # never bound, never ticks

        t0 = time.perf_counter()
        meta, payload = server._dispatch({"op": "scene"})
        elapsed = time.perf_counter() - t0

        assert meta["ok"] is False
        assert payload == b""
        assert "Start server" in meta["error"]
        assert "timer" in meta["error"]
        assert elapsed < 2.0, f"waited {elapsed:.1f}s on a dead bridge"
        assert server.stats["errors"] == 1

    def test_a_job_is_answered_while_the_timer_ticks(self, addon):
        server = addon.RealServer("127.0.0.1", 0)
        server._running = True
        stop = threading.Event()

        def tick_loop():
            while not stop.is_set():
                server._tick()
                time.sleep(0.005)

        thread = threading.Thread(target=tick_loop, daemon=True)
        thread.start()
        try:
            meta, payload = server._dispatch({"op": "ping"})
        finally:
            stop.set()
            thread.join(timeout=1.0)

        assert meta["ok"] is True
        assert payload == b""

    def test_a_busy_main_thread_is_not_called_a_dead_timer(self, addon,
                                                           monkeypatch):
        """A job in flight freezes the tick count too: that is latency."""
        monkeypatch.setattr(addon.mod, "_STALL_GRACE_S", 0.05)
        monkeypatch.setattr(addon.mod, "_JOB_TIMEOUT_S", 0.3)
        server = addon.RealServer("127.0.0.1", 0)
        server._in_job = True       # a render is executing on the main thread

        meta, _ = server._dispatch({"op": "render"})

        assert "did not answer in time" in meta["error"]
        assert "Start server" not in meta["error"]


class TestWorkerAndBlockingLoop:
    """Rendering can also run in a background Blender (see RUNBOOK step B5)."""

    def test_worker_script_ships_beside_the_addon(self, addon):
        path = addon.mod.worker_script_path()
        assert os.path.exists(path), path
        assert path.endswith("vrlink_render_worker.py")

    def test_worker_parses_blender_style_arguments(self, addon):
        """Blender's own flags come first; ours follow the ``--`` separator."""
        spec = importlib.util.spec_from_file_location(
            "vrlink_worker_under_test", addon.mod.worker_script_path())
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)

        args = worker._parse_args(["blender", "-b", "--", "--host", "0.0.0.0",
                                   "--port", "49001"])
        assert (args.host, args.port) == ("0.0.0.0", 49001)

        args = worker._parse_args(["blender", "-b"])
        assert (args.host, args.port) == (addon.mod.DEFAULT_HOST,
                                          addon.mod.DEFAULT_PORT)

    def test_start_server_can_delegate_to_a_worker(self, addon, monkeypatch):
        calls = []

        def fake_worker(host, port):
            calls.append((host, port))
            return {"running": True, "host": host, "port": port, "worker": True}

        monkeypatch.setattr(addon.mod, "start_worker", fake_worker)
        status = addon.mod.start_server(port=49000, in_process=False)

        assert status["worker"] is True
        assert calls == [("127.0.0.1", 49000)]
        assert addon.mod._server is None, "nothing should be served in-process"

    def test_blocking_loop_serves_until_stopped(self, addon, monkeypatch):
        """A background Blender has no event loop, so the loop drives the work."""
        events = []

        class FakeServer:
            def __init__(self, host, port):
                self.host, self.port = host, port

            def _bind(self):
                events.append("bind")

            def is_alive(self):
                return events.count("tick") < 3

            def _tick(self):
                events.append("tick")
                return 0.0

            def stop(self):
                events.append("stop")

        monkeypatch.setattr(addon.mod, "_Server", FakeServer)
        addon.mod.run_blocking(host="127.0.0.1", port=47790)

        assert events[0] == "bind"
        assert events.count("tick") == 3
        assert events[-1] == "stop"


class TestWarmupAfterSceneUpload:
    """The first render after a scene upload is wrong, so one is discarded.

    Measured on Blender 5.1 (headless and GUI alike): rendering the same pose
    twice is bit-identical, but the *first* frame after a rebuild lands between
    the requested pose and the previous one (~12/255 from the correct frame).
    The add-on spends one render per upload rather than guessing at the cause;
    these tests pin that it spends exactly one, and only after an upload.
    """

    def _reply(self):
        import queue

        return queue.Queue()

    def _render_header(self):
        return {"op": "render", "width": 4, "height": 4, "eye": "left"}

    def test_first_render_after_upload_is_spent_and_discarded(self, addon,
                                                             monkeypatch):
        renders = []
        monkeypatch.setattr(addon.mod, "rebuild_scene",
                            lambda header: {"objects": 1})
        monkeypatch.setattr(addon.mod, "render_eye",
                            lambda header: renders.append(header) or b"\x00")
        server = addon.RealServer("127.0.0.1", 47790)

        reply = self._reply()
        server._run_job(1, {"op": "scene"}, reply)
        meta, _ = reply.get_nowait()
        assert meta["ok"] is True
        assert server.stats["scene_builds"] == 1
        assert server._warmup is True

        reply = self._reply()
        server._run_job(2, self._render_header(), reply)
        meta, payload = reply.get_nowait()
        assert meta["ok"] is True and payload == b"\x00"
        assert len(renders) == 2, "one render is spent settling the rebuild"
        assert server.stats["renders"] == 1, "only the real frame is counted"
        assert server._warmup is False

        reply = self._reply()
        server._run_job(3, self._render_header(), reply)
        reply.get_nowait()
        assert len(renders) == 3, "later frames must not pay the extra render"
        assert server.stats["renders"] == 2

    def test_render_without_a_scene_upload_does_not_warm_up(self, addon,
                                                           monkeypatch):
        renders = []
        monkeypatch.setattr(addon.mod, "render_eye",
                            lambda header: renders.append(header) or b"\x00")
        server = addon.RealServer("127.0.0.1", 47790)

        reply = self._reply()
        server._run_job(1, self._render_header(), reply)
        reply.get_nowait()
        assert len(renders) == 1
        assert server.stats["renders"] == 1

    def test_a_failed_render_is_reported_not_swallowed(self, addon,
                                                      monkeypatch):
        def boom(header):
            raise RuntimeError("no camera")

        monkeypatch.setattr(addon.mod, "render_eye", boom)
        server = addon.RealServer("127.0.0.1", 47790)

        reply = self._reply()
        server._run_job(1, self._render_header(), reply)
        meta, _ = reply.get_nowait()
        assert meta["ok"] is False
        assert "no camera" in meta["error"]
        assert server.stats["errors"] == 1
        assert server.stats["renders"] == 0


class TestEngineSelection:
    def test_prefers_eevee_next(self, addon):
        assert addon.mod._engine() == "BLENDER_EEVEE_NEXT"

    def test_falls_back_to_legacy_eevee(self, addon):
        addon.engines[:] = ["BLENDER_EEVEE", "BLENDER_WORKBENCH"]
        assert addon.mod._engine() == "BLENDER_EEVEE"

    def test_falls_back_to_workbench_when_no_eevee_exists(self, addon):
        addon.engines[:] = ["BLENDER_WORKBENCH"]
        assert addon.mod._engine() == "BLENDER_WORKBENCH"

    def test_never_selects_cycles(self, addon):
        """The interactive path is Eevee by requirement, not Cycles."""
        addon.engines[:] = ["CYCLES", "BLENDER_EEVEE", "BLENDER_WORKBENCH"]
        assert addon.mod._engine() == "BLENDER_EEVEE"

    def test_unknown_engine_list_still_returns_something_bindable(self, addon):
        addon.engines[:] = ["SOMETHING_NEW"]
        assert addon.mod._engine() == "BLENDER_WORKBENCH"


class TestRegistration:
    def test_register_installs_the_port_property_and_classes(self, addon):
        addon.mod.register()
        prop = addon.bpy.types.Scene.vrlink_port
        assert prop["default"] == addon.mod.DEFAULT_PORT
        assert prop["min"] == 1024 and prop["max"] == 65535
        assert set(addon.bpy.registrar.classes) == {
            addon.mod.VRLINK_OT_start, addon.mod.VRLINK_OT_stop,
            addon.mod.VRLINK_PT_panel}

    def test_unregister_removes_the_port_property_and_stops(self, addon):
        addon.mod.register()
        addon.mod.start_server(port=47790)
        addon.mod.unregister()
        assert not hasattr(addon.bpy.types.Scene, "vrlink_port")
        assert addon.mod._server is None
        assert addon.bpy.registrar.classes == []

    def test_panel_is_in_the_view3d_sidebar(self, addon):
        """docs/SETUP.md tells the user to open the N panel and the "VR Link" tab."""
        panel = addon.mod.VRLINK_PT_panel
        assert panel.bl_space_type == "VIEW_3D"
        assert panel.bl_region_type == "UI"
        assert panel.bl_category == "VR Link"

    def test_addon_display_name_matches_the_docs(self, addon):
        """SETUP.md step 3 tells the user to enable this exact name."""
        assert addon.mod.bl_info["name"] == "VR Link Render Server"
        assert addon.mod.bl_info["location"].startswith("View3D")


class TestScratchStillCleanup:
    """A rendered still is scratch space and must never survive the frame.

    ``write_still=True`` leaves a PNG behind. It is deleted when the pixels are
    read back from that PNG, but not when the Render Result is usable, and not
    when the render raises — one 400 KB orphan per frame accumulated. A single
    orphan was found in the temp directory after a 300-eye run.
    """

    def _wire(self, addon, monkeypatch, tmp_path):
        still = tmp_path / "frame.png"
        still.write_bytes(b"png")
        monkeypatch.setattr(addon.mod, "_prepare_render",
                            lambda header: (4, 4, str(still), None))
        monkeypatch.setattr(addon.bpy.ops, "render", types.SimpleNamespace(
            render=lambda **kwargs: {"FINISHED"}), raising=False)
        return still

    def test_the_still_is_removed_after_a_successful_frame(self, addon,
                                                          monkeypatch, tmp_path):
        still = self._wire(addon, monkeypatch, tmp_path)
        monkeypatch.setattr(addon.mod, "_encode_frame",
                            lambda w, h, tmp: b"\x00" * 8)
        assert addon.mod.render_eye({"op": "render"}) == b"\x00" * 8
        assert not still.exists()

    def test_the_still_is_removed_when_the_render_fails(self, addon,
                                                        monkeypatch, tmp_path):
        still = self._wire(addon, monkeypatch, tmp_path)

        def exploding(**kwargs):
            raise RuntimeError("render exploded")

        monkeypatch.setattr(addon.bpy.ops, "render",
                            types.SimpleNamespace(render=exploding))
        with pytest.raises(RuntimeError, match="render exploded"):
            addon.mod.render_eye({"op": "render"})
        assert not still.exists()

    def test_a_cancelled_render_cleans_up_and_reports(self, addon, monkeypatch,
                                                      tmp_path):
        still = self._wire(addon, monkeypatch, tmp_path)
        monkeypatch.setattr(addon.bpy.ops, "render", types.SimpleNamespace(
            render=lambda **kwargs: {"CANCELLED"}))
        with pytest.raises(RuntimeError, match="cancelled"):
            addon.mod.render_eye({"op": "render"})
        assert not still.exists()


class TestDiagnosticsLog:
    """The log the docs tell you to tail must be the log the add-on writes."""

    def test_the_default_log_path_is_predictable(self, addon):
        path = addon.mod._default_log_path()
        assert path.endswith(os.path.join("vrlink", "addon.log")), path
        assert path.startswith(os.path.expanduser("~")), path

    def test_the_default_log_path_is_not_a_temp_file(self, addon):
        """A GUI Blender's temp dir is /var/folders/... -- unrunnable from a shell."""
        import tempfile

        assert os.path.dirname(addon.mod._default_log_path()) != tempfile.gettempdir()

    def test_writing_a_log_creates_its_directory(self, addon, monkeypatch, tmp_path):
        target = tmp_path / "logs" / "vrlink" / "addon.log"
        monkeypatch.setattr(addon.mod, "LOG_PATH", str(target))
        addon.mod._log("hello from the test")
        assert "hello from the test" in target.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Objects must arrive at the size the Mac made them
# --------------------------------------------------------------------------- #
class TestSceneGeometrySize:
    """A 0.28 m cube must not render as a 1 m cube.

    The Mac bakes size into geometry vertices and the bridge builds primitives
    from ``kind``, so without the extents the add-on rendered every box 1 m, every
    sphere 0.5 m radius and every plane 8 m across. Measured against a live GUI
    bridge: a 0.28 m cube 5 m away came back 82 px tall -- identical to a 1 m
    cube, and four times its true size.
    """

    @staticmethod
    def _bmesh_stub(monkeypatch, calls):
        class _BM:
            def __init__(self):
                self.verts = [object()]

            def to_mesh(self, mesh):
                calls.append(("to_mesh",))

            def free(self):
                pass

        class _Ops:
            @staticmethod
            def create_cube(bm, size=1.0):
                calls.append(("create_cube", size))

            @staticmethod
            def scale(bm, vec=None, verts=None):
                calls.append(("scale", tuple(vec), len(verts)))

            @staticmethod
            def create_uvsphere(bm, u_segments=0, v_segments=0, radius=0.0):
                calls.append(("create_uvsphere", radius))

        stub = types.ModuleType("bmesh")
        stub.new = _BM
        stub.ops = _Ops
        monkeypatch.setitem(sys.modules, "bmesh", stub)

    def test_box_is_scaled_to_the_mac_extents(self, addon, monkeypatch):
        calls = []
        self._bmesh_stub(monkeypatch, calls)
        addon.mod._make_geometry("BoxGeometry", {
            "name": "cube", "extents": [0.28, 0.28, 0.28]})
        assert ("scale", (0.28, 0.28, 0.28), 1) in calls

    def test_sphere_gets_the_mac_radius(self, addon, monkeypatch):
        calls = []
        self._bmesh_stub(monkeypatch, calls)
        addon.mod._make_geometry("SphereGeometry", {
            "name": "ball", "extents": [0.32, 0.32, 0.32]})
        assert ("create_uvsphere", 0.16) in calls

    def test_plane_keeps_its_rectangle(self, addon, monkeypatch):
        seen = []
        self._bmesh_stub(monkeypatch, [])
        mesh = types.SimpleNamespace(
            from_pydata=lambda verts, edges, faces: seen.append((verts, faces)),
            update=lambda: None)
        monkeypatch.setattr(addon.bpy.data.meshes, "new", lambda *a, **k: mesh)

        addon.mod._make_geometry("PlaneGeometry", {
            "name": "floor", "extents": [4.0, 0.0, 2.0]})
        verts, faces = seen[0]
        xs = sorted({round(v[0], 6) for v in verts})
        ys = sorted({round(v[1], 6) for v in verts})
        assert xs == [-2.0, 2.0], xs
        assert ys == [-1.0, 1.0], ys
        assert len(faces) == 2

    def test_an_older_mac_without_extents_keeps_the_unit_primitives(self, addon,
                                                                   monkeypatch):
        calls = []
        self._bmesh_stub(monkeypatch, calls)
        addon.mod._make_geometry("BoxGeometry", {"name": "old"})
        assert ("scale", (1.0, 1.0, 1.0), 1) in calls

    def test_malformed_extents_do_not_crash_the_upload(self, addon, monkeypatch):
        calls = []
        self._bmesh_stub(monkeypatch, calls)
        addon.mod._make_geometry("BoxGeometry", {"name": "bad", "extents": "wide"})
        assert ("scale", (1.0, 1.0, 1.0), 1) in calls

    def test_zero_extent_is_clamped_rather_than_degenerate(self, addon):
        assert addon.mod._node_extents({"extents": [0.0, 1.0, 0.0]},
                                       (1, 1, 1)) == (1e-4, 1.0, 1e-4)

    def test_negative_extents_use_their_magnitude(self, addon):
        assert addon.mod._node_extents({"extents": [-0.5, 0.25, 1.0]},
                                       (1, 1, 1)) == (0.5, 0.25, 1.0)


class TestTransformUpdates:
    """The per-frame ``transforms`` op: animation and grabbing must move.

    Before this existed, the add-on rendered the scene from the last upload
    (revision unchanged, so no re-upload) and every moving object was frozen.
    """

    def _install_objects(self, addon, monkeypatch):
        class Obj:
            def __init__(self):
                self.location = None
                self.rotation_mode = None
                self.rotation_quaternion = None
                self.scale = None
                self.hide_render = False

        store = {"cube": Obj()}
        monkeypatch.setattr(addon.bpy.data, "objects",
                            types.SimpleNamespace(get=store.get), raising=False)
        monkeypatch.setattr(addon.bpy.context, "view_layer",
                            types.SimpleNamespace(update=lambda: None), raising=False)
        monkeypatch.setattr(addon.mod, "_wxyz_to_blender",
                            lambda q: ("quat", tuple(q)))
        return store

    def test_position_is_converted_from_y_up_to_z_up(self, addon, monkeypatch):
        store = self._install_objects(addon, monkeypatch)
        applied, skipped = addon.mod.apply_transforms([
            {"name": "cube", "position": [1.0, 2.0, 3.0]}])
        assert (applied, skipped) == (1, 0)
        assert tuple(store["cube"].location) == (1.0, -3.0, 2.0)

    def test_rotation_scale_and_visibility_are_applied(self, addon, monkeypatch):
        store = self._install_objects(addon, monkeypatch)
        addon.mod.apply_transforms([{
            "name": "cube", "rotation_wxyz": [1, 0, 0, 0],
            "scale": [2.0, 1.0, 0.5], "visible": False}])
        obj = store["cube"]
        assert obj.rotation_mode == "QUATERNION"
        assert obj.rotation_quaternion == ("quat", (1, 0, 0, 0))
        assert obj.scale == (2.0, 1.0, 0.5)
        assert obj.hide_render is True

    def test_unknown_names_are_skipped_not_fatal(self, addon, monkeypatch):
        self._install_objects(addon, monkeypatch)
        applied, skipped = addon.mod.apply_transforms([
            {"name": "ghost", "position": [0, 0, 0]},
            {"name": "cube", "position": [0, 0, 0]}])
        assert (applied, skipped) == (1, 1)

    def test_a_transforms_job_does_not_spend_a_warmup_render(self, addon,
                                                           monkeypatch):
        import queue

        self._install_objects(addon, monkeypatch)
        server = addon.RealServer("127.0.0.1", 47790)
        reply = queue.Queue()
        server._run_job(1, {"op": "transforms",
                            "nodes": [{"name": "cube", "position": [0, 0, 0]}]},
                       reply)
        meta, _ = reply.get_nowait()
        assert meta["ok"] is True
        assert meta["applied"] == 1
        assert server._warmup is False, "no rebuild, so nothing to settle"

    def test_a_failing_transform_is_reported(self, addon, monkeypatch):
        import queue

        def boom(nodes):
            raise RuntimeError("cannot move it")

        monkeypatch.setattr(addon.mod, "apply_transforms", boom)
        server = addon.RealServer("127.0.0.1", 47790)
        reply = queue.Queue()
        server._run_job(1, {"op": "transforms", "nodes": []}, reply)
        meta, _ = reply.get_nowait()
        assert meta["ok"] is False and "cannot move it" in meta["error"]


# --------------------------------------------------------------------------- #
# The add-on must agree with the Mac side it talks to
# --------------------------------------------------------------------------- #
class TestMacSideContract:
    def test_default_port_matches_the_mac_bridge(self, addon):
        from vrlink.renderer.blender_bridge import BlenderRenderer

        renderer = BlenderRenderer()
        assert renderer.port == addon.mod.DEFAULT_PORT
        assert renderer.host == addon.mod.DEFAULT_HOST

    def test_default_port_matches_the_shipped_blender_config(self, addon):
        from vrlink.shared.config import AppConfig

        cfg = AppConfig.load(str(ROOT / "config" / "mac.blender.json"))
        assert cfg.render.blender_port == addon.mod.DEFAULT_PORT
        assert cfg.render.blender_host == addon.mod.DEFAULT_HOST
        assert cfg.render.backend == "blender"

    def test_the_30fps_profile_is_self_consistent(self, addon):
        """The profile that measured 33.5 FPS must stay internally coherent.

        Its eye size is set in two places (the rig uses ``display``, the
        warpers and the add-on request use ``render``); disagreeing values
        would silently crop or stretch the frame.
        """
        from vrlink.shared.config import AppConfig

        cfg = AppConfig.load(str(ROOT / "config" / "mac.blender-30fps.json"))
        cfg.validate()
        assert cfg.render.blender_engine == "workbench"
        assert cfg.render.blender_compress is False
        assert cfg.render.eye_width == cfg.display.per_eye_width_px
        assert cfg.render.eye_height == cfg.display.per_eye_height_px

    def test_the_quality_profile_keeps_eevee_and_full_resolution(self, addon):
        from vrlink.shared.config import AppConfig

        cfg = AppConfig.load(str(ROOT / "config" / "mac.blender.json"))
        cfg.validate()
        assert cfg.render.blender_engine == "eevee"
        assert (cfg.render.eye_width, cfg.render.eye_height) == (640, 720)
        assert cfg.render.blender_samples >= 1

    def test_config_example_without_blender_does_not_claim_the_bridge(self, addon):
        from vrlink.shared.config import AppConfig

        cfg = AppConfig.load(str(ROOT / "config" / "mac.json"))
        assert cfg.render.backend != "blender"
