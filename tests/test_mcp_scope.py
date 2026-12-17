import uuid
import json
import math
import os
import time

import numpy as np
import pytest
import tifffile
from fastmcp import FastMCP
from fastmcp.tools import ToolResult

from workflow_server.graph import Workflow
from workflow_server.mcp_scope import McpScope
from workflow_server.roles import MissingRole, ScopeError
from workflow_server.scope import connect

counts = np.arange(64 * 64, dtype="<u2").reshape(64, 64)
command_roles = {"set_defocus": "optics.focus", "get_defocus": "setting.read", "move_stage": "stage.move", "get_stage": "stage.read",
                 "set_imsize": "setting.set", "get_imsize": "setting.read", "set_dwell_time": "setting.set", "get_dwell_time": "setting.read",
                 "set_scan_region": "setting.set", "set_fov": "optics.fov", "get_fov": "setting.read", "acquire_scanned_image": "acquire.image",
                 "place_beam": "beam.place", "set_beam_tilt": "setting.set", "get_beam_tilt": "setting.read"}


def asyncroscopy(space=True, devices=("Twin",), declared=None, keeps_axes=True):
    server = FastMCP("asyncroscopy")
    state = {"defocus": 0.0, "stage": [1e-6, 2e-6, 3e-6, 10.0, 0.0], "imsize": 512, "dwell_time": 1e-6, "fov": 2e-7, "tilt": [0.0, 0.0],
             "did": [], "stuck": False, "hold": False, "slow": 0.0}
    names = []

    def offer(device, command, work, doc=""):
        names.append((device, command))
        server.tool(work, name=f"{device}_{command}", description=doc or command)

    def setter(key):
        def work(value: float):
            state["did"].append(key)
            time.sleep(state["slow"])
            if state["hold"]:
                return ToolResult(structured_content={"status": "approval_required", "request_id": "r1", "expires_at": "noon"}, is_error=True)
            if value > 1e4:
                raise ValueError("the coil would melt")
            state[key] = state[key] if state["stuck"] else value

        return work

    def move(position: list[float]):
        state["did"].append("stage")
        state["stage"] = [old if math.isnan(new) else new for old, new in zip(state["stage"], position)]

    def place(position: list[float]):
        state["did"].append("beam")

    def region(region: list[float]):
        state["did"].append("region")

    def tilt(tilt: list[float]):
        state["tilt"] = tilt

    def acquire(detector_list: list[str]) -> str:
        state["did"].append("scan")
        return "image_1.h5"

    for device in devices:
        offer(device, "set_defocus", setter("defocus"))
        offer(device, "get_defocus", lambda: state["defocus"])
        offer(device, "set_fov", setter("fov"))
        offer(device, "get_fov", lambda: state["fov"])
        offer(device, "move_stage", move, "Move the stage. NaN on an axis leaves it where it is." if keeps_axes else "Move the stage.")
        offer(device, "get_stage", lambda: state["stage"])
        offer(device, "place_beam", place)
        offer(device, "acquire_scanned_image", acquire)
        offer(device, "set_beam_tilt", tilt, "Set the tilt, in this backend's units.")
        offer(device, "get_beam_tilt", lambda: state["tilt"], "Read the tilt, in this backend's units.")
    for key in ("imsize", "dwell_time"):
        offer("SCAN", f"set_{key}", setter(key))
        offer("SCAN", f"get_{key}", lambda key=key: state[key])
    offer("SCAN", "set_scan_region", region)

    if space:
        @server.tool
        def action_space() -> dict:
            actions = []
            for device, command in names:
                unit = (declared or {}).get(command)
                actions.append({"tool": f"{device}_{command}", "device": device, "command": command, "role": command_roles[command],
                                "args": [{"name": "value", **({"units": unit} if unit else {})}], "returns": {"units": unit} if unit else None})
            return {"actions": actions}

        @server.tool
        def endpoint_info() -> dict:
            return {"simulated": True, "urls": {"tiled": "http://127.0.0.1:1"}}

    server.state = state
    return server


@pytest.fixture
def reach(monkeypatch):
    opened = []

    def tiled(scope, path, kind=""):
        facts = {"pixel_size_m": 2e-9}
        array = {"structure_family": "array", "metadata": facts, "structure": {"shape": [64, 64], "data_type": {"endianness": "little", "kind": "u", "itemsize": 2}}}
        if path.startswith("array/full"):
            return counts.tobytes()
        if path.endswith("image/HAADF"):
            return json.dumps({"data": {"attributes": array}}).encode()
        return json.dumps({"data": {"attributes": {"structure_family": "container", "metadata": {"primary_array": "image/HAADF"}}}}).encode()

    monkeypatch.setattr(McpScope, "_tiled", tiled)

    def open_scope(server, **more):
        opened.append(McpScope(server, **more))
        return opened[-1]

    yield open_scope
    for scope in opened:
        scope.close()


def workflow(nodes, **more):
    order = ["start", *nodes, "end"]
    return Workflow({"name": "small", "description": "A small test workflow.", "nodes": nodes, "edges": [list(pair) for pair in zip(order, order[1:])], "outputs": {}, **more})


@pytest.mark.parametrize("space, keeps_axes", [(True, True), (True, False), (False, True), (False, False)])
def test_stage_tilts_are_radians_here_and_degrees_there(reach, space, keeps_axes):
    server = asyncroscopy(space, keeps_axes=keeps_axes)
    scope = reach(server)
    scope.act("stage.move", x_m=5e-6, a_rad=math.radians(-20))
    assert server.state["stage"] == pytest.approx([5e-6, 2e-6, 3e-6, -20.0, 0.0])
    assert scope.read("stage.move") == pytest.approx({"x_m": 5e-6, "y_m": 2e-6, "z_m": 3e-6, "a_rad": math.radians(-20), "b_rad": 0.0})
    assert scope.device == "Twin"


def test_declared_units_are_converted_and_unknown_ones_refused(reach):
    server = asyncroscopy(declared={"set_defocus": "nm", "get_defocus": "nm", "set_beam_tilt": "unitless", "get_beam_tilt": "unitless", "set_fov": "deg"})
    scope = reach(server)
    scope.act("optics.focus", defocus_m=-2e-6)
    assert server.state["defocus"] == pytest.approx(-2000)
    assert scope.read("optics.focus")["defocus_m"] == pytest.approx(-2e-6)
    missing = scope.info()["missing"]
    assert "unitless" in missing["optics.beam_tilt"] and "deg" in missing["optics.fov"]


def test_a_tilt_without_a_known_unit_is_not_offered(reach):
    assert "unknown unit" in reach(asyncroscopy(space=False)).info()["missing"]["optics.beam_tilt"]


def test_two_microscopes_need_a_choice(reach):
    with pytest.raises(ScopeError, match="Left, Right; choose one with device="):
        reach(asyncroscopy(devices=("Left", "Right")))
    assert reach(asyncroscopy(devices=("Left", "Right")), device="Right").commands["move_stage"] == "Right_move_stage"
    with pytest.raises(ScopeError, match="no microscope called Middle; it has Left, Right"):
        reach(asyncroscopy(devices=("Left", "Right")), device="Middle")


def test_a_scan_gives_raw_counts(reach):
    server = asyncroscopy()
    got = reach(server).act("acquire.scan", size=64, dwell_s=2e-6, fov_m=1.28e-7)
    assert np.array_equal(got["image"], counts) and got["image"].dtype == np.uint16
    assert (got["pixel_m"], got["key"]) == (2e-9, "image_1.h5")
    assert (server.state["imsize"], server.state["dwell_time"], server.state["fov"]) == (64, 2e-6, 1.28e-7)


def test_a_setting_that_does_not_take_stops_the_scan(reach):
    server = asyncroscopy()
    scope = reach(server)
    server.state["stuck"] = True
    with pytest.raises(ScopeError, match="asked for imsize 64, but the microscope reports 512; nothing was acquired"):
        scope.act("acquire.scan", size=64)
    assert "scan" not in server.state["did"]


def test_an_image_of_another_size_is_refused(reach):
    with pytest.raises(ScopeError, match="asked for 128 x 128 pixels, but image_1.h5 has 64 x 64"):
        reach(asyncroscopy()).act("acquire.scan", size=128)


def test_without_an_address_for_the_counts_there_is_no_scan(reach):
    assert "preview picture" in reach(asyncroscopy(space=False)).info()["missing"]["acquire.scan"]


def test_a_workflow_is_refused_before_anything_moves(reach):
    server = asyncroscopy()
    scope = reach(server)
    with pytest.raises(ScopeError, match="nothing for acquire.image"):
        workflow({"go": {"act": "stage.move", "with": {"x_m": 0}}, "shot": {"act": "acquire.image"}}).run(scope)
    with pytest.raises(ScopeError, match="can set but not read beam.place"):
        workflow({"go": {"act": "stage.move", "with": {"x_m": 0}}, "where": {"read": "beam.place"}}).run(scope)
    with pytest.raises(ScopeError, match="can set but not read beam.place"):
        workflow({"go": {"act": "stage.move", "with": {"x_m": 0}}}, restore=["beam.place"]).run(scope)
    with pytest.raises(MissingRole):
        scope.act("optics.intensity", intensity=0.5)
    assert server.state["did"] == []


def test_a_held_call_is_reported_and_sent_once(reach):
    server = asyncroscopy()
    scope = reach(server)
    server.state["hold"] = True
    with pytest.raises(ScopeError, match="held until a person approves it .request r1, open until noon"):
        scope.act("optics.focus", defocus_m=1e-6)
    assert server.state["did"] == ["defocus"] and server.state["defocus"] == 0.0


def test_the_servers_own_words_come_back(reach):
    server = asyncroscopy(declared={"set_defocus": "pm"})
    with pytest.raises(ScopeError, match="the coil would melt"):
        reach(server).act("optics.focus", defocus_m=1e-6)


def test_a_late_answer_is_not_asked_for_again(reach):
    server = asyncroscopy()
    scope = reach(server)
    scope.link.timeout, server.state["slow"] = 0.3, 1.0
    with pytest.raises(ScopeError, match="no answer within 0.3 s; it may still have happened"):
        scope.act("optics.focus", defocus_m=1e-6)
    scope.link.timeout, server.state["slow"] = 10, 0.0
    assert scope.read("stage.move")["x_m"] == 1e-6
    assert server.state["did"] == ["defocus"]


def test_a_closed_scope_says_so(reach):
    scope = reach(asyncroscopy())
    scope.close()
    scope.close()
    with pytest.raises(ScopeError, match="is closed"):
        scope.read("optics.focus")


def edmore():
    server = FastMCP("edmore")
    state = {"spot_size": 3, "intensity": 0.457, "defocus_nm": 0.0, "stage": {"x_um": 1.0, "y_um": 2.0, "z_um": 0.0, "alpha_deg": 0.0},
             "beam_shift_nm": [5.0, 5.0], "beam_tilt_mrad": [0.0, 0.0], "image_shift_nm": [0.0, 0.0], "beam_blanked": False,
             "magnification": {"nominal": 98000.0}, "apertures": {"C2": {"position_um": [12.0, -5.0]}}}
    size_given = {}

    @server.tool
    def microscope_status() -> dict:
        return state

    @server.tool
    def set_optics(intensity: float = None, defocus_nm: float = None, spot_size: int = None):
        state.update({k: v for k, v in (("intensity", intensity), ("defocus_nm", defocus_nm), ("spot_size", spot_size)) if v is not None})

    @server.tool
    def list_magnifications() -> list:
        return [{"nominal": 50000.0}, {"nominal": 98000.0}, {"nominal": 150000.0}]

    @server.tool
    def set_magnification(nominal: float):
        state["magnification"] = {"nominal": nominal}

    @server.tool
    def set_deflector(name: str, x: float, y: float, relative: bool = True):
        shown = next(key for key in state if key.startswith(name))
        state[shown] = [old * relative + new for old, new in zip(state[shown], (x, y))]

    @server.tool
    def aperture(name: str, action: str, dx_um: float = 0, dy_um: float = 0):
        x, y = state["apertures"]["C2"]["position_um"]
        state["apertures"]["C2"]["position_um"] = [x + dx_um, y + dy_um]

    @server.tool
    def move_stage(x_um: float = None, y_um: float = None, z_um: float = None, alpha_deg: float = None, relative: bool = True):
        for name, value in (("x_um", x_um), ("y_um", y_um), ("z_um", z_um), ("alpha_deg", alpha_deg)):
            if value is not None:
                state["stage"][name] = state["stage"][name] * relative + value

    @server.tool
    def beam_control(beam_on: bool):
        state["beam_blanked"] = not beam_on

    @server.tool
    def stem_mode(stem: bool = True, scan_field_nm: float = None):
        state.update(stem=stem, spot_size=7, intensity=0.479, field=scan_field_nm)

    @server.tool
    def acquire_image(size: int, exposure_s: float, save_tiff: str):
        tifffile.imwrite(save_tiff, np.full((size_given.get("size", size),) * 2, 70000, np.int32))
        return ToolResult(content=json.dumps({"pixel_size_nm": 1.25}))

    server.state, server.camera = state, size_given
    return server


def test_edmores_own_tools_are_absolute_and_si_here(reach, monkeypatch):
    monkeypatch.setattr("workflow_server.mcp_scope.is_loopback", lambda host: True)
    server = edmore()
    scope = reach(server)
    wanted = {"optics.focus": {"defocus_m": -1.5e-6}, "optics.beam_shift": {"x_m": 2e-8, "y_m": -1e-8}, "optics.image_shift": {"x_m": 3e-8, "y_m": 0.0},
              "optics.beam_tilt": {"x_rad": 0.002, "y_rad": -0.001}, "aperture.c2": {"x_m": 1e-6, "y_m": 2e-6}, "optics.intensity": {"intensity": 0.6},
              "beam.blank": {"blanked": True}}
    for role, values in wanted.items():
        for _ in range(2):
            scope.act(role, **values)
        assert scope.read(role) == pytest.approx(values), role
    scope.act("optics.magnification", magnification=1.2e5)
    assert scope.read("optics.magnification") == {"magnification": 98000.0}
    scope.act("stage.move", a_rad=0.1)
    assert scope.read("stage.move") == pytest.approx({"x_m": 1e-6, "y_m": 2e-6, "z_m": 0.0, "a_rad": 0.1, "b_rad": None})
    with pytest.raises(ScopeError, match="no beta tilt"):
        scope.act("stage.move", b_rad=0.1)
    got = scope.act("acquire.image", size=64)
    assert got["image"].max() == 70000 and got["pixel_m"] == pytest.approx(1.25e-9)
    server.camera["size"] = 128
    with pytest.raises(ScopeError, match="asked for 64 x 64 pixels, but the camera gave 128 x 128"):
        scope.act("acquire.image", size=64)


def test_a_visit_to_stem_is_undone(reach):
    server = edmore()
    scope = reach(server)
    scope.act("optics.fov", fov_m=2e-7)
    assert server.state["stem"] and server.state["field"] == pytest.approx(200)
    scope.finish()
    assert (server.state["stem"], server.state["spot_size"], server.state["intensity"]) == (False, 3, 0.457)
    assert "acquire.image" in scope.info()["missing"]


live = os.environ.get("WORKFLOW_SERVER_TEST_MCP", "")


@pytest.fixture
def real():
    if not live:
        pytest.skip("set WORKFLOW_SERVER_TEST_MCP to the address of a simulated asyncroscopy MCP server")
    scope = McpScope(live)
    if scope.simulated is not True:
        scope.close()
        pytest.skip("WORKFLOW_SERVER_TEST_MCP is not a simulator")
    yield scope
    scope.close()


@pytest.mark.asyncroscopy
def test_live_roles_read_back(real):
    real.act("optics.focus", defocus_m=-1.5e-7)
    assert real.read("optics.focus")["defocus_m"] == pytest.approx(-1.5e-7)
    real.act("optics.focus", defocus_m=0.0)
    real.act("stage.move", x_m=1e-7, y_m=-2e-7, a_rad=0.1)
    real.act("stage.move", x_m=0.0)
    at = real.read("stage.move")
    assert at["a_rad"] == pytest.approx(0.1, abs=2e-3) and at["y_m"] == pytest.approx(-2e-7, abs=1e-9) and at["x_m"] == pytest.approx(0, abs=1e-9)
    real.act("stage.move", y_m=0.0, a_rad=0.0)
    real.act("beam.place", x=0.25, y=0.75)
    assert real.read("beam.place") == pytest.approx({"x": 0.25, "y": 0.75})
    real.act("beam.blank", blanked=True)
    assert real.read("beam.blank") == {"blanked": True}
    with pytest.raises(ScopeError, match="blanked"):
        real.act("acquire.scan", size=64)
    real.act("beam.blank", blanked=False)
    assert real.read("beam.blank") == {"blanked": False}


@pytest.mark.asyncroscopy
def test_live_data_are_raw_counts(real):
    got = real.act("acquire.scan", size=128, dwell_s=2e-6, fov_m=2.56e-7)
    assert got["image"].shape == (128, 128) and got["image"].dtype.kind in "ui" and got["pixel_m"] == pytest.approx(2e-9)
    longer = real.act("acquire.scan", size=128, dwell_s=8e-6, fov_m=2.56e-7, detector="haadf")
    assert longer["image"].mean() > 2 * got["image"].mean() and longer["key"] != got["key"]
    one = real.act("acquire.spectrum", exposure_s=1.0)
    ten = real.act("acquire.spectrum", exposure_s=10.0)
    assert ten["counts"].ndim == 1 and ten["channel_ev"] > 0 and ten["counts"].sum() > 5 * one["counts"].sum()
    with pytest.raises(ScopeError, match="cannot set the exposure of the detector eels"):
        real.act("acquire.spectrum", detector="eels")


@pytest.mark.asyncroscopy
def test_live_server_holds_what_a_person_must_approve(real):
    if "DATA_reconcile" not in real.offered:
        pytest.skip("this server has no DATA_reconcile")
    with pytest.raises(ScopeError, match="held until a person approves it"):
        real.call("DATA_reconcile", acts=True)


@pytest.mark.asyncroscopy
def test_live_workflow_runs_end_to_end(real):
    before = real.read("optics.focus")["defocus_m"]
    record = workflow({"aim": {"act": "stage.move", "with": {"x_m": 5e-8, "a_rad": 0.05}}, "focus": {"act": "optics.focus", "with": {"defocus_m": 1e-8}},
                    "shot": {"act": "acquire.scan", "with": {"size": 128, "fov_m": 2e-7}}, "sharp": {"step": "contrast", "with": {"image": "{shot.image}"}},
                    "park": {"act": "beam.place", "with": {"x": 0.5, "y": 0.5}}, "look": {"act": "acquire.spectrum", "with": {"exposure_s": 0.5}}},
                   outputs={"contrast": "{sharp.contrast}", "pixel_m": "{shot.pixel_m}", "key": "{look.key}"}, restore=["stage.move", "optics.focus"]).run(real)
    assert record["status"] == "done", record["error"]
    assert record["outputs"]["contrast"] > 0 and record["outputs"]["pixel_m"] == pytest.approx(2e-7 / 128) and record["outputs"]["key"]
    assert real.read("optics.focus")["defocus_m"] == pytest.approx(before)


edmore_live = os.environ.get("WORKFLOW_SERVER_TEST_EDMORE", "")


@pytest.fixture
def pair():
    if not edmore_live:
        pytest.skip("set WORKFLOW_SERVER_TEST_EDMORE to EDMORE's MCP address, a comma, and its twin's host:port")
    url, address = edmore_live.split(",")
    through, direct = McpScope(url), connect("direct", address)
    yield through, direct
    through.close()
    direct.close()


@pytest.mark.twin
def test_edmore_live_roles_match_the_direct_readings(pair):
    through, direct = pair
    wanted = [("optics.focus", {"defocus_m": -8e-7}, 2e-10), ("optics.magnification", {"magnification": 50000.0}, 1), ("optics.intensity", {"intensity": 0.52}, 1e-4),
              ("optics.beam_tilt", {"x_rad": 0.002, "y_rad": -0.001}, 1e-6), ("optics.beam_shift", {"x_m": 3e-8, "y_m": -2e-8}, 1e-10),
              ("optics.image_shift", {"x_m": 4e-8, "y_m": 1e-8}, 1e-10), ("aperture.c2", {"x_m": 1e-6, "y_m": -2e-6}, 5e-8), ("beam.blank", {"blanked": True}, 0)]
    for role, values, near in wanted:
        before = direct.read(role)
        for _ in range(2):
            through.act(role, **values)
        assert direct.read(role) == pytest.approx(values, abs=near), role
        assert through.read(role) == pytest.approx(values, abs=max(near, 1e-9 if "aperture" in role else near)), role
        direct.act(role, **before)
    for axes in ({"x_m": 5e-7}, {"y_m": -4e-7}, {"a_rad": 0.1}, {"z_m": 2e-6}, {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0, "a_rad": 0.0}):
        before = direct.read("stage.move")
        through.act("stage.move", **axes)
        at = direct.read("stage.move")
        assert at == pytest.approx({**before, **axes}, abs=1e-7 if "a_rad" not in axes else 2e-3), axes
        assert through.read("stage.move") == pytest.approx(at, abs=1e-8)


@pytest.mark.twin
def test_edmore_live_stem_visit_is_undone(pair):
    through, direct = pair
    optics = direct.m.optics
    direct.act("optics.intensity", intensity=0.46)
    spot = int(optics.spot_size_index)
    through.act("optics.fov", fov_m=3e-7)
    through.act("beam.place", x=0.25, y=0.75)
    assert direct.read("optics.fov")["fov_m"] == pytest.approx(3e-7) and direct.read("beam.place") == pytest.approx({"x": 0.25, "y": 0.75})
    with pytest.raises(ScopeError, match="STEM mode"):
        through.act("acquire.image")
    through.finish()
    assert direct.read("optics.intensity")["intensity"] == pytest.approx(0.46) and int(optics.spot_size_index) == spot


@pytest.mark.twin
def test_edmore_live_one_workflow_gives_the_same_on_both(pair):
    small = workflow({"mag": {"act": "optics.magnification", "with": {"magnification": 100000}}, "tilt": {"act": "stage.move", "with": {"a_rad": 0.05}},
                   "where": {"read": "stage.move"}, "focus": {"act": "optics.focus", "with": {"defocus_m": -1e-6}},
                   "shot": {"act": "acquire.image", "with": {"size": 512, "exposure_s": 0.3}}, "sharp": {"step": "contrast", "with": {"image": "{shot.image}"}}},
                  outputs={"a_rad": "{where.a_rad}", "pixel_m": "{shot.pixel_m}", "mean": "{sharp.mean}", "std": "{sharp.std}"},
                  restore=["stage.move", "optics.focus", "optics.magnification"])
    records = [small.run(scope) for scope in pair]
    assert [record["status"] for record in records] == ["done", "done"], [record["error"] for record in records]
    through, direct = (record["outputs"] for record in records)
    print(through, direct)
    assert records[0]["hash"] == records[1]["hash"]
    assert through["pixel_m"] == pytest.approx(direct["pixel_m"], rel=1e-6) and through["a_rad"] == pytest.approx(direct["a_rad"], abs=1e-3)
    assert through["mean"] == pytest.approx(direct["mean"], rel=0.05) and through["std"] == pytest.approx(direct["std"], rel=0.2)


@pytest.mark.asyncroscopy
def test_two_runs_take_turns_on_one_microscope():
    address = os.environ.get("WORKFLOW_SERVER_TEST_MCP")
    if not address:
        pytest.skip("WORKFLOW_SERVER_TEST_MCP is not set")
    first, second = McpScope(address), McpScope(address)
    before = second.read("optics.focus")["defocus_m"]
    try:
        first.begin(uuid.uuid4().hex, "first")
        with pytest.raises(ScopeError, match="busy|turn"):
            second.act("optics.focus", defocus_m=before + 1e-7)
        second.link.longest_wait_s = 0
        with pytest.raises(ScopeError, match="another run still has the microscope.*workflow first"):
            second.begin(uuid.uuid4().hex, "second")
        second.finish()
        first.act("optics.focus", defocus_m=before + 1e-7)
        first.act("optics.focus", defocus_m=before)
        first.finish()
        second.begin(uuid.uuid4().hex, "second")
        second.act("optics.focus", defocus_m=before)
        second.finish()
        assert first.call("turn_status")["holder"] is None
    finally:
        first.close()
        second.close()


def test_particle_twin_native_scan(monkeypatch):
    from workflow_server.particle_mcp import TwinScan, ScanTrial

    server = asyncroscopy(devices=("DigitalTwinParticles",))
    discover = TwinScan._find_tools

    def native_only(scope):
        discover(scope)
        for command in ("set_imsize", "get_imsize", "set_scan_region"):
            scope.commands.pop(command)

    monkeypatch.setattr(TwinScan, "_find_tools", native_only)
    monkeypatch.setattr(TwinScan, "_saved", lambda scope, key: (counts, {"detector": "HAADF"}))
    scope = TwinScan(server)
    try:
        scan = scope.acts["acquire.scan"]
        result = scan(size=64, dwell_s=1e-6, fov_m=2e-7, detector="haadf")
        assert result["pixel_m"] == pytest.approx(2e-7 / 64)
        assert server.state["did"] == ["scan"]
        with pytest.raises(ScopeError, match="settings changed"):
            scan(size=64, dwell_s=1e-6, fov_m=1e-6, detector="haadf")
        assert server.state["did"] == ["scan"]
        with pytest.raises(ScopeError, match="dimensions"):
            scan(size=512, dwell_s=1e-6, fov_m=2e-7, detector="haadf")
        trial = ScanTrial("find_particles", (1,), positions=[])
        trial.runs.append(dict(seed=1, initial={}, error=""))
        assert trial.executed and not trial.passed
    finally:
        scope.close()
