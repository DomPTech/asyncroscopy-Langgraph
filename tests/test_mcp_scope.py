import json
import math
import os
import time

import numpy as np
import pytest
import tifffile
from fastmcp import FastMCP
from fastmcp.tools import Tool, ToolResult

from workflow_server.core.roles import MissingRole, ScopeError
from workflow_server.core.scope import connect
from workflow_server.graph.graph import Workflow
from workflow_server.graph.tools import cards
from workflow_server.microscopes.call_mcp_server import Link
from workflow_server.microscopes.edmore_scope import EdmoreScope, open_scope
from workflow_server.microscopes.mcp_scope import McpScope
from workflow_server.microscopes.tiled_data import TiledData

counts = np.arange(64 * 64, dtype="<u2").reshape(64, 64)
command_roles = {
    "set_defocus": "optics.focus",
    "get_defocus": "setting.read",
    "move_stage": "stage.move",
    "get_stage": "stage.read",
    "set_imsize": "setting.set",
    "get_imsize": "setting.read",
    "set_dwell_time": "setting.set",
    "get_dwell_time": "setting.read",
    "set_scan_region": "setting.set",
    "set_fov": "optics.fov",
    "get_fov": "setting.read",
    "acquire_scanned_image": "acquire.image",
    "place_beam": "beam.place",
    "set_beam_tilt": "setting.set",
    "get_beam_tilt": "setting.read",
}


def asyncroscopy(space=True, devices=("Twin",), declared=None, keeps_axes=True, unsupported=()):
    """A fake asyncroscopy MCP server; with space, it describes its tools in action_space."""
    server = FastMCP("asyncroscopy")
    state = {
        "defocus": 0.0,
        "stage": [1e-6, 2e-6, 3e-6, 10.0, 0.0],
        "imsize": 512,
        "dwell_time": 1e-6,
        "fov": 2e-7,
        "tilt": [0.0, 0.0],
        "did": [],
        "stuck": False,
        "hold": False,
        "slow": 0.0,
    }
    names = []

    def offer(device, command, work, doc=""):
        names.append((device, command))
        server.tool(work, name=f"{device}_{command}", description=doc or command)

    def setter(key):
        def work(value: float):
            state["did"].append(key)
            time.sleep(state["slow"])
            if state["hold"]:
                return ToolResult(
                    structured_content={
                        "status": "approval_required",
                        "request_id": "r1",
                        "expires_at": "noon",
                    },
                    is_error=True,
                )
            if value > 1e4:
                raise ValueError("the coil would melt")
            state[key] = state[key] if state["stuck"] else value

        return work

    def move(position: list[float]):
        state["did"].append("stage")
        state["stage"] = [old if math.isnan(new) else new for old, new in zip(state["stage"], position)]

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
        keeps = "Move the stage. NaN on an axis leaves it where it is."
        offer(device, "move_stage", move, keeps if keeps_axes else "Move the stage.")
        offer(device, "get_stage", lambda: state["stage"])
        offer(device, "place_beam", lambda position: state["did"].append("beam"))
        offer(device, "acquire_scanned_image", acquire)
        offer(device, "set_beam_tilt", tilt, "Set the tilt, in this backend's units.")
        offer(device, "get_beam_tilt", lambda: state["tilt"], "Read the tilt, in this backend's units.")
    for key in ("imsize", "dwell_time"):
        offer("SCAN", f"set_{key}", setter(key))
        offer("SCAN", f"get_{key}", lambda key=key: state[key])
    offer("SCAN", "set_scan_region", lambda region: state["did"].append("region"))

    if space:

        @server.tool
        def action_space() -> dict:
            actions = []
            for device, command in names:
                unit = (declared or {}).get(command)
                actions.append(
                    {
                        "tool": f"{device}_{command}",
                        "device": device,
                        "command": command,
                        "role": command_roles[command],
                        "unsupported": command in unsupported,
                        "args": [{"name": "value", **({"units": unit} if unit else {})}],
                        "returns": {"units": unit} if unit else None,
                    }
                )
            return {"actions": actions}

        @server.tool
        def endpoint_info() -> dict:
            return {"simulated": True, "urls": {"tiled": "http://127.0.0.1:1"}}

    server.state = state
    return server


@pytest.fixture
def reach(monkeypatch):
    opened = []

    def fetch(data, path, kind):
        array = {
            "structure_family": "array",
            "metadata": {"pixel_size_m": 2e-9},
            "structure": {
                "shape": [64, 64],
                "data_type": {"endianness": "little", "kind": "u", "itemsize": 2},
            },
        }
        if path.startswith("array/full"):
            return counts.tobytes()
        if path.endswith("image/HAADF"):
            return json.dumps({"data": {"attributes": array}}).encode()
        container = {"structure_family": "container", "metadata": {"primary_array": "image/HAADF"}}
        return json.dumps({"data": {"attributes": container}}).encode()

    monkeypatch.setattr(TiledData, "fetch", fetch)

    def start(server, kind=McpScope, **more):
        opened.append(kind(server, **more))
        return opened[-1]

    yield start
    for scope in opened:
        scope.close()


def workflow(nodes, **more):
    order = ["start", *nodes, "end"]
    return Workflow(
        {
            "name": "small",
            "description": "A small test workflow.",
            "nodes": nodes,
            "edges": [list(pair) for pair in zip(order, order[1:])],
            "outputs": {},
            **more,
        }
    )


@pytest.mark.parametrize(
    "space, focus_raw, tilt_missing",
    [(True, -2000, "unitless"), (False, -2e-6, "unknown unit")],
    ids=["action_space", "names_only"],
)
def test_roles_reach_their_commands_in_si_units(reach, space, focus_raw, tilt_missing):
    declared = {
        "set_defocus": "nm",
        "get_defocus": "nm",
        "set_beam_tilt": "unitless",
        "get_beam_tilt": "unitless",
    }
    server = asyncroscopy(space, declared=declared, keeps_axes=space, unsupported=("set_fov",))
    scope = reach(server)
    assert scope.device == "Twin"
    scope.act("stage.move", x_m=5e-6, a_rad=math.radians(-20))
    assert server.state["stage"] == pytest.approx([5e-6, 2e-6, 3e-6, -20.0, 0.0])
    assert scope.read("stage.move") == pytest.approx(
        {"x_m": 5e-6, "y_m": 2e-6, "z_m": 3e-6, "a_rad": math.radians(-20), "b_rad": 0.0}
    )
    scope.act("optics.focus", defocus_m=-2e-6)
    assert server.state["defocus"] == pytest.approx(focus_raw)
    assert scope.read("optics.focus")["defocus_m"] == pytest.approx(-2e-6)
    assert tilt_missing in scope.info()["missing"]["optics.beam_tilt"]
    # a tool the server marks unsupported is not used
    assert ("optics.fov" in scope.available()) is not space


def two_microscopes():
    """Two microscopes, a scan for each and one camera, as pycroscopy/asyncroscopy#197 serves them: tools of one
    class get the same name on both devices, so only the metadata says which is which."""
    server = FastMCP("asyncroscopy")

    def offer(device, kind, command, name="", used_by=(), instrument_type=None):
        work = {
            "get_parameters": lambda: {
                "scan": {"imsize": 512},
                "camera": {"imsize": 512, "exposure_time": 0.1},
            },
            "acquire_camera_image": lambda: "camera_1.h5",
        }.get(command, lambda value: None)
        meta = {
            "device": device,
            "device_class": kind,
            "instrument_type": instrument_type,
            "command": command,
            "used_by": list(used_by),
        }
        server.add_tool(
            Tool.from_function(work, name=name or f"{kind}_{command}", meta={"asyncroscopy": meta})
        )

    for device, kind in (("lab/twin/1", "DigitalTwin"), ("lab/spectra/1", "ThermoMicroscope")):
        for command in ("set_defocus", "acquire_camera_image", "get_parameters"):
            offer(device, kind, command, instrument_type="STEM")
    for which in ("twin", "spectra"):
        offer(f"lab/scan/{which}", "SCAN", "set_imsize", f"SCAN_scan_{which}_set_imsize", [f"lab/{which}/1"])
    for command in ("set_imsize", "set_exposure_time"):
        offer("lab/camera/1", "CAMERA", command, used_by=["lab/twin/1", "lab/spectra/1"])
    return server


def test_the_microscope_is_found_or_must_be_chosen(reach):
    with pytest.raises(ScopeError, match="Left, Right; choose one with device="):
        reach(asyncroscopy(devices=("Left", "Right")))
    chosen = reach(asyncroscopy(devices=("Left", "Right")), device="Right")
    assert chosen.commands["move_stage"] == "Right_move_stage"
    with pytest.raises(ScopeError, match="no microscope called Middle; it has Left, Right"):
        reach(asyncroscopy(devices=("Left", "Right")), device="Middle")

    server = two_microscopes()
    with pytest.raises(ScopeError, match="more than one device here could be the microscope"):
        reach(server)
    scope = reach(server, device="ThermoMicroscope")
    assert scope.device == "lab/spectra/1"
    assert scope.commands["set_imsize"] == "SCAN_scan_spectra_set_imsize"
    assert scope.camera == {
        "set_imsize": "CAMERA_set_imsize",
        "set_exposure_time": "CAMERA_set_exposure_time",
    }


def test_a_scan_gives_raw_counts(reach):
    server = asyncroscopy()
    got = reach(server).act("acquire.scan", size=64, dwell_s=2e-6, fov_m=1.28e-7)
    assert np.array_equal(got["image"], counts) and got["image"].dtype == np.uint16
    assert (got["pixel_m"], got["key"]) == (2e-9, "image_1.h5")
    assert (server.state["imsize"], server.state["dwell_time"], server.state["fov"]) == (64, 2e-6, 1.28e-7)


def test_a_scan_that_does_not_match_the_request_is_refused(reach):
    server = asyncroscopy()
    scope = reach(server)
    with pytest.raises(ScopeError, match="asked for 128 x 128 pixels, but image_1.h5 has 64 x 64"):
        scope.act("acquire.scan", size=128)
    server.state["did"].clear()
    server.state["stuck"] = True
    with pytest.raises(
        ScopeError, match="asked for imsize 64, but the microscope reports 128; nothing was acquired"
    ):
        scope.act("acquire.scan", size=64)
    assert "scan" not in server.state["did"]


def test_a_workflow_is_refused_before_anything_moves(reach):
    server = asyncroscopy()
    scope = reach(server)
    go = {"act": "stage.move", "with": {"x_m": 0}}
    with pytest.raises(ScopeError, match="nothing for acquire.image"):
        workflow({"go": go, "shot": {"act": "acquire.image"}}).run(scope)
    with pytest.raises(ScopeError, match="can set but not read beam.place"):
        workflow({"go": go, "where": {"read": "beam.place"}}).run(scope)
    with pytest.raises(MissingRole):
        scope.act("optics.intensity", intensity=0.5)
    assert server.state["did"] == []


def test_server_failures_come_back_as_scope_errors(reach):
    server = asyncroscopy(declared={"set_defocus": "pm"})
    scope = reach(server)
    with pytest.raises(ScopeError, match="the coil would melt"):
        scope.act("optics.focus", defocus_m=1e-6)
    server.state["did"].clear()
    server.state["hold"] = True
    with pytest.raises(ScopeError, match="held until a person approves it .request r1, open until noon"):
        scope.act("optics.focus", defocus_m=1e-9)
    assert server.state["did"] == ["defocus"] and server.state["defocus"] == 0.0
    server.state["hold"] = False
    scope.link.timeout, server.state["slow"] = 0.3, 1.0
    with pytest.raises(ScopeError, match="no answer within 0.3 s; it may still have happened"):
        scope.act("optics.focus", defocus_m=1e-9)
    scope.link.timeout, server.state["slow"] = 10, 0.0
    assert scope.read("stage.move")["x_m"] == 1e-6
    assert server.state["did"] == ["defocus", "defocus"]  # a late answer is not asked for again
    scope.close()
    with pytest.raises(ScopeError, match="is closed"):
        scope.read("optics.focus")


@pytest.mark.parametrize(
    "facts, calibration",
    [
        (
            {"dispersion": 5.0, "dispersion_units": "eV/channel", "offset": -250.0, "energy_units": "eV"},
            (5.0, -250.0),
        ),
        ({"dispersion": 5.0, "start_energy": -250.0}, None),
    ],
    ids=["stated_ev", "no_units"],
)
def test_a_spectrum_is_calibrated_only_in_the_units_it_states(reach, monkeypatch, facts, calibration):
    server = asyncroscopy(devices=("AutoScriptMicroscope",))
    exposure = {"value": 1.0}

    @server.tool
    def EDS_set_eds_exposure_time(arg: float) -> None:
        exposure["value"] = arg

    @server.tool
    def EDS_get_eds_exposure_time() -> float:
        return exposure["value"]

    @server.tool
    def AutoScriptMicroscope_acquire_spectrum(detector_name: str) -> str:
        return "spectrum_1.h5"

    scope = reach(server)
    spectrum = np.arange(8, dtype="<u4")

    def fetch(data, path, kind):
        if path.startswith("array/full"):
            return spectrum.tobytes()
        node = {
            "structure_family": "array",
            "metadata": facts,
            "structure": {"shape": [8], "data_type": {"endianness": "little", "kind": "u", "itemsize": 4}},
        }
        return json.dumps({"data": {"attributes": node}}).encode()

    monkeypatch.setattr(TiledData, "fetch", fetch)
    if calibration is None:
        with pytest.raises(ScopeError, match="does not say its energy_dispersion_ev"):
            scope.act("acquire.spectrum", exposure_s=1.0)
        return
    got = scope.act("acquire.spectrum", exposure_s=1.0)
    assert (got["channel_ev"], got["offset_ev"]) == calibration and np.array_equal(got["counts"], spectrum)


def edmore():
    server = FastMCP("edmore")
    state = {
        "spot_size": 3,
        "intensity": 0.457,
        "defocus_nm": 0.0,
        "stage": {"x_um": 1.0, "y_um": 2.0, "z_um": 0.0, "alpha_deg": 0.0},
        "beam_shift_nm": [5.0, 5.0],
        "beam_tilt_mrad": [0.0, 0.0],
        "image_shift_nm": [0.0, 0.0],
        "beam_blanked": False,
        "magnification": {"nominal": 98000.0},
        "apertures": {"C2": {"position_um": [12.0, -5.0]}},
    }
    size_given = {}

    @server.tool
    def microscope_status() -> dict:
        return state

    @server.tool
    def set_optics(intensity: float = None, defocus_nm: float = None, spot_size: int = None):
        given = {"intensity": intensity, "defocus_nm": defocus_nm, "spot_size": spot_size}
        state.update({k: v for k, v in given.items() if v is not None})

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
    def move_stage(
        x_um: float = None,
        y_um: float = None,
        z_um: float = None,
        alpha_deg: float = None,
        relative: bool = True,
    ):
        for name, value in (("x_um", x_um), ("y_um", y_um), ("z_um", z_um), ("alpha_deg", alpha_deg)):
            if value is not None:
                state["stage"][name] = state["stage"][name] * relative + value

    @server.tool
    def beam_control(beam_on: bool):
        state["beam_blanked"] = not beam_on

    @server.tool
    def stem_mode(stem: bool = True, scan_field_nm: float = None):
        if stem != state.get("stem", False):
            state.update(spot_size=7, intensity=0.479)
        state.update(stem=stem, field=scan_field_nm)

    @server.tool
    def acquire_image(size: int, exposure_s: float, save_tiff: str):
        tifffile.imwrite(save_tiff, np.full((size_given.get("size", size),) * 2, 70000, np.int32))
        return ToolResult(content=json.dumps({"pixel_size_nm": 1.25}))

    server.state, server.camera = state, size_given
    return server


@pytest.mark.parametrize("make, kind", [(edmore, EdmoreScope), (asyncroscopy, McpScope)])
def test_each_server_gets_the_scope_that_fits_it(make, kind):
    link = Link(make())
    try:
        assert type(open_scope(link)) is kind
    finally:
        link.close()


def test_edmores_own_tools_are_absolute_and_si_here(reach, monkeypatch):
    monkeypatch.setattr("workflow_server.microscopes.mcp_scope.is_loopback", lambda host: True)
    server = edmore()
    scope = reach(server, EdmoreScope)
    wanted = {
        "optics.focus": {"defocus_m": -1.5e-6},
        "optics.beam_shift": {"x_m": 2e-8, "y_m": -1e-8},
        "optics.image_shift": {"x_m": 3e-8, "y_m": 0.0},
        "optics.beam_tilt": {"x_rad": 0.002, "y_rad": -0.001},
        "aperture.c2": {"x_m": 1e-6, "y_m": 2e-6},
        "optics.intensity": {"intensity": 0.6},
        "beam.blank": {"blanked": True},
    }
    for role, values in wanted.items():
        for _ in range(2):
            scope.act(role, **values)
        assert scope.read(role) == pytest.approx(values), role
    scope.act("optics.magnification", magnification=1.2e5)
    assert scope.read("optics.magnification") == {"magnification": 98000.0}
    scope.act("stage.move", a_rad=0.1)
    assert scope.read("stage.move") == pytest.approx(
        {"x_m": 1e-6, "y_m": 2e-6, "z_m": 0.0, "a_rad": 0.1, "b_rad": None}
    )
    with pytest.raises(ScopeError, match="no beta tilt"):
        scope.act("stage.move", b_rad=0.1)
    got = scope.act("acquire.image", size=64)
    assert got["image"].max() == 70000 and got["pixel_m"] == pytest.approx(1.25e-9)
    server.camera["size"] = 128
    with pytest.raises(ScopeError, match="asked for 64 x 64 pixels, but the camera gave 128 x 128"):
        scope.act("acquire.image", size=64)


def test_edmore_changes_between_tem_and_stem_and_undoes_the_visit(reach, monkeypatch):
    monkeypatch.setattr("workflow_server.microscopes.mcp_scope.is_loopback", lambda host: True)
    server = edmore()
    scope = reach(server, EdmoreScope)
    scope.act("optics.intensity", intensity=0.6)
    scope.act("optics.fov", fov_m=2e-7)
    assert server.state["stem"] and server.state["field"] == pytest.approx(200)
    scope.act("optics.intensity", intensity=0.3)
    scope.act("acquire.image", size=64)
    assert (server.state["stem"], server.state["intensity"]) == (False, 0.6)
    scope.act("optics.fov", fov_m=2e-7)
    assert (server.state["stem"], server.state["intensity"]) == (True, 0.3)
    scope.finish()
    assert (server.state["stem"], server.state["spot_size"], server.state["intensity"]) == (False, 3, 0.6)


@pytest.fixture
def real():
    live = os.environ.get("WORKFLOW_SERVER_TEST_MCP", "")
    if not live:
        pytest.skip("set WORKFLOW_SERVER_TEST_MCP to the address of a simulated asyncroscopy MCP server")
    scope = McpScope(live)
    if scope.simulated is not True:
        scope.close()
        pytest.skip("WORKFLOW_SERVER_TEST_MCP is not a simulator")
    yield scope
    scope.close()


@pytest.mark.asyncroscopy
def test_live_workflow_runs_end_to_end(real):
    before = real.read("optics.focus")["defocus_m"]
    record = workflow(
        {
            "aim": {"act": "stage.move", "with": {"x_m": 5e-8, "a_rad": 0.05}},
            "focus": {"act": "optics.focus", "with": {"defocus_m": 1e-8}},
            "shot": {"act": "acquire.scan", "with": {"size": 128, "fov_m": 2e-7}},
            "sharp": {"step": "contrast", "with": {"image": "{shot.image}"}},
            "park": {"act": "beam.place", "with": {"x": 0.5, "y": 0.5}},
            "look": {"act": "acquire.spectrum", "with": {"exposure_s": 0.5}},
        },
        outputs={"contrast": "{sharp.contrast}", "pixel_m": "{shot.pixel_m}", "key": "{look.key}"},
        restore=["stage.move", "optics.focus"],
    ).run(real)
    assert record["status"] == "done", record["error"]
    outputs = record["outputs"]
    assert outputs["contrast"] > 0 and outputs["pixel_m"] == pytest.approx(2e-7 / 128) and outputs["key"]
    assert real.read("optics.focus")["defocus_m"] == pytest.approx(before)


@pytest.mark.twin
def test_edmore_live_roles_match_the_direct_readings():
    edmore_live = os.environ.get("WORKFLOW_SERVER_TEST_EDMORE", "")
    if not edmore_live:
        pytest.skip(
            "set WORKFLOW_SERVER_TEST_EDMORE to EDMORE's MCP address, a comma, and its twin's host:port"
        )
    url, address = edmore_live.split(",")
    through, direct = EdmoreScope(url), connect(address)
    wanted = [
        ("optics.focus", {"defocus_m": -8e-7}, 2e-10),
        ("optics.magnification", {"magnification": 50000.0}, 1),
        ("optics.intensity", {"intensity": 0.52}, 1e-4),
        ("optics.beam_tilt", {"x_rad": 0.002, "y_rad": -0.001}, 1e-6),
        ("optics.beam_shift", {"x_m": 3e-8, "y_m": -2e-8}, 1e-10),
        ("optics.image_shift", {"x_m": 4e-8, "y_m": 1e-8}, 1e-10),
        ("aperture.c2", {"x_m": 1e-6, "y_m": -2e-6}, 5e-8),
        ("beam.blank", {"blanked": True}, 0),
    ]
    try:
        for role, values, near in wanted:
            before = direct.read(role)
            for _ in range(2):
                through.act(role, **values)
            assert direct.read(role) == pytest.approx(values, abs=near), role
            assert through.read(role) == pytest.approx(values, abs=near), role
            direct.act(role, **before)
        for axes in ({"x_m": 5e-7}, {"a_rad": 0.1}, {"x_m": 0.0, "a_rad": 0.0}):
            before = direct.read("stage.move")
            through.act("stage.move", **axes)
            at = direct.read("stage.move")
            assert at == pytest.approx({**before, **axes}, abs=2e-3 if "a_rad" in axes else 1e-7), axes
            assert through.read("stage.move") == pytest.approx(at, abs=1e-8)
    finally:
        through.close()
        direct.close()



def test_no_role_changes_the_optical_mode_and_workflows_get_the_mode_tool(reach):
    server = asyncroscopy(space=False)
    optics = {"optical_mode": "Stem"}
    switches = []

    @server.tool(name="Twin_set_optical_mode")
    def set_optical_mode(mode: str) -> None:
        switches.append(mode)
        optics["optical_mode"] = mode.capitalize()

    @server.tool(name="Twin_get_parameters")
    def get_parameters() -> dict:
        return dict(optics)

    scope = reach(server)
    scope.act("optics.focus", defocus_m=1e-7)
    scope.act("optics.fov", fov_m=2e-7)
    scope.read("optics.focus")
    scope.finish()
    assert (switches, optics["optical_mode"]) == ([], "Stem")
    assert "twin.Twin_set_optical_mode" in cards("twin", scope.offered)
