import json
import math
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

import numpy as np
import tifffile
from fastmcp import FastMCP

from .links import Link
from .roles import ScopeError, roles
from .scope import Backend, Scope, Values
from .settings import is_loopback

units = {"m": ("length", 1.0), "mm": ("length", 1e-3), "um": ("length", 1e-6), "nm": ("length", 1e-9), "pm": ("length", 1e-12),
         "rad": ("angle", 1.0), "mrad": ("angle", 1e-3), "deg": ("angle", math.pi / 180),
         "s": ("time", 1.0), "ms": ("time", 1e-3), "us": ("time", 1e-6), "ns": ("time", 1e-9), "px": ("pixels", 1)}

microscope_tools = {
    "acquire_camera_image": "acquire.image", "acquire_scanned_image": "acquire.image", "acquire_spectrum": "acquire.spectrum",
    "set_defocus": "optics.focus", "set_fov": "optics.fov", "set_beam_tilt": "setting.set", "set_image_shift": "setting.set",
    "move_stage": "stage.move", "place_beam": "beam.place", "blank_beam": "beam.blank", "unblank_beam": "beam.unblank"}
reading_tools = {
    "get_defocus": "setting.read", "get_fov": "setting.read", "get_beam_tilt": "setting.read", "get_image_shift": "setting.read",
    "get_stage": "stage.read", "get_parameters": "setting.read"}
setting_tools = {
    "set_imsize": "setting.set", "get_imsize": "setting.read", "set_dwell_time": "setting.set", "get_dwell_time": "setting.read",
    "set_scan_region": "setting.set", "set_eds_exposure_time": "setting.set", "get_eds_exposure_time": "setting.read"}
asyncroscopy_tools = {**microscope_tools, **reading_tools, **setting_tools}

usual_units = {"defocus": ["m"], "fov": ["m"], "image_shift": ["m", "m"], "stage": ["m", "m", "m", "deg", "deg"], "beam_tilt": ["rad", "rad"],
               "dwell_time": ["s"], "eds_exposure_time": ["s"], "imsize": ["px"]}

edmore_tools = {
    "acquire_image": {"size", "exposure_s", "save_tiff"}, "set_optics": {"intensity", "defocus_nm", "spot_size"},
    "set_magnification": {"nominal"}, "set_deflector": {"name", "x", "y", "relative"}, "aperture": {"name", "action", "dx_um", "dy_um"},
    "move_stage": {"x_um", "y_um", "z_um", "alpha_deg", "relative"}, "beam_control": {"beam_on"}, "stem_mode": {"stem", "scan_field_nm"},
    "list_magnifications": set(), "microscope_status": set()}
Act = Callable[..., Values]
Read = Callable[[], Values]


class McpScope(Scope):
    kind = Backend.MCP

    def __init__(self, link: Link | str | FastMCP, device: str | None = None, tiled: str | None = None, timeout: float = 60.0) -> None:
        super().__init__()
        self.owned = not isinstance(link, Link)
        self.link = Link(link, timeout=timeout) if self.owned else link
        self.url, self.device, self.tiled, self.timeout = self.link.url, device, tiled, timeout
        self.local = is_loopback(urlsplit(str(self.url)).hostname)
        self.acts: dict[str, Act] = {}
        self.reads: dict[str, Read] = {}
        self.missing: dict[str, str] = {}
        self.commands: dict[str, str] = {}
        self.space: dict[str, dict[str, Any]] = {}
        self.declared: dict[str, str] = {}
        self.simulated: bool | None = None
        self.tem_light: Values | None = None
        self.folder = tempfile.TemporaryDirectory(prefix="workflow_server_", ignore_cleanup_errors=True)
        try:
            self._look()
        except BaseException:
            self.close()
            raise

    @property
    def offered(self) -> dict[str, Any]:
        return self.link.offered

    def close(self) -> None:
        self.folder.cleanup()
        if self.owned:
            self.link.close()

    def call(self, name: str, args: dict[str, Any] | None = None, acts: bool = False, seconds: float = 0.0) -> Any:
        return self.link.call(name, args, acts, seconds)

    def available(self) -> set[str]:
        return set(self.acts)

    @property
    def unreadable(self) -> set[str]:
        return {role for role in self.acts if roles[role].can_read} - set(self.reads)

    def info(self) -> Values:
        return {**super().info(), "url": str(self.url), "device": self.device, "simulated": self.simulated,
                "unreadable": sorted(self.unreadable), "missing": dict(sorted(self.missing.items()))}

    def begin(self, run_id: str, what: str, tools: Any = ()) -> None:
        if self.owned:
            self.link.take_turn(run_id, f"workflow {what}", self.stop_flag)

    def finish(self) -> None:
        try:
            if self.tem_light:
                self.call("stem_mode", {"stem": False}, acts=True)
                self.call("set_optics", self.tem_light, acts=True)
                self.tem_light = None
        finally:
            if self.owned:
                self.link.give_turn()

    def _do(self, role: str, args: Values) -> Values:
        return self.acts[role](**args)

    def _get(self, role: str) -> Values:
        if role not in self.reads:
            raise ScopeError(f"this server can set {role} but has no tool that reads it")
        return self.reads[role]()

    def _look(self) -> None:
        self.simulated = self.link.about.get("simulated")
        self.tiled = self.tiled or (self.link.about.get("urls") or {}).get("tiled")
        if not self.tiled and "DATA_get_config" in self.offered:
            self.tiled = self.call("DATA_get_config").get("uri")
        self._find_tools()
        native = all(name in self.offered and needs <= set(self.offered[name].input_schema.get("properties") or {}) for name, needs in edmore_tools.items())
        self._map_asyncroscopy()
        if native:
            self._map_edmore()
        self.missing = {role: self.missing.get(role, "the server has no tool for it") for role in roles if role not in self.acts}

    def _find_tools(self) -> None:
        found, self.declared = {}, {}
        if "action_space" in self.offered:
            for action in self.call("action_space")["actions"]:
                self.declared[action.get("tool")] = action["role"]
                command = action.get("command")
                if command in asyncroscopy_tools and action["role"] == asyncroscopy_tools[command] and not action.get("unsupported"):
                    found.setdefault(command, {})[action["device"]] = action
        else:
            for name in self.offered:
                for command in asyncroscopy_tools:
                    if name.endswith("_" + command):
                        found.setdefault(command, {})[name[:-len(command) - 1]] = {"tool": name}
        devices = sorted({device for command in microscope_tools for device in found.get(command, {})})
        if self.device is None and len(devices) > 1:
            raise ScopeError(f"more than one device here could be the microscope: {', '.join(devices)}; choose one with device=")
        if self.device is not None and self.device not in devices:
            raise ScopeError(f"this server has no microscope called {self.device}; it has {', '.join(devices) or 'none'}")
        self.device = self.device or next(iter(devices), None)
        for command, offers in found.items():
            if command in setting_tools and len(offers) == 1:
                self.space[command] = next(iter(offers.values()))
            elif self.device in offers:
                self.space[command] = offers[self.device]
        self.commands = {command: action["tool"] for command, action in self.space.items()}

    def _scale(self, command: str) -> list[float]:
        action = self.space[command]
        what = command.split("_", 1)[1]
        usual = usual_units[what]
        declared = (action.get("returns") or {}).get("units") if command.startswith("get_") else next((arg.get("units") for arg in action.get("args") or []), None)
        if declared is None and what == "beam_tilt":
            words = self.offered[action["tool"]].description or ""
            declared = "rad" if "radians" in words and "unitless" not in words else "an unknown unit"
        declared = usual if declared is None else [declared] * len(usual) if isinstance(declared, str) else declared
        if len(declared) != len(usual) or any(units.get(given, ("",))[0] != units[wanted][0] for given, wanted in zip(declared, usual)):
            raise ScopeError(f"{action['tool']} works in {', '.join(dict.fromkeys(declared))}, which cannot be turned into SI units")
        return [units[given][1] for given in declared]

    def _offer(self, role: str, needs: list[str], act: Act, read_needs: list[str] | tuple[str, ...] = (), read: Read | None = None) -> None:
        lacking = [command for command in needs if command not in self.commands]
        if lacking:
            self.missing[role] = f"the server has no {' or '.join(lacking)}"
            return
        try:
            for command in (*needs, *read_needs):
                if command in self.space and command.split("_", 1)[1] in usual_units:
                    self._scale(command)
        except ScopeError as problem:
            self.missing[role] = str(problem)
            return
        self.acts[role] = act
        if read and all(command in self.commands for command in read_needs):
            self.reads[role] = read

    def _argument(self, command: str) -> str:
        return next(iter(self.offered[self.commands[command]].input_schema["properties"]))

    def _send(self, command: str, values: list[Any]) -> Values:
        scaled = [value if scale == 1 or value is None else value / scale for value, scale in zip(values, self._scale(command))]
        self.call(self.commands[command], {self._argument(command): scaled[0] if len(scaled) == 1 else scaled}, acts=True)
        return {}

    def _receive(self, command: str, names: list[str]) -> Values:
        got = self.call(self.commands[command])
        if got is None:
            raise ScopeError(f"{self.commands[command]} gave no value in this mode of the microscope")
        values = [value * scale for value, scale in zip(got if isinstance(got, list) else [got], self._scale(command))]
        return {name: values[i] if i < len(values) else None for i, name in enumerate(names)}

    def _map_asyncroscopy(self) -> None:
        state = self.call(self.commands["get_parameters"]) if "get_parameters" in self.commands else {}
        for role, what, names in (("optics.focus", "defocus", ["defocus_m"]), ("optics.fov", "fov", ["fov_m"]),
                                  ("optics.beam_tilt", "beam_tilt", ["x_rad", "y_rad"]), ("optics.image_shift", "image_shift", ["x_m", "y_m"])):
            self._offer(role, [f"set_{what}"], lambda what=what, names=names, **a: self._send(f"set_{what}", [a[name] for name in names]),
                        [f"get_{what}"], lambda what=what, names=names: self._receive(f"get_{what}", names))
        self._offer("stage.move", ["move_stage", "get_stage"], self._move, ["get_stage"], self._stage)
        self._offer("beam.place", ["place_beam"], self._place, ["get_parameters"],
                    (lambda: dict(zip(("x", "y"), self.call(self.commands["get_parameters"])["beam_position"]))) if "beam_position" in state else None)
        self._offer("beam.blank", ["blank_beam", "unblank_beam"],
                    lambda blanked: self.call(self.commands["blank_beam" if blanked else "unblank_beam"], acts=True) and {}, ["get_parameters"],
                    (lambda: {"blanked": bool(self.call(self.commands["get_parameters"])["beam_blanked"])}) if "beam_blanked" in state else None)
        for role, read in list(self.reads.items()):
            try:
                read()
            except ScopeError as problem:
                if "not implement" in str(problem):
                    del self.acts[role], self.reads[role]
                    self.missing[role] = str(problem)
        if not self.tiled:
            for role in ("acquire.scan", "acquire.spectrum", "acquire.image"):
                self.missing[role] = "the server gives a preview picture and no address to read the counts from"
            return
        self._offer("acquire.scan", ["acquire_scanned_image", "set_imsize", "get_imsize", "set_dwell_time", "get_dwell_time", "set_scan_region",
                                     "set_fov", "get_fov"], self._scan)
        self._offer("acquire.spectrum", ["acquire_spectrum", "set_eds_exposure_time", "get_eds_exposure_time"], self._spectrum)
        self.missing["acquire.image"] = ("the server has no tool that sets the camera's size and exposure" if "acquire_camera_image" in self.commands
                                         else "the server has no acquire_camera_image")

    def _stage(self) -> Values:
        return self._receive("get_stage", ["x_m", "y_m", "z_m", "a_rad", "b_rad"])

    def _move(self, **axes: float | None) -> Values:
        if all(value is None for value in axes.values()):
            return {}
        name = self.commands["move_stage"]
        if "NaN on an axis leaves it" in (self.offered[name].description or ""):
            position = ["NaN" if value is None else value / scale for value, scale in zip(axes.values(), self._scale("move_stage"))]
            self.call(name, {self._argument("move_stage"): position}, acts=True)
            return {}
        here = self._stage()
        wanted = [here[axis] if value is None else value for axis, value in axes.items()]
        while wanted and wanted[-1] is None:
            wanted.pop()
        return self._send("move_stage", wanted)

    def _place(self, x: float, y: float) -> Values:
        self.call(self.commands["place_beam"], {"position": [x, y]}, acts=True)
        return {}

    def _apply(self, what: str, value: float) -> None:
        self._send(f"set_{what}", [value])
        got = self._receive(f"get_{what}", ["value"])["value"]
        if not math.isclose(got, value, rel_tol=1e-3):
            raise ScopeError(f"asked for {what} {value:g}, but the microscope reports {got:g}; nothing was acquired")

    def _scan(self, size: int, dwell_s: float, fov_m: float | None, detector: str | None) -> Values:
        self._apply("imsize", size)
        self._apply("dwell_time", dwell_s)
        self.call(self.commands["set_scan_region"], {self._argument("set_scan_region"): [0.0, 0.0, 1.0, 1.0]}, acts=True)
        if fov_m is not None:
            self._apply("fov", fov_m)
        key = self.call(self.commands["acquire_scanned_image"], {"detector_list": [detector] if detector else []}, acts=True, seconds=2 * size * size * dwell_s)
        image, facts = self._saved(key)
        if image.shape != (size, size):
            raise ScopeError(f"asked for {size} x {size} pixels, but {key} has {' x '.join(map(str, image.shape))}")
        return {"image": image, "pixel_m": self._fact(key, facts, "pixel_size_m"), "key": key}

    def _spectrum(self, exposure_s: float, detector: str | None) -> Values:
        detector = (detector or "eds").lower()
        if detector != "eds":
            raise ScopeError(f"the server cannot set the exposure of the detector {detector}; use eds")
        self._apply("eds_exposure_time", exposure_s)
        key = self.call(self.commands["acquire_spectrum"], {"detector_name": detector}, acts=True, seconds=2 * exposure_s)
        counts, facts = self._saved(key)
        return {"counts": counts, "channel_ev": self._fact(key, facts, "energy_dispersion_ev"),
                "offset_ev": self._fact(key, facts, "energy_offset_ev"), "key": key}

    def _fact(self, key: str, facts: dict[str, Any], name: str) -> float:
        if not isinstance(facts.get(name), (int, float)):
            raise ScopeError(f"the data was saved as {key}, but it does not say its {name}")
        return float(facts[name])

    def _tiled(self, path: str, kind: str = "application/json") -> bytes:
        secret = os.environ.get("ASYNCROSCOPY_TILED_API_KEY", "secret" if is_loopback(urlsplit(str(self.tiled)).hostname) else "")
        request = Request(f"{self.tiled.rstrip('/')}/api/v1/{path}", headers={"Accept": kind, **({"Authorization": f"Apikey {secret}"} if secret else {})})
        with urlopen(request, timeout=self.timeout) as reply:
            return reply.read()

    def _saved(self, key: str) -> tuple[np.ndarray, dict[str, Any]]:
        try:
            path = quote(key)
            node = json.loads(self._tiled(f"metadata/{path}"))["data"]["attributes"]
            if node["metadata"].get("primary_array"):
                path += "/" + quote(node["metadata"]["primary_array"])
                node = json.loads(self._tiled(f"metadata/{path}"))["data"]["attributes"]
            while node["structure_family"] == "container":
                inner = json.loads(self._tiled(f"search/{path}"))["data"][0]
                path, node = f"{path}/{quote(inner['id'])}", inner["attributes"]
            kind = node["structure"]["data_type"]
            order = ">" if kind["endianness"] == "big" else "<"
            raw = self._tiled(f"array/full/{path}?format=application/octet-stream", "application/octet-stream")
            return np.frombuffer(raw, f"{order}{kind['kind']}{kind['itemsize']}").reshape(node["structure"]["shape"]), node["metadata"]
        except (OSError, ValueError, LookupError, TypeError) as problem:
            raise ScopeError(f"the data was saved as {key}, but Tiled at {self.tiled} did not give it: {problem}") from problem

    def _map_edmore(self) -> None:
        status = self._status
        self.acts["optics.focus"] = lambda defocus_m: self._native("set_optics", defocus_nm=defocus_m * 1e9)
        self.reads.setdefault("optics.focus", lambda: {"defocus_m": status()["defocus_nm"] * 1e-9})
        self.acts["optics.intensity"] = lambda intensity: self._native("set_optics", intensity=intensity)
        self.reads["optics.intensity"] = lambda: {"intensity": status()["intensity"]}
        self.acts["optics.magnification"] = self._magnify
        self.reads["optics.magnification"] = lambda: {"magnification": self._imaging(status())["magnification"]["nominal"]}
        for role, scale, names in (("beam_shift", 1e-9, ("x_m", "y_m")), ("image_shift", 1e-9, ("x_m", "y_m")), ("beam_tilt", 1e-3, ("x_rad", "y_rad"))):
            shown = f"{role}_{'nm' if scale == 1e-9 else 'mrad'}"
            self.acts[f"optics.{role}"] = lambda role=role, scale=scale, names=names, **a: self._native(
                "set_deflector", name=role, x=a[names[0]] / scale, y=a[names[1]] / scale, relative=False)
            self.reads.setdefault(f"optics.{role}", lambda shown=shown, scale=scale, names=names: {
                name: value * scale for name, value in zip(names, status()[shown])})
        self.acts["aperture.c2"] = self._aperture
        self.reads["aperture.c2"] = lambda: dict(zip(("x_m", "y_m"), (value * 1e-6 for value in self._c2())))
        both_tilts = self.acts.get("stage.move")
        self.acts["stage.move"] = lambda **axes: self._native_move(both_tilts, **axes)
        self.reads.setdefault("stage.move", lambda: {**{f"{axis}_m": status()["stage"][f"{axis}_um"] * 1e-6 for axis in "xyz"},
                                                     "a_rad": math.radians(status()["stage"]["alpha_deg"]), "b_rad": None})
        self.acts["beam.blank"] = lambda blanked: self._native("beam_control", beam_on=not blanked)
        self.reads.setdefault("beam.blank", lambda: {"blanked": status()["beam_blanked"]})
        self.acts["optics.fov"] = lambda fov_m: self._stem(scan_field_nm=fov_m * 1e9)
        if "place_beam" in self.commands:
            self.acts["beam.place"] = lambda x, y: self._stem() or self._place(x, y)
        if self.local:
            self.acts["acquire.image"] = self._photograph
        else:
            self.missing["acquire.image"] = "the raw counts come as a file on the server's computer, which is not this one"

    def _status(self) -> dict[str, Any]:
        return self.call("microscope_status")

    def _native(self, tool: str, /, **args: Any) -> Values:
        self.call(tool, args, acts=True)
        return {}

    def _imaging(self, status: dict[str, Any]) -> dict[str, Any]:
        if "magnification" not in status:
            raise ScopeError("the microscope is in diffraction mode; this role needs imaging mode")
        return status

    def _magnify(self, magnification: float) -> Values:
        steps = [step["nominal"] for step in self.call("list_magnifications") if isinstance(step, dict)]
        if not steps:
            raise ScopeError("the microscope is in diffraction mode; this role needs imaging mode")
        return self._native("set_magnification", nominal=min(steps, key=lambda step: abs(step - magnification)))

    def _c2(self) -> list[float]:
        c2 = self._status()["apertures"]["C2"]
        if "position_um" not in c2:
            raise ScopeError(f"the C2 aperture has no position: {c2.get('error', 'it is not inserted')}")
        return c2["position_um"]

    def _aperture(self, x_m: float, y_m: float) -> Values:
        x_um, y_um = self._c2()
        return self._native("aperture", name="C2", action="move", dx_um=x_m * 1e6 - x_um, dy_um=y_m * 1e6 - y_um)

    def _native_move(self, both_tilts: Act | None, **axes: float | None) -> Values:
        if axes["b_rad"] is not None:
            if both_tilts is None:
                raise ScopeError("the server's move_stage has no beta tilt; nothing moved")
            return both_tilts(**axes)
        given = {name: axes[axis] * scale for axis, name, scale in (("x_m", "x_um", 1e6), ("y_m", "y_um", 1e6), ("z_m", "z_um", 1e6), ("a_rad", "alpha_deg", 180 / math.pi))
                 if axes[axis] is not None}
        return self._native("move_stage", **given, relative=False) if given else {}

    def _in_stem(self) -> bool:
        if "get_parameters" in self.commands:
            return str(self.call(self.commands["get_parameters"]).get("optical_mode")).lower() == "stem"
        return self.tem_light is not None

    def _stem(self, **field: Any) -> Values:
        if not self._in_stem():
            light = self._status()
            self.tem_light = {"spot_size": light["spot_size"], "intensity": light["intensity"]}
            field["stem"] = True
        return self._native("stem_mode", **{"stem": True, **field}) if field else {}

    def _photograph(self, size: int, exposure_s: float) -> Values:

        if self._in_stem():
            raise ScopeError("the microscope is in STEM mode; this role needs TEM mode")
        path = Path(self.folder.name) / f"{uuid.uuid4().hex}.tiff"
        facts = self.call("acquire_image", {"size": size, "exposure_s": exposure_s, "save_tiff": str(path)}, acts=True, seconds=2 * exposure_s)
        if not path.exists():
            raise ScopeError(f"acquire_image did not leave its raw counts at {path}; the server must run on this computer")
        with tifffile.TiffFile(path) as file:
            page = file.pages[0]
            image = page.asarray()
            written = re.search(r"<PixelSize>\s*<X>([^<]+)</X>", str(page.tags["FEI_TITAN"].value)) if "FEI_TITAN" in page.tags else None
        path.unlink(missing_ok=True)
        if "pixel_size_nm" not in facts:
            raise ScopeError("the microscope is in diffraction mode; this role needs imaging mode")
        if image.shape != (size, size):
            raise ScopeError(f"asked for {size} x {size} pixels, but the camera gave {' x '.join(map(str, image.shape))}")
        return {"image": image, "pixel_m": float(written[1]) if written else facts["pixel_size_nm"] * 1e-9, "key": ""}
