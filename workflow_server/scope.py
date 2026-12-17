import importlib
import math
import json
import threading
import time
from typing import Any, Callable

from .tem_camera import camera_particles
from .roles import MissingRole, NodeKind, Role, ScopeError, Stopped, TextEnum, check_args, roles

Values = dict[str, Any]


class Backend(TextEnum):
    DIRECT = "direct"
    MCP = "mcp"


tolerances: dict[str, float] = {"optics.focus": 1e-9, "optics.intensity": 1e-3, "optics.beam_tilt": 1e-6, "optics.beam_shift": 1e-9, "optics.image_shift": 1e-9, "aperture.c2": 1e-8, "optics.fov": 1e-10}


class Scope:
    """Validated access to one instrument's roles. Subclasses implement available, _do and _get."""
    kind: str = ""
    unreadable: frozenset[str] = frozenset()

    def __init__(self) -> None:
        self.stop_flag = threading.Event()
        self.lock = threading.RLock()
        self.calls: list[dict[str, Any]] = []
        self.restoring = False

    def available(self) -> set[str]:
        raise NotImplementedError

    def info(self) -> Values:
        return {"backend": self.kind, "roles": sorted(self.available())}

    def _do(self, role: str, args: Values) -> Values:
        raise NotImplementedError

    def _get(self, role: str) -> Values:
        raise NotImplementedError

    def tools(self) -> dict[str, Values]:
        return {}

    def refresh(self, needed: Any = None) -> None:
        readable = [name for name in self.available() - set(self.unreadable) if roles[name].can_read]
        if readable:
            self.read("stage.move" if "stage.move" in readable else sorted(readable)[0])

    def begin(self, run_id: str, what: str, tools: Any = ()) -> None:
        pass

    def finish(self) -> None:
        pass

    def close(self) -> None:
        pass

    def act(self, role: str, **args: Any) -> Values:
        rule = self._rule(role)
        if not rule.can_act:
            raise ScopeError(f"{role} can only be read")
        args = check_args(role, args, rule.sets)
        return self._timed(NodeKind.ACT, role, args, lambda: self._confirmed(role, args))

    def tem_survey(self) -> Values:
        raise ScopeError("The paired TEM survey requires the EDMORE TEM adapter")

    def _confirmed(self, role: str, args: Values) -> Values:
        if role == "acquire.scan":
            args = dict(args)
            mode = args.pop("survey_mode")
            survey = self.tem_survey() if mode == "TEM_STEM" else {}
            gave = self._do(role, args)
            gave["survey"] = survey
            gave.setdefault("metadata", {})
        else:
            gave = self._do(role, args) or {}
        if role in tolerances and role not in self.unreadable:
            now = self._get(role)
            for name, value in args.items():
                if value is not None and abs(now[name] - value) > tolerances[role] + 0.01 * abs(value):
                    raise ScopeError(f"{role} did not go where it was told: asked for {name} {value:.6g}, it is at {now[name]:.6g}; this is probably the end of its range")
        return gave

    def read(self, role: str) -> Values:
        rule = self._rule(role)
        if not rule.can_read:
            raise ScopeError(f"{role} cannot be read")
        return self._timed(NodeKind.READ, role, {}, lambda: self._get(role))

    def use(self, name: str, args: Values, limit: float) -> Values:
        if name not in self.tools():
            raise MissingRole(f"no connected server has the tool {name}")
        return self._timed(NodeKind.TOOL, name, args, lambda: self._use(name, args, limit))

    def _use(self, name: str, args: Values, limit: float) -> Values:
        raise NotImplementedError

    def _rule(self, role: str) -> Role:
        if role not in roles:
            raise MissingRole(f"there is no role {role}; roles: {', '.join(roles)}")
        if role not in self.available():
            raise MissingRole(f"this microscope has nothing for the role {role}")
        return roles[role]

    def _timed(self, how: NodeKind, role: str, args: Values, call: Callable[[], Values]) -> Values:
        with self.lock:
            if self.stop_flag.is_set() and not self.restoring:
                raise Stopped("the run was stopped")
            started = time.perf_counter()
            error = ""
            try:
                return call()
            except Exception as problem:
                error = str(problem)
                if isinstance(problem, ScopeError):
                    raise
                raise ScopeError(f"{how} {role} failed: {error}") from problem
            finally:
                self.calls.append({"how": how, "role": role, "args": args, "seconds": round(time.perf_counter() - started, 3), "error": error})


def scan_metadata(md: Any) -> Values:
    """Keep acquisition geometry and timing only. No extra instrument requests."""
    result = md.binary_result
    pitch = result.pixel_size
    if pitch.y is not None and not math.isclose(pitch.x, pitch.y, rel_tol=1e-6):
        raise ScopeError("Particle coordinates require square pixels")
    scan = getattr(md, "scan_settings", None)
    beam = getattr(getattr(md, "optics", None), "beam_shift", None)
    roi = getattr(scan, "scan_area", None)
    data = {"detector": getattr(result, "detector", None), "rotation_rad": getattr(scan, "scan_rotation", None),
            "dwell_s": getattr(scan, "dwell_time", None), "frame_s": getattr(scan, "frame_time", None),
            "timestamp": getattr(getattr(md, "acquisition", None), "acquisition_date_time", None),
            "beam_shift_m": [beam.x, beam.y] if beam is not None else None,
            "scan_area": [roi.left, roi.top, roi.width, roi.height] if roi is not None else None}
    dims = getattr(result, "image_size", None)
    fov = getattr(getattr(md, "optics", None), "scan_field_of_view", None)
    if dims is not None:
        data.update(pixel_xy_m=[pitch.x, pitch.y], size_px=[int(dims.x), int(dims.y)])
    if fov is not None:
        data["fov_xy_m"] = [fov.x, fov.y]
    return {key: value for key, value in data.items() if value is not None}


class DirectScope(Scope):
    """Roles on an AutoScript TEM client. It refuses any server that does not call itself a twin."""
    kind = Backend.DIRECT

    def __init__(self, microscope: Any, owned: bool = False) -> None:
        super().__init__()
        self.m = microscope
        self.owned = owned
        version = str(microscope.service.autoscript.server.version)
        if "Twin" not in version:
            raise ScopeError(f"direct mode only runs on a known simulator, and this server says it is {version!r}; use asyncroscopy's MCP server for a real microscope")
        self.version = version
        self.tem_intensity = self.tem_spot = None
        self.st = importlib.import_module("autoscript_tem_microscope_client.structures")
        self.en = importlib.import_module("autoscript_tem_microscope_client.enumerations")

    def available(self) -> set[str]:
        return set(roles)

    def info(self) -> Values:
        return {**super().info(), "server": self.version, "simulated": True}

    def finish(self) -> None:
        if self.tem_intensity is not None:
            self.m.optics.optical_mode = self.en.OpticalMode.TEM
            self.m.optics.spot_size_index = self.tem_spot
            self.m.optics.intensity = self.tem_intensity
            self.tem_intensity = self.tem_spot = None

    def close(self) -> None:
        if self.owned:
            self.m.disconnect()

    def tem_survey(self) -> Values:
        # Reading the saved scan field may already have switched to STEM.
        if self.tem_intensity is not None:
            self.finish()
        self._tem()
        original = self.read("optics.intensity")
        try:
            self.act("optics.intensity", intensity=0.60)
            return self.act("acquire.image", size=1024, exposure_s=0.8)
        finally:
            self.act("optics.intensity", **original)

    def _tem(self) -> None:
        if str(self.m.optics.optical_mode).rsplit(".", 1)[-1].lower() == "stem":
            raise ScopeError("the microscope is in STEM mode; this role needs TEM mode")

    def _picture(self, frame: Any) -> Values:
        return {"image": frame.data, "pixel_m": float(frame.metadata.binary_result.pixel_size.x), "key": ""}

    def _do(self, role: str, a: Values) -> Values:
        m, st, en = self.m, self.st, self.en
        optics = m.optics
        if role == "acquire.tem_particles":
            self._tem()
            return camera_particles(self, **a)
        if role == "acquire.image":
            self._tem()
            frame = m.acquisition.acquire_camera_image(en.CameraType.BM_CETA, a["size"], a["exposure_s"])
            picture = self._picture(frame)
            acquisition = getattr(frame.metadata, "acquisition", None)
            if acquisition is not None:
                picture.update(timestamp=acquisition.acquisition_date_time, exposure_s=a["exposure_s"], detector="BM_CETA")
            return picture
        if role in ("acquire.scan", "optics.fov", "beam.place", "acquire.spectrum", "acquire.diffraction"):
            return self._stem(role, a)
        if role == "optics.focus":
            optics.focusing.tem.defocus = a["defocus_m"]
        elif role == "optics.magnification":
            steps = list(optics.magnification.available_values)
            optics.magnification.value = min(steps, key=lambda v: abs(v.nominal - a["magnification"]))
        elif role == "optics.intensity":
            optics.intensity = a["intensity"]
        elif role == "optics.beam_tilt":
            optics.deflectors.beam_tilt = st.Point(a["x_rad"], a["y_rad"])
        elif role == "optics.beam_shift":
            optics.deflectors.beam_shift = st.Point(a["x_m"], a["y_m"])
        elif role == "optics.image_shift":
            optics.deflectors.image_shift = st.Point(a["x_m"], a["y_m"])
        elif role == "aperture.c2":
            optics.aperture_mechanisms.C2.position = st.Point(a["x_m"], a["y_m"])
        elif role == "stage.move":
            axes = {k.split("_")[0]: v for k, v in a.items() if v is not None}
            if axes:
                m.specimen.stage.absolute_move(st.StagePosition(**axes))
        elif role == "beam.blank":
            optics.blanker.blank() if a["blanked"] else optics.blanker.unblank()
        return {}

    def _stem(self, role: str, a: Values) -> Values:
        m, st, en = self.m, self.st, self.en
        if str(m.optics.optical_mode).rsplit(".", 1)[-1].lower() != "stem":
            self.tem_intensity, self.tem_spot = float(m.optics.intensity), m.optics.spot_size_index
            m.optics.optical_mode = en.OpticalMode.STEM
        if role == "optics.fov":
            m.optics.scan_field_of_view = a["fov_m"]
        elif role == "beam.place":
            m.optics.paused_scan_beam_position = st.Point(a["x"], a["y"])
        elif role == "acquire.scan":
            if a["fov_m"] is not None:
                m.optics.scan_field_of_view = a["fov_m"]
            frame = m.acquisition.acquire_stem_image(a["detector"] or en.DetectorType.HAADF, a["size"], a["dwell_s"])
            return {**self._picture(frame), "metadata": scan_metadata(frame.metadata)}
        elif role == "acquire.diffraction":
            lengths, before = m.optics.camera_length, m.optics.camera_length.value
            try:
                lengths.value = min(lengths.available_values, key=lambda v: abs(v.nominal - a["camera_length_m"]))
                got = m.acquisition.acquire_camera_image(en.CameraType.BM_CETA, a["size"], a["exposure_s"])
            finally:
                lengths.value = before
            volts = float(m.optics.acceleration_voltage.value)
            wavelength = 1.226426e-9 / (volts * (1 + 9.78476e-7 * volts)) ** 0.5
            return {"image": got.data, "pixel_rad": float(got.metadata.binary_result.pixel_size.x) * wavelength, "key": ""}
        elif role == "acquire.spectrum":
            width = 10.0
            got = m.analysis.eds.acquire_spectrum(st.EdsAcquisitionSettings(
                a["detector"] or en.EdsDetectorType.SUPER_X, width, 1e-6, a["exposure_s"], en.ExposureTimeType.LIVE_TIME))
            return {"counts": got.data, "channel_ev": width, "offset_ev": 0.0, "key": ""}
        return {}

    def _get(self, role: str) -> Values:
        optics = self.m.optics
        if role == "optics.focus":
            return {"defocus_m": float(optics.focusing.tem.defocus)}
        if role == "optics.magnification":
            return {"magnification": float(optics.magnification.value.nominal)}
        if role in ("optics.fov", "beam.place"):
            self._stem("", {})
        if role == "optics.fov":
            return {"fov_m": float(optics.scan_field_of_view)}
        if role == "optics.intensity":
            return {"intensity": float(optics.intensity)}
        if role == "optics.beam_tilt":
            p = optics.deflectors.beam_tilt
            return {"x_rad": float(p.x), "y_rad": float(p.y)}
        if role in ("optics.beam_shift", "optics.image_shift", "aperture.c2"):
            p = {"optics.beam_shift": lambda: optics.deflectors.beam_shift, "optics.image_shift": lambda: optics.deflectors.image_shift,
                 "aperture.c2": lambda: optics.aperture_mechanisms.C2.position}[role]()
            return {"x_m": float(p.x), "y_m": float(p.y)}
        if role == "stage.move":
            p = self.m.specimen.stage.position
            return {name: None if value is None else float(value) for name, value in
                    (("x_m", p.x), ("y_m", p.y), ("z_m", p.z), ("a_rad", p.a), ("b_rad", p.b))}
        if role == "beam.place":
            p = optics.paused_scan_beam_position
            return {"x": float(p.x), "y": float(p.y)}
        if role == "beam.blank":
            return {"blanked": bool(optics.blanker.is_beam_blanked)}
        raise MissingRole(role)


def connect(backend: Backend | str, address: str) -> Scope:
    if backend == Backend.DIRECT:
        client = importlib.import_module("autoscript_tem_microscope_client").TemMicroscopeClient()
        host, port = address.rsplit(":", 1)
        client.connect(host, int(port))
        return DirectScope(client, owned=True)
    if backend == Backend.MCP:
        from .mcp_scope import McpScope
        return McpScope(address)
    raise ValueError(f"there is no backend {backend!r}; use direct or mcp")


def plain(value: Any, limit: int | None = 40) -> Any:
    if hasattr(value, "shape") and getattr(value, "ndim", 0):
        return {"array": list(value.shape), "mean": round(float(value.mean()), 6), "std": round(float(value.std()), 6)}
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        shown = [plain(v, limit) for v in (value if limit is None else value[:limit])]
        return shown if limit is None or len(value) <= limit else shown + [f"... {len(value) - limit} more"]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)
