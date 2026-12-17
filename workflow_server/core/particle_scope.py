"""Particle-specific AutoScript acquisition and survey metadata."""

import math
from typing import Any

from .roles import Role, ScopeError, number, roles, text, whole
from .runtime import Extension, Node, Ports, Run
from .scope import DirectScope, Scope, Values
from .tem_camera import camera_particles

camera_role = Role(
    "acquire.tem_particles",
    "EDMORE TEM camera survey. Commands X and Y calibration moves and a nominal return.",
    {
        "smallest_m": number("m", min=1e-10),
        "largest_m": number("m", min=1e-10),
        "aspect_low": number(min=1),
        "aspect_high": number(min=1),
    },
    {"found": {"type": "list"}, "count": whole(), "illumination": {"type": "object"}},
    can_read=False,
)
roles.update({camera_role.name: camera_role})


def scan_metadata(md: Any) -> Values:
    """Keep acquisition geometry and timing only. No extra instrument requests."""
    result = md.binary_result
    pitch = result.pixel_size
    if pitch.y is not None and not math.isclose(pitch.x, pitch.y, rel_tol=1e-6):
        raise ScopeError("Particle coordinates require square pixels")
    scan = getattr(md, "scan_settings", None)
    beam = getattr(getattr(md, "optics", None), "beam_shift", None)
    roi = getattr(scan, "scan_area", None)
    data = {
        "detector": getattr(result, "detector", None),
        "rotation_rad": getattr(scan, "scan_rotation", None),
        "dwell_s": getattr(scan, "dwell_time", None),
        "frame_s": getattr(scan, "frame_time", None),
        "timestamp": getattr(getattr(md, "acquisition", None), "acquisition_date_time", None),
        "beam_shift_m": [beam.x, beam.y] if beam is not None else None,
        "scan_area": [roi.left, roi.top, roi.width, roi.height] if roi is not None else None,
    }
    dims = getattr(result, "image_size", None)
    fov = getattr(getattr(md, "optics", None), "scan_field_of_view", None)
    if dims is not None:
        data.update(pixel_xy_m=[pitch.x, pitch.y], size_px=[int(dims.x), int(dims.y)])
    if fov is not None:
        data["fov_xy_m"] = [fov.x, fov.y]
    return {key: value for key, value in data.items() if value is not None}


def scope_for_workflow(scope: Scope, workflow: Any) -> Scope:
    """Borrow the existing twin connection and cancellation state for explicit particle surveys."""
    if type(scope) is not DirectScope:
        return scope
    nodes = (node for entry in workflow.tree() for node in entry.spec.get("nodes", {}).values())
    if not any(
        node.get("act") == "acquire.tem_particles"
        or survey_ports("act", node.get("act"), node.get("with") or {})
        for node in nodes
    ):
        return scope
    view = ParticleScope(scope.m)
    view.stop_flag, view.lock, view.calls = scope.stop_flag, scope.lock, scope.calls
    view.address = scope.address
    return view


class SurveyScope(DirectScope):
    """Add survey acquisition only to the particle workflow."""

    def tem_survey(self) -> Values:
        """One TEM camera image at intensity 0.6, with the old intensity put back after it."""
        self.enter("tem")
        original = self.read("optics.intensity")
        try:
            self.act("optics.intensity", intensity=0.60)
            return self.act("acquire.image", size=1024, exposure_s=0.8)
        finally:
            self.act("optics.intensity", **original)

    def _picture(self, frame: Any) -> Values:
        """The usual image outputs, with the scan metadata in STEM or the time of the image in TEM."""
        result = super()._picture(frame)
        if self.mode() == "stem":
            result["metadata"] = scan_metadata(frame.metadata)
        else:
            acquisition = getattr(frame.metadata, "acquisition", None)
            result["timestamp"] = getattr(acquisition, "acquisition_date_time", None)
        return result

    def _do(self, role: str, a: Values) -> Values:
        picture = super()._do(role, a)
        if role == "acquire.image":
            picture.update(exposure_s=a["exposure_s"], detector="BM_CETA")
        return picture


class ParticleScope(SurveyScope):
    """The preserved reference also supports its optional camera-only experiment."""

    def _do(self, role: str, a: Values) -> Values:
        if role == "acquire.tem_particles":
            self.enter("tem")
            return camera_particles(self, **a)
        return super()._do(role, a)


def survey_ports(kind: str, target: str, keys: Any) -> Ports | None:
    """Only explicit survey nodes, scans given a survey_mode, extend the standard scan inputs and outputs."""
    if kind != "act" or target != "acquire.scan" or "survey_mode" not in keys:
        return None
    scan = roles["acquire.scan"]
    mode = text("TEM_STEM for a camera reference on EDMORE, STEM for scan only", choices=["TEM_STEM", "STEM"])
    return (
        {**scan.sets, "survey_mode": mode},
        {**scan.gives, "survey": {"type": "object"}, "metadata": {"type": "object"}},
    )


class Survey(Extension):
    """Scan nodes with a survey_mode: in TEM_STEM mode a TEM camera image comes first."""

    def ports(self, node: Node, given: Values) -> Ports | None:
        return survey_ports(node.kind, node.target, given)

    def call(self, run: Run, node: Node, args: Values) -> Values | None:
        if node.kind != "act" or node.target != "acquire.scan" or "survey_mode" not in args:
            return None
        settings = dict(args)
        mode = settings.pop("survey_mode")
        if mode == "TEM_STEM" and not isinstance(run.scope, SurveyScope):
            raise ScopeError("The paired TEM survey requires the EDMORE TEM adapter")
        survey = run.scope.tem_survey() if mode == "TEM_STEM" else {}
        scan = run.scope.act("acquire.scan", **settings)
        return {"metadata": {}, **scan, "survey": survey}
