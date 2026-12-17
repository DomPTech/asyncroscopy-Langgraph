"""The roles: what a microscope can do, in SI units, whatever software drives it. Also the rules that check values."""

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class TextEnum(str, Enum):
    """An Enum whose members are also their text: they compare, hash, print and go into JSON as their value."""

    def __str__(self) -> str:
        return self.value

    def __format__(self, spec: str) -> str:
        return format(self.value, spec)

    __hash__ = str.__hash__


class NodeKind(TextEnum):
    """What a workflow node does. Scope.calls records act, read and tool."""

    ACT = "act"
    READ = "read"
    STEP = "step"
    TOOL = "tool"
    AGENT = "agent"
    WORKFLOW = "workflow"
    GROUP = "group"


class ValueType(TextEnum):
    """The type of an input or output, as written in a workflow's JSON."""

    NUMBER = "number"
    INTEGER = "integer"
    STRING = "string"
    BOOLEAN = "boolean"
    LIST = "list"
    OBJECT = "object"
    ARRAY = "array"
    IMAGE = "image"
    ANY = "any"


Rule = dict[str, Any]
Rules = dict[str, Rule]


class ScopeError(RuntimeError):
    """A microscope call or a run failed."""


class Stopped(ScopeError):
    """Someone stopped the run."""


class MissingRole(ScopeError):
    """The microscope has nothing for a role or a tool."""


class Picture(np.ndarray):
    """An image drawn for the eye, whose grey levels are not raw detector counts."""


def number(unit: str = "", doc: str = "", **more: Any) -> Rule:
    """The rule for a number."""
    return {"type": ValueType.NUMBER, "unit": unit, "doc": doc, **more}


def whole(unit: str = "", doc: str = "", **more: Any) -> Rule:
    """The rule for a whole number."""
    return {"type": ValueType.INTEGER, "unit": unit, "doc": doc, **more}


def text(doc: str = "", **more: Any) -> Rule:
    """The rule for a text."""
    return {"type": ValueType.STRING, "unit": "", "doc": doc, **more}


@dataclass(frozen=True)
class Role:
    """One thing a microscope can do: the settings it takes and the values it gives."""

    name: str
    doc: str
    sets: dict[str, Rule] = field(default_factory=dict)
    gives: dict[str, Rule] = field(default_factory=dict)
    can_act: bool = True
    can_read: bool = True

    def outputs(self, reading: bool) -> dict[str, Rule]:
        """What a read gives when reading is true, else what an act gives."""
        if reading:
            return self.sets if self.can_act else self.gives
        return self.gives


image_out = {
    "image": {"type": "image", "unit": "counts", "doc": "raw pixels, row 0 at the top"},
    "pixel_m": number("m", "size of one pixel at the specimen"),
    "key": text("where the instrument saved the data, empty when it did not"),
}

all_roles = [
    Role(
        "acquire.image",
        "Take one TEM camera image.",
        {
            "size": whole("px", "image width and height", default=512, min=64, max=4096),
            "exposure_s": number("s", "exposure time", default=0.2, min=0.001, max=10.0),
        },
        image_out,
        can_read=False,
    ),
    Role(
        "acquire.scan",
        "Take one scanned (STEM) image. The instrument must be able to scan.",
        {
            "size": whole("px", "image width and height", default=512, min=64, max=4096),
            "dwell_s": number("s", "time per pixel", default=1e-6, min=5e-8, max=1e-3),
            "fov_m": number("m", "width of the scanned field", default=None, min=1e-9, max=1e-3),
            "detector": text("detector name, empty for the usual one", default=""),
        },
        image_out,
        can_read=False,
    ),
    Role(
        "acquire.diffraction",
        "Take one camera picture of the diffraction disc of the focused (STEM) probe.",
        {
            "size": whole("px", "image width and height", default=512, min=64, max=4096),
            "exposure_s": number("s", "exposure time", default=0.2, min=0.001, max=10.0),
            "camera_length_m": number(
                "m",
                "nearest available camera length; the old one comes back after the picture",
                min=0.005,
                max=10.0,
            ),
        },
        {
            "image": image_out["image"],
            "pixel_rad": number("rad", "angle of one pixel"),
            "key": image_out["key"],
        },
        can_read=False,
    ),
    Role(
        "acquire.spectrum",
        "Take one spectrum where the beam is placed.",
        {
            "exposure_s": number("s", "live time", default=2.0, min=0.01, max=600.0),
            "detector": text("detector name, empty for the usual one", default=""),
        },
        {
            "counts": {"type": "array", "unit": "counts", "doc": "one value per channel"},
            "channel_ev": number("eV", "width of one channel"),
            "offset_ev": number("eV", "energy of channel 0"),
            "key": text("where the instrument saved the data, empty when it did not"),
        },
        can_read=False,
    ),
    Role(
        "optics.focus",
        "Objective defocus. Negative is underfocus.",
        {"defocus_m": number("m", "defocus", min=-3e-3, max=3e-3)},
    ),
    Role(
        "optics.magnification",
        "TEM magnification. The nearest available step is used; read it back.",
        {"magnification": number("x", "nominal magnification", min=20, max=5e6)},
    ),
    Role(
        "optics.fov",
        "Width of the scanned (STEM) field of view.",
        {"fov_m": number("m", "field of view", min=1e-9, max=1e-3)},
    ),
    Role(
        "optics.intensity",
        "C2 condenser lens setting. It spreads or converges the beam. TEM and STEM each keep their own, so take an image or a scan first.",
        {"intensity": number("", "0 to 1", min=0.0, max=1.0)},
    ),
    Role(
        "optics.beam_tilt",
        "Beam tilt deflector.",
        {
            "x_rad": number("rad", "tilt along x", min=-0.05, max=0.05),
            "y_rad": number("rad", "tilt along y", min=-0.05, max=0.05),
        },
    ),
    Role(
        "optics.beam_shift",
        "Beam shift deflector. It moves the beam on the specimen.",
        {
            "x_m": number("m", "shift along x", min=-1e-3, max=1e-3),
            "y_m": number("m", "shift along y", min=-1e-3, max=1e-3),
        },
    ),
    Role(
        "optics.image_shift",
        "Image shift deflector.",
        {
            "x_m": number("m", "shift along x", min=-1e-3, max=1e-3),
            "y_m": number("m", "shift along y", min=-1e-3, max=1e-3),
        },
    ),
    Role(
        "aperture.c2",
        "Position of the inserted C2 aperture.",
        {
            "x_m": number("m", "position along x", min=-1e-3, max=1e-3),
            "y_m": number("m", "position along y", min=-1e-3, max=1e-3),
        },
    ),
    Role(
        "stage.move",
        "Stage position. It moves to the place given, not by a distance: to move by a distance, read stage.move and add to it. Axes left out stay where they are. The picture's axes are turned against the stage's, and a move can show smaller than asked: on the twin from 20 to 100 kx, +x moves the picture about 0.7 of the way along +y, and +y along -x. stage_matrix measures both.",
        {
            "x_m": number("m", "x", default=None, min=-2e-3, max=2e-3),
            "y_m": number("m", "y", default=None, min=-2e-3, max=2e-3),
            "z_m": number(
                "m",
                "height. Raising it by d changes the specimen's defocus by +d, the sign optics.focus uses. A height error makes the picture move when alpha tilt changes",
                default=None,
                min=-5e-4,
                max=5e-4,
            ),
            "a_rad": number("rad", "alpha tilt", default=None, min=-1.4, max=1.4),
            "b_rad": number("rad", "beta tilt", default=None, min=-1.4, max=1.4),
        },
    ),
    Role(
        "beam.place",
        "Park the scanned beam at one point of the last scanned image, for example to take a spectrum on a feature found in it. The stage does not move.",
        {
            "x": number("", "0 left to 1 right", min=0.0, max=1.0),
            "y": number("", "0 top to 1 bottom", min=0.0, max=1.0),
        },
    ),
    Role(
        "beam.blank",
        "Blank (true) or unblank (false) the beam.",
        {"blanked": {"type": "boolean", "unit": "", "doc": "true keeps the beam off the specimen"}},
    ),
]

roles: dict[str, Role] = {role.name: role for role in all_roles}

types: dict[ValueType, tuple[type, ...]] = {
    ValueType.NUMBER: (int, float),
    ValueType.INTEGER: (int,),
    ValueType.STRING: (str,),
    ValueType.BOOLEAN: (bool,),
    ValueType.LIST: (list, tuple),
    ValueType.OBJECT: (dict,),
}


def check_range(name: str, value: float, rule: Rule) -> None:
    """Refuse a number that is not finite or lies outside the min and max of its rule."""
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be a finite number")
    if rule.get("min") is not None and value < rule["min"]:
        raise ValueError(f"{name}={value:g} is below its minimum {rule['min']:g}")
    if rule.get("max") is not None and value > rule["max"]:
        raise ValueError(f"{name}={value:g} is above its maximum {rule['max']:g}")


def check_value(name: str, value: Any, rule: Rule) -> Any:
    """value after it is checked against rule. A whole float becomes an int, and a numpy scalar a Python value."""
    kind = rule.get("type", "any")
    if value is None:
        if "default" in rule and rule["default"] is None:
            return None
        raise ValueError(f"{name} needs a value")
    if hasattr(value, "item") and getattr(value, "ndim", 1) == 0:
        value = value.item()
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        value = int(value)
    allowed = types.get(kind)
    if allowed and (
        not isinstance(value, allowed) or (isinstance(value, bool) and kind in ("number", "integer"))
    ):
        raise ValueError(f"{name} must be {kind}, not {type(value).__name__}")
    if kind in ("number", "integer"):
        check_range(name, value, rule)
    if kind == "list" and any(isinstance(one, float) and not math.isfinite(one) for one in value):
        raise ValueError(f"{name} holds a value that is not a finite number")
    if kind == "list" and len(value) < rule.get("min_items", 0):
        raise ValueError(f"{name} holds {len(value)} items; it needs {rule['min_items']} or more")
    if kind == "image" and getattr(value, "ndim", 0) not in (2, 3):
        raise ValueError(f"{name} must be an image, not {type(value).__name__}")
    if rule.get("counts") and isinstance(value, Picture):
        raise ValueError(
            f"{name} must hold the raw counts of the detector, but this is a picture that a tool drew for the eye, so its grey levels measure nothing. Take the image with acquire.image or acquire.scan"
        )
    if rule.get("choices") and value not in rule["choices"]:
        raise ValueError(f"{name}={value!r} must be one of {', '.join(map(str, rule['choices']))}")
    return value


def check_args(where: str, args: dict[str, Any], rules: dict[str, Rule]) -> dict[str, Any]:
    """args checked against rules, with defaults filled in. where names the caller in each error."""
    unknown = sorted(set(args) - set(rules))
    if unknown:
        raise ValueError(
            f"{where} has no input {', '.join(unknown)}; it takes {', '.join(rules) or 'nothing'}"
        )
    done = {}
    for name, rule in rules.items():
        if name in args:
            done[name] = check_value(f"{where} {name}", args[name], rule)
        elif "default" in rule:
            done[name] = rule["default"]
        else:
            given = ", ".join(sorted(args)) or "nothing"
            raise ValueError(
                f"{where} needs {name}, but it was given {given}. Give {name} a default, or measure it inside "
                "the workflow, unless the request names it as an input"
            )
    return done
