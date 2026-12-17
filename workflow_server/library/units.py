"""Read lengths with units out of a plain request, so find_nodes can rank by fit and hand the agent inputs in metres."""

import re
from dataclasses import dataclass
from typing import Any

SCALE = {
    "nm": 1e-9,
    "nanometre": 1e-9,
    "nanometer": 1e-9,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
    "micron": 1e-6,
    "micrometre": 1e-6,
    "micrometer": 1e-6,
    "mm": 1e-3,
    "millimetre": 1e-3,
    "millimeter": 1e-3,
    "m": 1.0,
    "metre": 1.0,
    "meter": 1.0,
}
UNIT = re.compile(
    r"\s*(nm|nanomet(?:re|er)s?|um|µm|μm|microns?|micromet(?:re|er)s?|mm|millimet(?:re|er)s?|m|met(?:re|er)s?)\b",
    re.I,
)
NUMBER = re.compile(r"(?:(?<![\w.])[-+−])?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
JOIN = re.compile(r"\s*(?:by|x|×|to|up to|-|–|and|,)\s*", re.I)
SIZES = ("smallest_m", "largest_m")
BOX = ("width_m", "height_m", "x_m", "y_m")
KNOWN = SIZES + BOX


@dataclass
class Length:
    """One number in a request, with the scale of its unit, where it stands, and the input it names."""

    value: float
    scale: float | None
    start: int
    end: int
    label: str = ""

    @property
    def metres(self) -> float | None:
        """The length in metres. A bare 0 is 0 m, and another bare number is None."""
        return self.value * self.scale if self.scale is not None else (0.0 if self.value == 0 else None)


def scale(unit: str) -> float:
    """The metres in one of unit, which may be plural."""
    unit = unit.lower()
    return SCALE.get(unit) or SCALE[unit[:-1]]


def lengths(text: str) -> list[Length]:
    """Every length in the text, in order.

    A bare number takes the unit after it in "10-30 nm" or "2 by 2 um". A bare 0 is 0 m. Other bare numbers are not lengths."""
    found = []
    for number in NUMBER.finditer(text):
        unit = UNIT.match(text, number.end())
        found.append(
            Length(
                float(number.group().replace("−", "-")),
                scale(unit.group(1)) if unit else None,
                number.start(),
                unit.end() if unit else number.end(),
            )
        )
    share_units(text, found)
    label_by_words(text, found)
    label_points(text, found)
    return [one for one in found if one.metres is not None]


def share_units(text: str, found: list[Length]) -> None:
    """Give a bare number the unit of the next number, when a word such as "to" or "by" joins them."""
    for here, after in zip(found, found[1:]):
        if here.scale is None and after.scale is not None and JOIN.fullmatch(text[here.end : after.start]):
            here.scale = after.scale


def label_by_words(text: str, found: list[Length]) -> None:
    """Label a length x, y, width or height from the words next to it."""
    for before, here in zip([None, *found], found):
        lead, tail = text[: here.start], text[here.end :]
        axis = re.search(r"\b([xy])\s*[=:]?\s*$", lead, re.I)
        if axis and not (before and not lead[before.end : axis.start()].strip()):
            here.label = axis.group(1).lower()
        elif re.match(r"\s*(?:wide|in width)", tail, re.I) or re.search(r"width\s*(?:of)?\s*$", lead, re.I):
            here.label = "width"
        elif re.match(r"\s*(?:tall|high|in height)", tail, re.I) or re.search(
            r"height\s*(?:of)?\s*$", lead, re.I
        ):
            here.label = "height"


def label_points(text: str, found: list[Length]) -> None:
    """Label two unlabelled lengths written as a point, such as (2 um, 3 um), as x and y."""
    for first, second in zip(found, found[1:]):
        if (
            not (first.label or second.label)
            and re.search(r"\(\s*$", text[: first.start])
            and re.fullmatch(r"\s*,\s*", text[first.end : second.start])
            and re.match(r"\s*\)", text[second.end :])
        ):
            first.label, second.label = "x", "y"


def fill(text: str, slots: list[str]) -> dict[str, float]:
    """Lengths for the named inputs.

    A labelled length goes to its input. The rest go to sizes first, then to x and y. A square copies width to height."""
    return place(text, lengths(text), slots)[0]


def place(text: str, found: list[Length], slots: list[str]) -> tuple[dict[str, float], bool]:
    """The filled inputs, and whether height was copied from width rather than read."""
    out = {f"{one.label}_m": one.metres for one in reversed(found) if one.label and f"{one.label}_m" in slots}
    rest = [one.metres for one in found if not (one.label and f"{one.label}_m" in slots)]
    if "smallest_m" in slots and len(rest) >= 2:
        out["smallest_m"], out["largest_m"] = sorted(rest[:2])
        rest = rest[2:]
    for slot in BOX:
        if slot in slots and slot not in out and rest:
            out[slot] = rest.pop(0)
    copied = (
        "width_m" in out
        and "height_m" in slots
        and "height_m" not in out
        and bool(re.search(r"\bsquare\b", text, re.I))
    )
    if copied:
        out["height_m"] = out["width_m"]
    return out, copied


def fit(text: str, inputs: dict[str, Any]) -> dict[str, float] | None:
    """The inputs a workflow gets from the request, or None when its length inputs and the lengths do not match one to one.

    Every required length input must be filled. Every length in the request must be used. No length may be labelled
    for an input that the workflow lacks. An optional x_m and y_m count, because a request may give a stage point
    that a workflow can also default."""
    found = lengths(text)
    needed = [name for name, spec in inputs.items() if spec.get("unit") == "m" and "default" not in spec]
    if not found or any(name not in KNOWN for name in needed):
        return None
    slots = needed + [name for name in ("x_m", "y_m") if name in inputs and name not in needed]
    if any(one.label and f"{one.label}_m" not in slots for one in found):
        return None
    filled, copied = place(text, found, slots)
    return filled if set(needed) <= set(filled) and len(filled) - copied == len(found) else None
