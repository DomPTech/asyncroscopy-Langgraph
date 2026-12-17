"""The microscope roles on EDMORE's MCP server, whose own tools reach more of the microscope than asyncroscopy's commands."""

import math
import re
import tempfile
import uuid
from functools import partial
from pathlib import Path
from typing import Any

import tifffile
from fastmcp import FastMCP

from ..core.roles import ScopeError
from ..core.scope import Values
from .call_mcp_server import Link
from .mcp_scope import McpScope

EDMORE_TOOLS = {
    "acquire_image": {"size", "exposure_s", "save_tiff"},
    "set_optics": {"intensity", "defocus_nm", "spot_size"},
    "set_magnification": {"nominal"},
    "set_deflector": {"name", "x", "y", "relative"},
    "aperture": {"name", "action", "dx_um", "dy_um"},
    "move_stage": {"x_um", "y_um", "z_um", "alpha_deg", "relative"},
    "beam_control": {"beam_on"},
    "stem_mode": {"stem", "scan_field_nm"},
    "list_magnifications": set(),
    "microscope_status": set(),
}
DEFLECTORS = {
    "optics.beam_shift": ("beam_shift", "nm", 1e-9, ("x_m", "y_m")),
    "optics.image_shift": ("image_shift", "nm", 1e-9, ("x_m", "y_m")),
    "optics.beam_tilt": ("beam_tilt", "mrad", 1e-3, ("x_rad", "y_rad")),
}
NOT_IMAGING = "the microscope is in diffraction mode; this role needs imaging mode"


def is_edmore(link: Link) -> bool:
    """Whether the server has every EDMORE tool, with the arguments used here."""
    return all(
        name in link.offered and arguments <= set(link.offered[name].input_schema.get("properties") or {})
        for name, arguments in EDMORE_TOOLS.items()
    )


def open_scope(link: Link, device: str | None = None, scan_size: int | None = None) -> McpScope:
    """The scope that fits the server at the other end of link."""
    return (EdmoreScope if is_edmore(link) else McpScope)(link, device, scan_size=scan_size)


class EdmoreScope(McpScope):
    """EDMORE's tools, on top of any asyncroscopy commands that the same server has."""

    def __init__(
        self,
        link: Link | str | FastMCP,
        device: str | None = None,
        timeout: float = 60.0,
        scan_size: int | None = None,
    ) -> None:
        """Connect like McpScope, with a folder for the TIFF files that hold raw camera counts."""
        self.last_mode = "tem"
        self.folder = tempfile.TemporaryDirectory(prefix="workflow_server_", ignore_cleanup_errors=True)
        super().__init__(link, device, timeout, scan_size)

    def close(self) -> None:
        """Delete the TIFF folder and close the link."""
        self.folder.cleanup()
        super().close()

    def map_roles(self) -> None:
        """EDMORE's tools do the acting. A role that asyncroscopy's commands can read keeps that way to read it."""
        super().map_roles()
        self.move_both_tilts = self.acts.get("stage.move")
        self.acts.update(
            {
                "optics.focus": self._set_focus,
                "optics.intensity": self._set_intensity,
                "optics.magnification": self._magnify,
                "optics.fov": self._set_field,
                "aperture.c2": self._move_aperture,
                "stage.move": self._move_axes,
                "beam.blank": self._switch_beam,
            }
        )
        self.reads = {
            "optics.focus": lambda: {"defocus_m": self._status()["defocus_nm"] * 1e-9},
            "stage.move": self._read_axes,
            "beam.blank": lambda: {"blanked": self._status()["beam_blanked"]},
            **{role: partial(self._read_deflector, role) for role in DEFLECTORS},
            **self.reads,
            "optics.intensity": lambda: {"intensity": self._status()["intensity"]},
            "optics.magnification": self._read_magnification,
            "aperture.c2": self._read_aperture,
        }
        for role in DEFLECTORS:
            self.acts[role] = partial(self._set_deflector, role)
        if "place_beam" in self.commands:
            self.acts["beam.place"] = self._place_beam_in_stem
        if self.local:
            self.acts["acquire.image"] = self._photograph
        else:
            self.missing["acquire.image"] = (
                "the raw counts come as a file on the server's computer, which is not this one"
            )

    def _act(self, tool: str, /, **args: Any) -> Values:
        """Call a tool that acts, and give no values back."""
        self.call(tool, args, acts=True)
        return {}

    def _status(self) -> dict[str, Any]:
        """EDMORE's microscope_status."""
        return self.call("microscope_status")

    def _set_focus(self, defocus_m: float) -> Values:
        """Set the defocus."""
        return self._act("set_optics", defocus_nm=defocus_m * 1e9)

    def _set_intensity(self, intensity: float) -> Values:
        """Set the intensity."""
        return self._act("set_optics", intensity=intensity)

    def _set_deflector(self, role: str, **values: float) -> Values:
        """Set the deflector of a role, in its own unit."""
        deflector, _, size, (x, y) = DEFLECTORS[role]
        return self._act(
            "set_deflector", name=deflector, x=values[x] / size, y=values[y] / size, relative=False
        )

    def _read_deflector(self, role: str) -> Values:
        """Read the deflector of a role, in SI units."""
        deflector, unit, size, names = DEFLECTORS[role]
        return {name: value * size for name, value in zip(names, self._status()[f"{deflector}_{unit}"])}

    def _magnify(self, magnification: float) -> Values:
        """Set the nominal magnification nearest to the one asked for."""
        steps = [step["nominal"] for step in self.call("list_magnifications") if isinstance(step, dict)]
        if not steps:
            raise ScopeError(NOT_IMAGING)
        return self._act("set_magnification", nominal=min(steps, key=lambda step: abs(step - magnification)))

    def _read_magnification(self) -> Values:
        """Read the nominal magnification."""
        status = self._status()
        if "magnification" not in status:
            raise ScopeError(NOT_IMAGING)
        return {"magnification": status["magnification"]["nominal"]}

    def _c2_um(self) -> list[float]:
        """The C2 aperture's position in micrometres. Raises ScopeError when it is not inserted."""
        c2 = self._status()["apertures"]["C2"]
        if "position_um" not in c2:
            raise ScopeError(f"the C2 aperture has no position: {c2.get('error', 'it is not inserted')}")
        return c2["position_um"]

    def _move_aperture(self, x_m: float, y_m: float) -> Values:
        """Move the C2 aperture to x_m, y_m."""
        x_um, y_um = self._c2_um()
        return self._act("aperture", name="C2", action="move", dx_um=x_m * 1e6 - x_um, dy_um=y_m * 1e6 - y_um)

    def _read_aperture(self) -> Values:
        """Read the C2 aperture's position."""
        x_um, y_um = self._c2_um()
        return {"x_m": x_um * 1e-6, "y_m": y_um * 1e-6}

    def _switch_beam(self, blanked: bool) -> Values:
        """Blank or unblank the beam."""
        return self._act("beam_control", beam_on=not blanked)

    def _move_axes(self, **axes: float | None) -> Values:
        """Move to the axes given. EDMORE's own tool has no beta tilt, so a move with beta needs asyncroscopy's."""
        if axes["b_rad"] is not None:
            if self.move_both_tilts is None:
                raise ScopeError("the server's move_stage has no beta tilt; nothing moved")
            return self.move_both_tilts(**axes)
        given = {f"{axis}_um": axes[f"{axis}_m"] * 1e6 for axis in "xyz" if axes[f"{axis}_m"] is not None}
        if axes["a_rad"] is not None:
            given["alpha_deg"] = math.degrees(axes["a_rad"])
        return self._act("move_stage", **given, relative=False) if given else {}

    def _read_axes(self) -> Values:
        """Read the stage. EDMORE reports no beta tilt, so b_rad is None."""
        stage = self._status()["stage"]
        position = {f"{axis}_m": stage[f"{axis}_um"] * 1e-6 for axis in "xyz"}
        return {**position, "a_rad": math.radians(stage["alpha_deg"]), "b_rad": None}

    def mode(self) -> str:
        """The optical mode, tem or stem."""
        if "get_parameters" not in self.commands:
            return self.last_mode
        return "stem" if str(self.command("get_parameters").get("optical_mode")).lower() == "stem" else "tem"

    def _change_mode(self, mode: str) -> None:
        """Switch to the optical mode tem or stem."""
        self._act("stem_mode", stem=mode == "stem")
        self.last_mode = mode

    def _light(self) -> Values:
        """The spot size and intensity, to set them back later."""
        status = self._status()
        return {"spot_size": status["spot_size"], "intensity": status["intensity"]}

    def _set_light(self, light: Values) -> None:
        """Set the spot size and intensity."""
        self._act("set_optics", **light)

    def _set_field(self, fov_m: float) -> Values:
        """Set the STEM scan field."""
        self.enter("stem")
        return self._act("stem_mode", stem=True, scan_field_nm=fov_m * 1e9)

    def _place_beam_in_stem(self, x: float, y: float) -> Values:
        """Switch to STEM and place the beam."""
        self.enter("stem")
        return self._place_beam(x, y)

    def _photograph(self, size: int, exposure_s: float) -> Values:
        """Take a camera image. Its raw counts come through a TIFF file on this computer."""
        self.enter("tem")
        path = Path(self.folder.name) / f"{uuid.uuid4().hex}.tiff"
        asked = {"size": size, "exposure_s": exposure_s, "save_tiff": str(path)}
        facts = self.call("acquire_image", asked, acts=True, seconds=2 * exposure_s)
        if not path.exists():
            raise ScopeError(
                f"acquire_image did not leave its raw counts at {path}; the server must run on this computer"
            )
        with tifffile.TiffFile(path) as file:
            page = file.pages[0]
            image = page.asarray()
            about = str(page.tags["FEI_TITAN"].value) if "FEI_TITAN" in page.tags else ""
        path.unlink(missing_ok=True)
        if "pixel_size_nm" not in facts:
            raise ScopeError(NOT_IMAGING)
        if image.shape != (size, size):
            raise ScopeError(
                f"asked for {size} x {size} pixels, but the camera gave {' x '.join(map(str, image.shape))}"
            )
        written = re.search(r"<PixelSize>\s*<X>([^<]+)</X>", about)
        return {
            "image": image,
            "pixel_m": float(written[1]) if written else facts["pixel_size_nm"] * 1e-9,
            "key": "",
        }
