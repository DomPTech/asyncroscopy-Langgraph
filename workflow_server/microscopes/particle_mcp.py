"""Local STEM particle workflow for notebook 04. No benchmark ground truth required."""

import json
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..authoring.notebook import Trial
from ..core.roles import ScopeError
from ..core.scope import Values
from ..export.challenge import find_particles_inputs, find_particles_result
from ..graph.graph import why_not
from ..library.library import Library
from .mcp_scope import McpScope


class TwinScan(McpScope):
    """The particle simulator over MCP. McpScope learns its fixed scan size from the first scan."""

    def _do(self, role: str, args: Values) -> Values:
        """Do a scan or a field of view change. Refuse every other role."""
        if role not in ("acquire.scan", "optics.fov"):
            raise ScopeError(f"Only STEM scan and field of view changes are allowed here. Got {role}")
        return super()._do(role, args)


def connect_twin(url: str, tiled: str) -> TwinScan:
    """Connect to the particle simulator on this computer. Ask the person when the server does not say it simulates."""
    scope = TwinScan(url, tiled=tiled, timeout=180)
    if scope.simulated is False or not scope.local:
        scope.close()
        raise ScopeError("Use the local simulated microscope endpoint.")
    if scope.simulated is None and "twin" not in str(scope.device).lower():
        # Older servers may publish only generic device identifiers.
        if (
            input(
                f"Device {scope.device} at {url} does not advertise simulation. Type TWIN only if you started the particle simulator here: "
            )
            != "TWIN"
        ):
            scope.close()
            raise ScopeError("Simulator identity unconfirmed.")
    return scope


def prepare_scan(library: Library, url: str, tiled: str) -> None:
    """Change find_particles in library for the simulator, which has no beam controls, and check that it can run there."""
    with closing(connect_twin(url, tiled)) as scope:
        spec = library.spec("find_particles_reference")
        # The particle twin provides an illuminated simulated detector without beam controls.
        del spec["nodes"]["lit"]
        spec["edges"] = [[a, "here" if b == "lit" else b] for a, b in spec["edges"] if a != "lit"]
        spec["restore"].remove("beam.blank")
        spec["inputs"]["detector"]["default"] = "haadf"
        spec["description"] = "Find particles in one HAADF scan on the simulated stage."
        if getattr(scope, "native_field", False):
            field = scope._receive("get_fov", ["value"])["value"]
            spec["inputs"]["half_m"]["default"] = field / 2
            spec["inputs"]["size"]["default"] = 512  # SCAN default, checked against actual image
            spec["inputs"]["dwell_s"]["default"] = scope._receive("get_dwell_time", ["value"])["value"]
            spec["nodes"]["scan"]["with"]["fov_m"] = "{2 * inputs.half_m}"
            spec["nodes"]["fine"]["with"]["ok"] = (
                "{2 * inputs.half_m / inputs.size <= inputs.smallest_m / 2.5}"
            )
            spec["restore"].remove("optics.fov")
        library.delete("find_particles_reference")
        library.create(
            spec, "Pass diameter and aspect ranges unchanged. Use scan pixel size. No official score."
        )
        problem = why_not(library.workflow("find_particles_reference"), scope, None)
        if problem:
            details = [
                scope.missing[r]
                for r in library.workflow("find_particles_reference").roles()
                if r in scope.missing
            ]
            raise ScopeError(" ".join([problem, *details]))
        print("STEM tools available on", scope.device, "at", url)


@dataclass
class ScanTrial(Trial):
    """One scan of the particle simulator. It has no reference positions, so it never passes."""

    positions: list | None = None

    @property
    def passed(self) -> bool:
        """Always False: there is no reference to pass against."""
        return False

    def reasons(self) -> list[str]:
        """What the scan found, and why it has no score."""
        return [
            self.problem or f"Returned {len(self.positions)} candidate positions.",
            "Simulated STEM scan. No reference positions supplied. No F1 score.",
        ]

    def report(self, folder: Path) -> None:
        """Print the reasons, and save the positions in folder when the scan ran."""
        print(*self.reasons(), sep="\n")
        if self.executed:
            path = folder / "positions_nm.json"
            path.write_text(json.dumps({"positions_nm": self.positions}, indent=2, allow_nan=False))
            print("First five [x, y] in nm", self.positions[:5])
            print(path.resolve())


def scan_trial(
    library: Library,
    name: str,
    url: str,
    tiled: str,
    params: dict[str, Any],
    previous: ScanTrial | None = None,
) -> ScanTrial:
    """Run the workflow name on the simulator once, and keep the positions it found."""
    trial = ScanTrial("find_particles", (1,))
    trial.runs.append(dict(seed=1, initial={"connection": "MCP", "mode": "STEM", **params}, error=""))
    try:
        workflow = library.workflow(name).check()
        trial.code = workflow.hash().encode()
        if previous and previous.code == trial.code:
            raise ValueError("Repair did not change the workflow.")
        if getattr(library, "independent_imaging", False):
            library.validate(workflow.spec)
        elif (
            not any(w.name == "find_particles_reference" for w in workflow.tree())
            or workflow.agents()
            or workflow.outside()
        ):
            raise ValueError("Call find_particles_reference without other agents or external tools.")
        with closing(connect_twin(url, tiled)) as scope:
            record = workflow.run(scope, find_particles_inputs(params))
        if record["status"] != "done":
            raise RuntimeError(record["error"])
        outputs = record["outputs"]
        trial.positions = find_particles_result(outputs)["positions_nm"]
        if outputs["count"] != len(trial.positions):
            raise ValueError("The count does not match the returned positions.")
    except Exception as exc:
        trial.problem = f"MCP execution failed ({exc})."
        trial.runs[0]["error"] = trial.problem
    return trial
