"""Local STEM particle workflow for notebook 04. No benchmark ground truth required."""
import json
from contextlib import closing
from dataclasses import dataclass

from .challenge import find_particles_inputs, find_particles_result
from .graph import why_not
from .mcp_scope import McpScope
from .notebook import Trial
from .roles import ScopeError


class TwinScan(McpScope):
    def _map_asyncroscopy(self):
        self.native_field = self.device == "DigitalTwinParticles" and "set_imsize" not in self.commands
        if self.native_field:
            self.commands.pop("get_image_shift", None)
            self.commands.pop("set_image_shift", None)
        super()._map_asyncroscopy()
        if self.native_field and self.tiled:
            self.missing.pop("acquire.scan", None)
            self._offer("acquire.scan", ["acquire_scanned_image", "get_fov", "get_dwell_time"], self._native_field_scan)

    def _native_field_scan(self, size, dwell_s, fov_m, detector):
        field = self._receive("get_fov", ["value"])["value"]
        dwell = self._receive("get_dwell_time", ["value"])["value"]
        if abs(field-fov_m)>1e-5*field or abs(dwell-dwell_s)>1e-5*dwell:
            raise ScopeError("Scan settings changed. Restart from section 2.")
        key = self.call(self.commands["acquire_scanned_image"], {"detector_list":[detector]}, acts=True)
        image, facts = self._saved(key)
        if image.shape != (size,size) or str(facts.get("detector","")).lower() != detector.lower():
            raise ScopeError(f"Unexpected detector or dimensions for {key}: {image.shape}, {facts.get('detector')}")
        print(key, image.shape, "field (nm)", round(field*1e9,4))
        return dict(image=image, pixel_m=field/image.shape[1], key=key,
                    metadata=dict(fov_m=field,dwell_s=dwell,detector=detector,size=size))

    def _do(self, role, args):
        if role not in ("acquire.scan", "optics.fov"):
            raise ScopeError(f"Only STEM scan and field of view changes are allowed here. Got {role}")
        return super()._do(role, args)


def connect_twin(url, tiled):
    scope = TwinScan(url, tiled=tiled, timeout=180)
    if scope.simulated is False or not scope.local:
        scope.close()
        raise ScopeError("Use the local simulated microscope endpoint.")
    if scope.simulated is None and "twin" not in str(scope.device).lower():
        # Older servers may publish only generic device identifiers.
        if input(f"Device {scope.device} at {url} does not advertise simulation. Type TWIN only if you started the particle simulator here: ") != "TWIN":
            scope.close()
            raise ScopeError("Simulator identity unconfirmed.")
    return scope


def prepare_scan(library, url, tiled):
    with closing(connect_twin(url, tiled)) as scope:
        spec = library.spec("find_particles")
        # The particle twin provides an illuminated simulated detector without beam controls.
        del spec["nodes"]["lit"]
        spec["edges"] = [[a, "here" if b == "lit" else b] for a, b in spec["edges"] if a != "lit"]
        spec["restore"].remove("beam.blank")
        spec["inputs"]["detector"]["default"] = "haadf"
        spec["description"] = "Find particles in one HAADF scan on the simulated stage."
        if getattr(scope,"native_field",False):
            field = scope._receive("get_fov", ["value"])["value"]
            spec["inputs"]["half_m"]["default"] = field/2
            spec["inputs"]["size"]["default"] = 512  # SCAN default, checked against actual image
            spec["inputs"]["dwell_s"]["default"] = scope._receive("get_dwell_time", ["value"])["value"]
            spec["nodes"]["scan"]["with"]["fov_m"] = "{2 * inputs.half_m}"
            spec["nodes"]["fine"]["with"]["ok"] = "{2 * inputs.half_m / inputs.size <= inputs.smallest_m / 2.5}"
            spec["restore"].remove("optics.fov")
        library.delete("find_particles")
        library.create(spec, "Pass diameter and aspect ranges unchanged. Use scan pixel size. No official score.")
        problem = why_not(library.workflow("find_particles"), scope, None)
        if problem:
            details = [scope.missing[r] for r in library.workflow("find_particles").roles() if r in scope.missing]
            raise ScopeError(" ".join([problem, *details]))
        print("STEM tools available on", scope.device, "at", url)


@dataclass
class ScanTrial(Trial):
    positions: list | None = None

    @property
    def passed(self):
        return False

    def reasons(self):
        return [self.problem or f"Returned {len(self.positions)} candidate positions.",
                "Simulated STEM scan. No reference positions supplied. No F1 score."]

    def report(self, folder):
        print(*self.reasons(), sep="\n")
        if self.executed:
            path = folder / "positions_nm.json"
            path.write_text(json.dumps({"positions_nm": self.positions}, indent=2, allow_nan=False))
            print("First five [x, y] in nm", self.positions[:5])
            print(path.resolve())


def scan_trial(library, name, url, tiled, params, previous=None):
    trial = ScanTrial("find_particles", (1,))
    trial.runs.append(dict(seed=1, initial={"connection": "MCP", "mode": "STEM", **params}, error=""))
    try:
        workflow = library.workflow(name).check()
        trial.code = workflow.hash().encode()
        if previous and previous.code == trial.code:
            raise ValueError("Repair did not change the workflow.")
        if not any(w.name == "find_particles" for w in workflow.tree()) or workflow.agents() or workflow.outside():
            raise ValueError("Call find_particles without other agents or external tools.")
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
