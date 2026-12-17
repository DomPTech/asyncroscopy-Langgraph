"""Notebook 04's isolated, graph-only authoring workspace."""

import json
from contextlib import closing
from pathlib import Path
from typing import Literal

from fastmcp import FastMCP

from ..core.expressions import expressions_in, references
from ..core.roles import NodeKind, roles
from ..library import node_cards
from ..library.library import Drafts, Library
from . import authoring

ANALYSIS = {
    "calculate",
    "check",
    "column",
    "contrast",
    "grid",
    "image_shift",
    "stage_matrix",
    "to_stage",
    "keep",
    "filter_image",
    "image_math",
    "image_stat",
    "threshold",
    "components",
    "watershed",
    "region_properties",
    "register_images",
}
PARAMS = {"smallest_m", "largest_m", "aspect_low", "aspect_high"}
MANUAL = """Use one JSON graph with name, description, inputs, nodes, edges, outputs and restore.
Each input is a rule such as {"type":"number","unit":"m"}. Nodes are a dictionary keyed by your
node IDs. Use {"read":"role"}, {"act":"role","with":{...}} or {"step":"name","with":{...}}.
Use "{inputs.key}" and "{node_id.output}" for expressions, including inside lists and dictionaries.
Available math includes min, max, int, round, abs, sqrt, len and arithmetic. A conditional is
"{a if condition else b}". Edges are pairs ["start","first"], ["first","next"], ["next","end"].
Branch with {"from":"a","when":"a.value > 3","to":"b","otherwise":"c"}. Bound loops with max_visits.
Outputs map names to expressions. Restore is a list of setting roles to put back even on error.
Use find_nodes for the exact ports. Check or create the complete graph, then patch by replacing
changed nodes and all changed edges. The notebook executes the saved graph separately."""


class DesignLibrary(Drafts):
    independent_imaging = True

    def is_shipped(self, name: str) -> bool:
        """This private in-memory draft library has no shipped entries to protect."""
        return False

    def __init__(self, mode, mcp=False, native=None):
        super().__init__(Library(":memory:", seed=False))
        self.mode, self.mcp, self.native = mode, mcp, native
        if mode not in ("TEM", "STEM", "TEM_STEM") or (mcp and mode != "STEM"):
            raise ValueError("Select TEM, STEM or TEM_STEM. MCP supports STEM here.")
        self.actions = set()
        if "TEM" in mode.split("_"):
            self.actions.update(["acquire.image", "optics.magnification", "optics.intensity"])
        if "STEM" in mode.split("_"):
            self.actions.add("acquire.scan")
            if not native:
                self.actions.add("optics.fov")
        if not mcp:
            self.actions.update(["beam.blank", "stage.move"])
        self.reads = {"stage.move"} | {k for k in self.actions if roles[k].can_read}

    def catalog(self):
        cards = {k: node_cards.step_card(k) for k in sorted(ANALYSIS)}
        for k in sorted(self.reads | self.actions):
            card = node_cards.role_card(roles[k])
            if k not in self.actions:
                card.pop("act_with", None)
                card.pop("act_gives", None)
            if k == "acquire.scan" and self.native:
                card["fixed"] = self.native
            cards[k] = card
        return cards

    def validate(self, spec):
        if set(spec.get("inputs", {})) != PARAMS or not {"found", "count"} <= set(spec.get("outputs", {})):
            raise ValueError("Use the four requested inputs and return found and count.")
        if set(spec.get("restore", [])) - (self.actions & self.reads):
            raise ValueError("Restore only available settings.")
        allowed = {"step": ANALYSIS, "act": self.actions, "read": self.reads}
        actions = set()
        for key, node in spec["nodes"].items():
            kinds = set(node) & set(NodeKind)
            if len(kinds) != 1:
                raise ValueError(f"{key} needs exactly one operation")
            kind = kinds.pop()
            op = node[kind]
            if op not in allowed.get(kind, set()):
                raise ValueError(f"Unavailable {kind} for {key}. Use find_nodes.")
            if kind != "act":
                continue
            actions.add(op)
            args = node.get("with", {})
            if "survey_mode" in args:
                raise ValueError("Acquire the selected images explicitly.")
            if op == "stage.move" and set(args) - {"x_m", "y_m"}:
                raise ValueError("Only XY survey moves are available.")
            if op == "acquire.scan":
                if not {"size", "fov_m", "dwell_s"} <= args.keys():
                    raise ValueError("Specify scan size, fov_m and dwell_s.")
                if self.native and any(args.get(k) != v for k, v in self.native.items()):
                    raise ValueError(f"The native scan requires {self.native}")
            if op == "acquire.image" and not {"size", "exposure_s"} <= args.keys():
                raise ValueError("Specify camera size and exposure_s.")
        required = set()
        if "TEM" in self.mode.split("_"):
            required.update(["acquire.image", "optics.magnification"])
        if "STEM" in self.mode.split("_"):
            required.add("acquire.scan")
        if required - actions:
            raise ValueError(f"Missing controls for {self.mode}: {sorted(required - actions)}")
        modified = actions & self.reads
        if "acquire.scan" in actions and not self.native:
            modified.add("optics.fov")
        if modified - set(spec.get("restore", [])):
            raise ValueError(
                f"Add these settings to restore: {sorted(modified - set(spec.get('restore', [])))}"
            )

        def dependencies(value):
            pending, seen = [value], set()
            while pending:
                for expr in expressions_in(pending.pop()):
                    for source, path, _ in references(expr):
                        key = (source, path[0] if path else "")
                        if key in seen:
                            continue
                        seen.add(key)
                        if source in spec["nodes"]:
                            pending.append(spec["nodes"][source].get("with", {}))
            return seen

        nodes = spec["nodes"]
        found = dependencies(spec["outputs"]["found"])
        for role in required & {"acquire.image", "acquire.scan"}:
            if not any((key, "image") in found for key, node in nodes.items() if node.get("act") == role):
                raise ValueError(f"Use pixels from {role} in the returned detections.")
        if not self.native:
            controls = [
                node.get("with", {})
                for node in nodes.values()
                if node.get("act") in ("acquire.scan", "optics.magnification", "acquire.image", "optics.fov")
            ]
            if not dependencies(controls) & {("inputs", "smallest_m"), ("inputs", "largest_m")}:
                raise ValueError("Plan acquisition from the requested diameter range.")


class SegmentationLibrary(DesignLibrary):
    """Keep the reference geometry immutable while the model authors the image processing."""

    operations = {
        "filter_image",
        "image_math",
        "image_stat",
        "threshold",
        "components",
        "watershed",
        "region_properties",
        "calculate",
    }

    def catalog(self):
        return {k: node_cards.step_card(k) for k in sorted(self.operations)}

    def compose(self, name, spec):
        source = Path(__file__).parents[1] / "library/workflows/stem" / "find_particles_reference.json"
        graph = json.loads(source.read_text(encoding="utf-8"))
        graph["name"] = name
        graph["description"] = (
            spec.get("description") or "Model segmentation on a registered particle survey."
        )
        nodes = graph["nodes"]
        del nodes["measure"]
        nodes["diameters"] = {
            "step": "particle_diameters",
            "with": {
                "found": "{measure.found}",
                "pixel_m": "{scan.pixel_m}",
                "least_aspect": "{inputs.aspect_low}",
            },
        }
        nodes["place"]["with"]["tiles"] = ["{diameters.found}"]
        parts = spec.get("nodes") or {}
        if set(parts) & set(nodes) or any(
            n.get("step") not in self.operations or set(n) - {"step", "with"} for n in parts.values()
        ):
            raise ValueError("Supply only segmentation steps. The survey and positioning are fixed.")
        if not parts or list(parts)[-1] != "measure" or parts["measure"]["step"] != "region_properties":
            raise ValueError("End with a region_properties node named measure.")
        if parts["measure"].get("with", {}).get("pixel_m") != "{scan.pixel_m}":
            raise ValueError("Use the measured scan.pixel_m for region_properties.")
        nodes["scan"]["with"]["survey_mode"] = self.mode
        nodes["register"]["with"]["before"] = None
        nodes["register"]["with"]["turn"] = graph["inputs"]["turn"]["default"]
        for key in ("mode", "reference", "turn", "strength"):
            graph["inputs"].pop(key)
        nodes["pick"]["with"]["ranges"]["diameter_m"] = ["{inputs.smallest_m}", "{inputs.largest_m}"]
        nodes.update(parts)
        order = [
            "start",
            "fine",
            "lit",
            "here",
            "scan",
            "register",
            *parts,
            "diameters",
            "place",
            "pick",
            "end",
        ]
        graph["edges"] = [list(pair) for pair in zip(order, order[1:])]
        graph["outputs"] = {k: graph["outputs"][k] for k in ("found", "count")}
        return graph

    def validate(self, spec):
        keys = [edge[1] for edge in spec["edges"]]
        segment = keys[keys.index("register") + 1 : keys.index("diameters")]
        parts = {key: spec["nodes"][key] for key in segment}
        if spec != self.compose(spec["name"], {"nodes": parts, "description": spec["description"]}):
            raise ValueError("Only segmentation may change.")
        seen = set()
        pending = ["measure"]
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key)
            for expr in expressions_in(parts[key]["with"]):
                for source, path, _ in references(expr):
                    if source in parts:
                        pending.append(source)
                    elif source == "scan" and path and path[0] == "image":
                        seen.add("scan")
        if "scan" not in seen:
            raise ValueError("Derive the measured labels from scan.image.")


def design_library(mode, twin, tiled):
    if "url" not in twin:
        return SegmentationLibrary(mode) if mode in ("TEM_STEM", "STEM") else DesignLibrary(mode)
    from ..microscopes.particle_mcp import connect_twin

    with closing(connect_twin(twin["url"], tiled)) as scope:
        native = None
        if getattr(scope, "native_field", False):
            native = dict(
                size=512,
                detector="haadf",
                fov_m=scope._receive("get_fov", ["value"])["value"],
                dwell_s=scope._receive("get_dwell_time", ["value"])["value"],
            )
        if "acquire.scan" not in scope.acts:
            raise ValueError("The twin does not expose a compatible scan role.")
        return DesignLibrary(mode, mcp=True, native=native)


def design_server(library, name):
    server = FastMCP("Image workflow design")

    @server.tool()
    def find_nodes(query: str = "") -> dict:
        """List allowed operation names or provide full signatures for space-separated names."""
        cards = library.catalog()
        names = query.replace(",", " ").split()
        return {"available": list(cards), "details": [cards[k] for k in names if k in cards]}

    @server.tool()
    def view_workflow(name: str, part: str = "") -> dict:
        """Read write_a_workflow for syntax or inspect your own saved graph."""
        if name == authoring.manual_name:
            return {"guide": MANUAL}
        return authoring.view(library, name, part)

    expected = name
    pending = {}

    @server.tool()
    def draft_workflow(
        spec: dict,
        action: Literal["stage", "check", "create", "patch", "save"] = "save",
        name: str = expected,
        guide: str = "",
        reason: str = "",
    ) -> dict:
        """Stage graph fragments, then save. Stage merges nodes by ID. Send all edges together.
        Only a validated create, save or patch writes a runnable workflow."""
        try:
            if action == "save":
                action = "patch" if library.latest(expected) else "create"
            if name != expected:
                raise ValueError(f"Use check, create or patch for {expected}")
            spec = authoring.read_spec(spec, name)
            if action == "stage" or pending:
                for key, value in spec.items():
                    if key in {"inputs", "nodes", "outputs"} and isinstance(value, dict):
                        pending.setdefault(key, {}).update(value)
                    else:
                        pending[key] = value
                if action == "stage":
                    return {
                        "saved": False,
                        "staged": list(pending.get("nodes", {})),
                        "next": "Submit only the next small fragment and wait for confirmation. When all nodes are staged, save with edges and outputs.",
                    }
                spec = dict(pending)
            if isinstance(library, SegmentationLibrary):
                spec = library.compose(name, spec)
                if library.latest(name):
                    for old in library.spec(name)["nodes"].keys() - spec["nodes"].keys():
                        spec["nodes"][old] = None
            library.validate(library.merged(name, spec) if library.latest(name) else spec)
            reply = authoring.manage(library, action, name, spec, guide or None, reason)
            if reply.get("ok") and action != "check":
                pending.clear()
            return reply
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            return authoring.fail(str(exc), "Review find_nodes and correct the draft.")

    return server


def design_request(library, name):
    if isinstance(library, SegmentationLibrary):
        return f"""Design a reusable {library.mode} workflow named {name}. Author only the segmentation.
The server fixes the initial survey, registration, single STEM scan, diameter measurement, coordinate conversion and range filters.
After segmentation the server estimates volume-equivalent diameter for rods and uses area diameter for compact regions.
You get scan.image (raw HAADF), scan.pixel_m, inputs.smallest_m, inputs.largest_m, inputs.aspect_low and
inputs.aspect_high. Find particles including faint, touching and elongated objects on an uneven background.
Choose the segmentation strategy and its parameters yourself. Use find_nodes to check operation signatures.
Submit draft_workflow with action save and spec containing a description and an ordered nodes dictionary.
Each node has only step and with. Use expressions such as "{{scan.image}}" and "{{scan.pixel_m}}".
The last node must be named measure and use region_properties with the calibrated scan.pixel_m.
The server connects your steps in submission order. Do not supply edges, acquisition or positioning.
Use action stage for small fragments if needed. A revision must supply all segmentation nodes in order.
Explain your strategy in guide. Check the save result. Only the external scorer can verify success."""
    region = "the 6 micrometre square centered on the initial stage readback"
    if library.mcp:
        region = "the current simulated field without moving the stage"
    settings = (
        "The server fixes these acquisition settings. Use them exactly: " + json.dumps(library.native)
        if library.native
        else "Determine magnification or scan field width and sampling from the "
        "requested diameter range at run time. Choose acquisition settings and check calibrated sampling."
    )
    positioning = """Follow these measurement constraints and explain your decisions in the guide.
1. Anchor the coordinate origin with a specimen survey at the starting stage and optics before changing fields.
2. Calculate whether one field can cover the search area with enough pixels across the smallest particle.
Choose and justify the sampling requirement. Verify it using the acquired pixel size and image dimensions.
3. Minimize stage moves. Use one field when sufficient. If tiling is necessary, verify actual tile centres
from overlapping images rather than assuming requested positions were reached.
4. Separate stage command calibration from specimen distances. Do not rescale calibrated pixel distances
by a stage motion gain. Apply measured offsets to the correct image centre, accounting for axes and sign.
5. Independently validate registration before reporting positions. Check image alignment against a
second observation or independent image evidence, not just one match score. Reject unreliable placement."""
    if library.mcp:
        positioning = (
            "Use the initial scan as the local origin and respect the fixed field and available roles."
        )
    return f"""Design a reusable {library.mode} workflow named {name} for {region}.
Find particles by equivalent diameter and long/short aspect ratio. Use four numeric inputs
smallest_m, largest_m, aspect_low, aspect_high. Return found (list with stage_x_m and stage_y_m
in metres in the initial stage frame) and count. {settings}
Choose and justify your own acquisition plan, segmentation, measurement, filtering, coordinate
conversion and coverage strategy. Restore changed settings, including optics.fov for adjustable scans.
{positioning}
Use only observed pixels, readbacks and calibrated metadata. No hidden constants or simulator truth.
Use view_workflow with name write_a_workflow for syntax, and find_nodes for available operations.
In TEM select a magnification and camera size and exposure. In STEM select field width, scan size
and dwell time where adjustable. In TEM_STEM use both views and account for changes of image origin.
Keep the requested size and aspect ranges as graph inputs. Use the returned pixel calibration.
Work incrementally. Do not plan the entire graph before submitting the first fragment.
For a new workflow, immediately call draft_workflow with name {name}, action stage, and ONLY the input
rules and first read node. Stop there and wait for the server reply. Then submit ONE small fragment
per turn (at most four nodes), waiting for confirmation each time. Keep each response under 1000 tokens.
Inputs, nodes and outputs merge by key. Finish with action save,
all edges, restore and a brief guide explaining your choices. A repair can patch individual nodes. Check the tool response and correct any
draft errors until it confirms a saved graph. A check alone does not save a graph. The notebook executes the graph without a model."""


def save_design(folder: Path, library, name, talk, label):
    """Record the proposed graph and the model's tool requests, never the provider configuration."""
    if not library.latest(name):
        errors = [c["reply"] for c in talk["calls"] if c["tool"] == "draft_workflow"]
        detail = errors[-1][:650] if errors else talk["stopped"]
        raise RuntimeError(f"No graph was saved. Last draft result: {detail}")
    spec = library.spec(name)
    library.validate(spec)
    evidence = dict(
        model=talk["model"],
        request=talk["task"],
        tools=library.catalog(),
        calls=[{k: call[k] for k in ("turn", "tool", "arguments")} for call in talk["calls"]],
        guide=library.latest(name)["guide"],
        graph=spec,
        graph_hash=library.workflow(name).hash(),
    )
    (folder / f"{label}.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return spec


def repair_hint(trial, graph):
    """Pass node identities only. Raw errors may contain simulator or connection details."""
    if trial.executed:
        return "The graph completed but failed verification. Reconsider sampling, segmentation and coordinate calibration."
    failed = {key for key in graph["nodes"] for run in trial.runs if f"node {key}:" in run.get("error", "")}
    if failed:
        return "Execution failed at these nodes: " + ", ".join(sorted(failed))
    return "Check graph execution, device capabilities and input contracts."
