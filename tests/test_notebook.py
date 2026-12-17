"""Notebook regression tests use no network, microscope or API key."""

import ast
import asyncio
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from workflow_server import Model
from workflow_server.authoring import notebook
from workflow_server.authoring.notebook import Trial, explain
from workflow_server.settings import from_raw


def test_the_scorer_judges_against_each_tasks_limit():
    assert not explain("tem_autofocus", {"defocus_nm": 800}, {"defocus_nm": 50})[1]
    assert not explain("raster_count", {}, {"true": 200, "count": 0, "relative_error": 1})[1]
    reason, within, _ = explain("eucentric_height", {"start_um": 14.8}, {"end_um": 29.8})
    assert not within and "wrong sign" in reason


def test_a_proof_needs_every_seed_clean_and_one_challenging():
    run = {
        "seed": 1,
        "initial": {},
        "official": True,
        "within": True,
        "challenging": True,
        "seconds": 3.0,
        "error": "",
        "reason": "",
        "measured": {"defocus_nm": 5},
    }

    def trial(**broken):
        return Trial(
            "tem_autofocus",
            (1, 2, 3),
            b"x",
            [{**run, "seed": s, **(broken if s == 2 else {})} for s in (1, 2, 3)],
        )

    assert notebook.verdict(trial()).proven
    for broken in ({"error": "RuntimeError()"}, {"within": False}, {"official": False}):
        assert not notebook.verdict(trial(**broken)).proven, broken
    calm = Trial(
        "tem_autofocus", (1, 2, 3), b"x", [{**run, "seed": s, "challenging": False} for s in (1, 2, 3)]
    )
    assert "within tolerance" in notebook.verdict(calm).problems[0]


def test_a_repair_without_change_cannot_reuse_a_pass(monkeypatch, tmp_path):
    monkeypatch.setattr(notebook, "assemble", lambda *args: ("same", None))
    first = Trial("find_particles", (1,), b"same")
    second = notebook.evaluate(
        None, None, SimpleNamespace(latest=lambda name: True), first.task, "c", [1], first
    )
    assert not second.passed and "did not change" in second.problem
    second.report(tmp_path)
    assert not (tmp_path / "frozen").exists()


@pytest.mark.parametrize(
    "task, mode",
    [("tem_autofocus", ""), ("eucentric_height", ""), *(("find_particles", m) for m in ("TEM_STEM", "STEM", "TEM"))],
)
def test_the_notebook_repairs_once(monkeypatch, tmp_path, task, mode):
    path = next((Path(__file__).resolve().parents[1] / "notebooks").glob(f"0*_{task}.ipynb"))
    book = json.loads(path.read_text(encoding="utf-8"))
    monkeypatch.setattr("builtins.input", lambda _: mode)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mlm3").mkdir()
    (tmp_path / "mlm3/skills.py").touch()
    monkeypatch.setenv("MLM3_CHALLENGES", str(tmp_path))
    monkeypatch.setenv("TWIN_AUTOSCRIPT", "127.0.0.1:9")
    monkeypatch.setenv("WORKFLOW_SERVER_LIBRARY", str(tmp_path / "library.db"))
    monkeypatch.setenv("WORKFLOW_SERVER_FROM_SCRATCH", "1")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    package = ModuleType("mlm3")
    monkeypatch.setitem(sys.modules, "mlm3", package)
    calls, candidates = [], []
    twin = SimpleNamespace(
        service=SimpleNamespace(autoscript=SimpleNamespace(server=SimpleNamespace(version="Twin"))),
        disconnect=lambda: None,
    )

    def load(folder):
        candidates.append((Path(folder) / f"{task}.py").read_bytes())
        return {task: SimpleNamespace(run=lambda m, **kw: {})}

    def check(*args):
        return len(candidates) == 2 or task == "tem_autofocus", {"defocus_nm": 5, "end_um": 0.1, "matched": 9, "found": 10, "true": 10, "f1": 0.9}

    package.skills = SimpleNamespace(
        connect=lambda port: twin,
        load_skills=load,
        check=check,
        prepare=lambda *args: ({}, {"start_um": 3}),
        metrics=lambda m: {"defocus_nm": 1000},
    )

    def chat(self, name, messages, tools, limit):
        assert "Only the external scorer" in messages[0]["content"]
        if len(messages) > 2:
            return "done", []
        calls.append(messages[1]["content"])
        spec = {
            "name": "agent_" + task,
            "description": "An example.",
            "nodes": {"calc": {"step": "calculate", "with": {"value": len(calls)}}},
            "edges": [["start", "calc"], ["calc", "end"]],
            "outputs": {"value": "{calc.value}"},
        }
        if task == "find_particles":
            assert f"Design a reusable {mode} workflow" in calls[-1]
            spec = imaging_graph(mode, len(calls)) if mode == "TEM" else segmentation_graph(len(calls))
        args = {"action": "patch" if len(calls) > 1 else "create", "name": spec["name"], "spec": spec}
        return "", [{"name": "draft_workflow", "id": "1", "args": args}]

    monkeypatch.setattr(Model, "chat", chat)
    env = {}

    async def run():
        for cell in book["cells"]:
            if cell["cell_type"] == "code":
                code = compile("".join(cell["source"]), str(path), "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
                result = eval(code, env)
                if result is not None:
                    await result

    asyncio.run(run())
    saved = json.loads(env["record_path"].read_text())
    if task == "find_particles":  # notebook 04 scores the draft and does not admit it
        assert b"def size_particles(" not in candidates[-1] and b"def camera_particles(" not in candidates[-1]
    else:
        assert saved["proven"] and saved["admitted"] == ["agent_" + task]
    assert saved["execution_success"] and saved["repair_used"] == (task != "tem_autofocus")
    assert len(candidates) == len(calls) == (1 if task == "tem_autofocus" else 2)
    assert (env["folder"] / "frozen" / f"{task}.py").read_bytes() == candidates[-1]



def imaging_graph(mode, level=1):
    """Small synthetic model response for the notebook harness only."""
    nodes, restore = {}, []
    if mode != "STEM":
        nodes["zoom"] = {
            "act": "optics.magnification",
            "with": {"magnification": "{0.001/inputs.smallest_m}"},
        }
        nodes["cam"] = {"act": "acquire.image", "with": {"size": 512, "exposure_s": 0.2}}
        restore.append("optics.magnification")
    if mode != "TEM":
        nodes["scan"] = {
            "act": "acquire.scan",
            "with": {"size": 512, "dwell_s": 1e-6, "fov_m": "{6e-6 + inputs.largest_m}"},
        }
        restore.append("optics.fov")
    source = "cam" if mode == "TEM" else "scan"
    img = "{" + source + ".image}"
    if mode == "TEM_STEM":
        nodes["combine"] = {"step": "image_math", "with": {"a": img, "b": "{cam.image}", "operation": "add"}}
        img = "{combine.image}"
    nodes["mask"] = {"step": "threshold", "with": {"image": img, "level": level}}
    nodes["ids"] = {"step": "components", "with": {"mask": "{mask.mask}"}}
    nodes["props"] = {
        "step": "region_properties",
        "with": {"labels": "{ids.labels}", "pixel_m": "{" + source + ".pixel_m}"},
    }
    nodes["filter"] = {
        "step": "keep",
        "with": {
            "found": "{props.found}",
            "ranges": {
                "diameter_m": ["{inputs.smallest_m}", "{inputs.largest_m}"],
                "aspect": ["{inputs.aspect_low}", "{inputs.aspect_high}"],
            },
        },
    }
    nodes["place"] = {"step": "to_stage", "with": {"tiles": ["{filter.found}"], "centres": [[0, 0]]}}
    return dict(
        name="find_particles",
        description="Synthetic graph for authoring tests.",
        inputs={k: {"type": "number"} for k in ("smallest_m", "largest_m", "aspect_low", "aspect_high")},
        nodes=nodes,
        restore=restore,
        edges=[list(x) for x in zip(["start", *nodes], [*nodes, "end"])],
        outputs={"found": "{place.found}", "count": "{place.count}"},
    )


def segmentation_graph(level=1):
    nodes = imaging_graph("STEM", level)["nodes"]
    return dict(
        name="find_particles", nodes={"mask": nodes["mask"], "ids": nodes["ids"], "measure": nodes["props"]}
    )


def test_design_tools_exclude_reference_and_reject_shortcuts():
    from workflow_server.authoring.particle_design import DesignLibrary

    lib = DesignLibrary("STEM")
    assert not lib.all()
    assert (
        not {
            "particles",
            "size_particles",
            "size_survey_particles",
            "acquire.tem_particles",
            "find_particles",
            "acquire.image",
            "optics.magnification",
        }
        & lib.catalog().keys()
    )
    spec = imaging_graph("STEM")
    lib.validate(spec)
    for shortcut in (
        {"workflow": "find_particles"},
        {"step": "size_particles"},
        {"act": "acquire.tem_particles"},
        {"tool": "foreign"},
        {"agent": "delegate"},
    ):
        with pytest.raises(ValueError, match="Unavailable"):
            lib.validate({**spec, "nodes": {**spec["nodes"], "shortcut": shortcut}})
    with pytest.raises(ValueError, match="pixels"):
        lib.validate({**spec, "outputs": {"found": [], "count": 0}})
    spec["nodes"]["scan"]["with"]["fov_m"] = 5e-6
    spec["nodes"]["unused"] = {"step": "calculate", "with": {"value": "{inputs.smallest_m}"}}
    with pytest.raises(ValueError, match="Plan acquisition"):
        lib.validate(spec)
    lib.close()


def test_image_operations_measure_two_regions():
    import numpy as np

    from workflow_server.core import image_nodes as ops

    a = np.zeros((50, 50))
    a[4:14, 4:14] = 4
    a[22:32, 22:42] = 8
    cut = ops.image_stat(a, "percentile", 50)["value"]
    mask = ops.threshold(a, cut, "above")["mask"]
    labels = ops.components(mask, 1)["labels"]
    parts = ops.watershed(a, labels, mask, True)["labels"]
    result = ops.region_properties(parts, 1e-9, 1)
    assert [r["area_px"] for r in result["found"]] == [100, 200]
    assert [r["aspect"] for r in result["found"]] == pytest.approx([1, 2])


def test_particle_graph_can_be_staged_without_exposing_incomplete_workflows():
    from fastmcp import Client

    from workflow_server.authoring.particle_design import DesignLibrary, design_server

    lib = DesignLibrary("STEM")
    spec = imaging_graph("STEM")
    name = spec["name"]

    async def draft():
        async with Client(design_server(lib, name)) as client:
            nodes = list(spec.pop("nodes").items())
            for part in (nodes[:2], nodes[2:]):
                await client.call_tool("draft_workflow", {"action": "stage", "spec": {"nodes": dict(part)}})
                assert not lib.latest(name)
            await client.call_tool("draft_workflow", {"action": "save", "spec": spec})
            assert lib.spec(name)["nodes"] == dict(nodes)
            await client.call_tool("draft_workflow", {"action": "patch", "spec": {"description": "Revised."}})
            assert lib.spec(name)["description"] == "Revised."

    asyncio.run(draft())
    lib.close()


def test_claude_truncation_does_not_look_like_a_completed_workflow(monkeypatch):
    from workflow_server.core.roles import ScopeError

    model = Model(from_raw({"agent": {"url": "https://api.anthropic.com/v1", "model": "test"}}).agent)

    def post(path, body, limit):
        assert body["max_tokens"] == 8192
        return {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}

    monkeypatch.setattr(model, "_post", post)
    with pytest.raises(ScopeError, match="token limit"):
        model.chat("test", [], [], 1)


@pytest.mark.parametrize("mode", ["TEM_STEM", "STEM"])
def test_particle_positioning_is_fixed_during_segmentation(mode):
    from workflow_server.authoring.particle_design import design_library, design_request

    lib = design_library(mode, {}, None)
    assert not lib.all()
    assert "Author only the segmentation" in design_request(lib, "find_particles")
    assert not {"stage.move", "to_stage", "movement_factor", "size_survey_particles"} & lib.catalog().keys()
    original = lib.compose("find_particles", segmentation_graph())
    revised = lib.compose("find_particles", segmentation_graph(5))
    for node in ("scan", "register", "diameters", "place", "pick"):
        assert original["nodes"][node] == revised["nodes"][node]
    assert original["nodes"]["scan"]["with"]["survey_mode"] == mode
    assert "particle_diameters" not in lib.catalog()
    assert original["nodes"]["place"]["with"]["tiles"] == ["{diameters.found}"]
    lib.validate(original)
    altered = lib.compose("find_particles", segmentation_graph())
    altered["nodes"]["diameters"]["with"]["least_aspect"] = 4
    with pytest.raises(ValueError, match="Only segmentation"):
        lib.validate(altered)
    revised["nodes"]["place"]["with"]["centres"] = [[0, 0]]
    with pytest.raises(ValueError, match="Only segmentation"):
        lib.validate(revised)
    fragment = segmentation_graph()
    fragment["nodes"]["move"] = {"act": "stage.move"}
    with pytest.raises(ValueError, match="segmentation steps"):
        lib.compose("find_particles", fragment)
    lib.close()


@pytest.mark.parametrize(
    "aspect, lower, expected",
    [
        (1.0, 1, 12.0),
        (1.5, 3, 12.0),
        (2.0, 3, (1.5 * 6**3 * 3) ** (1 / 3)),
        (4.0, 3, (1.5 * 6**3 * 4) ** (1 / 3)),
    ],
)
def test_particle_diameter_preserves_geometry_and_original_measurement(aspect, lower, expected):
    from workflow_server.core.image_nodes import particle_diameters

    row = dict(area_px=int(36 * aspect), diameter_m=24e-9, x_m=1e-7, y_m=-5e-8, aspect=aspect)
    result = particle_diameters([row], 2e-9, lower)
    assert result["count"] == 1
    measured = result["found"][0]
    assert measured["diameter_m"] == pytest.approx(expected * 2e-9, abs=1e-18)
    assert measured["area_diameter_m"] == row["diameter_m"] == 24e-9
    assert "area_diameter_m" not in row
    assert all(measured[key] == row[key] for key in ("x_m", "y_m", "area_px", "aspect"))
    assert particle_diameters([], 2e-9, lower) == {"found": [], "count": 0}
