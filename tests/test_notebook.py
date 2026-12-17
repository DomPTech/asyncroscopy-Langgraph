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


@pytest.mark.parametrize("task", ["tem_autofocus", "eucentric_height"])
def test_the_notebook_repairs_once(monkeypatch, tmp_path, task):
    path = next((Path(__file__).resolve().parents[1] / "notebooks").glob(f"0*_{task}.ipynb"))
    book = json.loads(path.read_text(encoding="utf-8"))
    monkeypatch.setattr("builtins.input", lambda _: "")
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
        return len(candidates) == 2 or task == "tem_autofocus", {"defocus_nm": 5, "end_um": 0.1}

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
    assert saved["proven"] and saved["admitted"] == ["agent_" + task]
    assert saved["execution_success"] and saved["repair_used"] == (task != "tem_autofocus")
    assert len(candidates) == len(calls) == (1 if task == "tem_autofocus" else 2)
    assert (env["folder"] / "frozen" / f"{task}.py").read_bytes() == candidates[-1]
