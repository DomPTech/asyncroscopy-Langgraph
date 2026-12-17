"""Notebook regression tests use no network, microscope or API key."""

import ast
import asyncio
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from workflow_server import Model, from_raw
from workflow_server.authoring import notebook
from workflow_server.authoring.notebook import Trial, explain


@pytest.mark.parametrize(
    "task,start,details",
    [
        ("tem_autofocus", {"defocus_nm": 800}, {"defocus_nm": 50}),
        ("eucentric_height", {"start_um": 15}, {"end_um": -0.5}),
        ("center_c2_aperture", {"start": 0.4}, {"end": 0.01}),
        ("find_particles", {}, {"matched": 1, "found": 225, "true": 209, "f1": 0.0046}),
        ("raster_count", {}, {"true": 200, "count": 0, "relative_error": 1}),
    ],
)
def test_threshold_failures(task, start, details):
    assert not explain(task, start, details)[1]


def test_scorer_credit_cannot_hide_an_error_or_no_challenge():
    t = Trial("eucentric_height", (1,))
    reason, within, challenging = explain(t.task, {"start_um": -0.438}, {"end_um": -0.438})
    row = {
        "official": True,
        "error": "coarse sweep failed",
        "within": within,
        "challenging": challenging,
        "seed": 1,
    }
    t.runs.append(row)
    assert not t.passed and not t.executed and "Started within" in reason
    row["error"] = ""
    assert t.executed and not t.passed
    row["challenging"] = True
    assert t.passed
    t.runs.append(row)
    assert not t.passed


@pytest.mark.parametrize(
    "task,choice",
    [(task, "") for task in notebook.GUIDANCE] + [("find_particles", "TEM"), ("find_particles", "STEM")],
)
def test_notebook_one_repair(monkeypatch, tmp_path, task, choice, capsys):
    root = Path(__file__).resolve().parents[1]
    path = next((root / "notebooks").glob(f"0*_{task}.ipynb"))
    book = json.loads(path.read_text(encoding="utf-8"))
    monkeypatch.setattr("builtins.input", lambda _: choice)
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
        ok = len(candidates) == 2 or task == "tem_autofocus"
        return ok, {
            "defocus_nm": 5,
            "end_um": 0.1,
            "end": 0.001,
            "matched": 9,
            "found": 10,
            "true": 10,
            "f1": 0.9,
            "relative_error": 0.1,
            "count": 9,
        }

    package.skills = SimpleNamespace(
        connect=lambda port: twin,
        load_skills=load,
        check=check,
        prepare=lambda *args: ({}, {"start_um": 3, "start": 1}),
        metrics=lambda m: {"defocus_nm": 1000},
    )

    def chat(self, name, messages, tools, limit):
        assert "Only the external scorer" in messages[0]["content"]
        assert "run_workflow" not in [tool["function"]["name"] for tool in tools]
        if len(messages) > 2:
            return "I passed the benchmark!", []
        calls.append(messages[1]["content"])
        spec = {
            "name": "agent_" + task,
            "description": "An example.",
            "nodes": {"calc": {"step": "calculate", "with": {"value": len(calls)}}},
            "edges": [["start", "calc"], ["calc", "end"]],
            "outputs": {"value": "{calc.value}"},
        }
        if task == "find_particles":
            assert f"find_particles workflow in {choice or 'TEM_STEM'} mode" in calls[-1]
            spec["nodes"]["calc"] = {
                "workflow": task,
                "with": {"smallest_m": 1e-8, "largest_m": 3e-8, "aspect_low": len(calls)},
            }
            spec["outputs"] = {"found": "{calc.found}", "count": "{calc.count}"}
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
    assert {"task", "execution_success", "initial_values", "repair_used", "scientific_reasoning"} <= set(
        saved
    )
    if task != "find_particles":  # notebook 04 scores the draft and does not admit it
        assert saved["proven"] and saved["admitted"] == ["agent_" + task]
    assert saved["execution_success"] and saved["repair_used"] == (task != "tem_autofocus")
    if task == "find_particles":
        assert all("Seed 1 |" not in prompt and "references. F1" not in prompt for prompt in calls)
    assert len(candidates) == len(calls) == (1 if task == "tem_autofocus" else 2)
    assert (env["folder"] / "frozen" / f"{task}.py").read_bytes() == candidates[-1]
    assert "I passed the benchmark!" not in capsys.readouterr().out


def test_repair_without_change_cannot_reuse_a_pass(monkeypatch, tmp_path):
    monkeypatch.setattr(notebook, "assemble", lambda *args: ("same", None))
    library = SimpleNamespace(latest=lambda name: True)
    first = Trial("find_particles", (1,), b"same")
    second = notebook.evaluate(None, None, library, first.task, "candidate", [1], first)
    assert not second.passed and not second.executed
    assert "did not change" in second.problem
    second.report(tmp_path)
    assert not (tmp_path / "frozen").exists()
    with pytest.raises(ValueError):
        notebook.evaluate(None, None, library, first.task, "candidate", [101], first)


def test_failed_repair_is_recorded_even_when_scorer_says_pass(monkeypatch, tmp_path):
    def fail(*args):
        raise RuntimeError("coarse sweep failed")

    monkeypatch.setattr(notebook, "assemble", lambda *args: ("changed", None))
    first = Trial("eucentric_height", (3,), b"first")
    bench = SimpleNamespace(
        load_skills=lambda _: {first.task: SimpleNamespace(run=fail)},
        prepare=lambda *args: ({}, {"start_um": -0.438}),
        check=lambda *args: (True, {"end_um": -0.438}),
    )
    second = notebook.evaluate(
        bench, None, SimpleNamespace(latest=lambda _: True), first.task, "candidate", [3], first
    )
    second.report(tmp_path)
    saved = json.loads(notebook.save(tmp_path, first, second).read_text())
    assert saved["repair_used"] and not saved["execution_success"]
    assert "coarse sweep failed" in saved["scientific_reasoning"]["repair"][0]
    assert not (tmp_path / "frozen").exists()


@pytest.mark.parametrize(
    "provider,workspace", [("anthropic", "wrkspc_example"), ("anthropic", ""), ("openai", "wrkspc_example")]
)
def test_notebook_workspace(monkeypatch, provider, workspace):
    url = f"https://api.{provider}.com/v1"
    settings = from_raw({"agent": {"url": url, "key_env": "TEST_MODEL_KEY", "workspace": workspace}})
    monkeypatch.setenv("TEST_MODEL_KEY", "example")

    def post(endpoint, *, headers, json, timeout):
        assert endpoint == url + "/chat/completions"
        assert headers["Authorization"] == "Bearer example"
        assert "workspace" not in json
        if provider == "anthropic":
            assert headers.get("anthropic-workspace-id") == (workspace or None)
            assert headers["anthropic-version"] == "2023-06-01"
            assert json["max_tokens"] == 8192 and "temperature" not in json and "seed" not in json
        else:
            assert headers == {"Authorization": "Bearer example"}
            assert json["temperature"] == 0 and json["seed"] == 1
        return SimpleNamespace(status_code=200, json=lambda: {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr("workflow_server.graph.agents.httpx2.post", post)
    assert Model(settings.agent).chat("example", [], [], 10) == ("ok", [])


def test_a_trial_that_started_in_tolerance_is_not_a_proof():
    run = {
        "seed": 1,
        "initial": {},
        "official": True,
        "within": True,
        "challenging": False,
        "seconds": 3.0,
        "error": "",
        "reason": "",
        "measured": {"defocus_nm": 5},
    }
    calm = Trial("tem_autofocus", (1, 2, 3), b"x", [{**run, "seed": s} for s in (1, 2, 3)])
    assert not notebook.verdict(calm).proven and "within tolerance" in notebook.verdict(calm).problems[0]
    moved = Trial(
        "tem_autofocus", (1, 2, 3), b"x", [{**run, "seed": s, "challenging": s == 2} for s in (1, 2, 3)]
    )
    assert notebook.verdict(moved).proven and notebook.verdict(moved).runs[0]["miss"] == 0.1


def test_a_seed_is_clean_only_when_scored_within_the_limit_and_without_an_error():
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
    good = Trial("tem_autofocus", (1, 2, 3), b"x", [{**run, "seed": s} for s in (1, 2, 3)])
    assert notebook.verdict(good).proven
    for broken in ({"error": "RuntimeError()"}, {"within": False}, {"official": False}):
        bad = Trial(
            "tem_autofocus",
            (1, 2, 3),
            b"x",
            [{**run, "seed": s, **(broken if s == 2 else {})} for s in (1, 2, 3)],
        )
        assert not notebook.verdict(bad).proven, broken


def test_one_seed_is_not_frozen_as_a_verified_pass(tmp_path, capsys):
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
    one = Trial("tem_autofocus", (1,), b"x", [run])
    one.report(tmp_path)
    assert one.passed and not one.proven and not (tmp_path / "frozen").exists()
    assert "Verified pass: False" in capsys.readouterr().out


def test_a_second_recheck_of_a_proven_workflow_is_scored_again(monkeypatch):
    monkeypatch.setattr(notebook, "assemble", lambda *args: ("same", None))
    bench = SimpleNamespace(
        load_skills=lambda _: {"tem_autofocus": SimpleNamespace(run=lambda m, **kw: {})},
        prepare=lambda *args: ({}, {}),
        metrics=lambda m: {"defocus_nm": 900},
        check=lambda *args: (True, {"defocus_nm": 5}),
    )
    library = SimpleNamespace(latest=lambda name: True)
    first = notebook.evaluate(bench, None, library, "tem_autofocus", "focus_ok", [1, 2, 3])
    again = notebook.evaluate(bench, None, library, "tem_autofocus", "focus_ok", [1, 2, 3], first)
    assert first.proven and again.proven and not again.problem


def test_a_correction_with_the_wrong_sign_is_named():
    reason, within, _ = explain("eucentric_height", {"start_um": 14.8}, {"end_um": 29.8})
    assert not within and "wrong sign" in reason
    reason, _, _ = explain("eucentric_height", {"start_um": 14.8}, {"end_um": 20.0})
    assert "wrong sign" not in reason
