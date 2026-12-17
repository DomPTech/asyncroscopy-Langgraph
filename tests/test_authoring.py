import copy
import json
import re

import pytest

from workflow_server.authoring import authoring
from workflow_server.library.search import Finder
from workflow_server.settings import SearchSettings


def test_the_manual_fits_its_budget_and_its_examples_load_and_run(library, scope):
    assert len(authoring.manual.read_text(encoding="utf-8")) < 12000
    core = authoring.view(None, "write_a_workflow")["guide"]
    assert len(core) < 6500 and "## Agents" not in core
    assert authoring.view(None, "write_a_workflow", "agents")["guide"].startswith("An agent is")
    text = authoring.manual.read_text(encoding="utf-8")
    found = {
        spec.get("name", "change"): spec
        for spec in map(json.loads, re.findall(r"```json\n(.*?)```", text, re.S))
    }
    assert authoring.manage(library, "create", "focus_judge", found["focus_judge"])["ok"]
    for name in ("measure_contrast", "sweep_focus"):
        made = authoring.manage(library, "create", name, found[name])
        assert made["ok"], made
        record = library.workflow(name).run(scope)
        assert record["status"] == "done", record["error"]
    assert abs(record["outputs"]["defocus_m"]) < 3e-7
    assert authoring.manage(library, "patch", "measure_contrast", found["change"])["version"] == 2
    assert library.workflow("measure_contrast").run(scope)["status"] == "done"


def test_create_check_patch_and_delete(library, sweep):
    assert authoring.manage(library, "check", "", sweep)["saved"] is False and library.all() == []
    made = authoring.manage(library, "create", "", sweep, "Guide", "please focus", "gemma")
    assert made["ok"] and made["version"] == 1 and len(made["hash"]) == 64 and "test_workflow" in made["next"]
    assert library.latest("contrast_sweep")["author"] == "gemma"
    change = {"nodes": {"shot": {"act": "acquire.image", "with": {"size": 128}}}}
    assert authoring.manage(library, "patch", "contrast_sweep", change)["version"] == 2
    assert set(library.spec("contrast_sweep")["nodes"]) == set(sweep["nodes"])
    assert "changes nothing" in authoring.manage(library, "patch", "contrast_sweep", change)["problems"][0]
    outer = {
        "description": "Use it.",
        "nodes": {"inner": {"workflow": "contrast_sweep"}},
        "edges": [["start", "inner"], ["inner", "end"]],
    }
    assert authoring.manage(library, "create", "outer", outer)["ok"]
    assert "used by outer" in authoring.manage(library, "delete", "contrast_sweep")["problems"][0]
    assert authoring.manage(library, "delete", "outer")["ok"]
    assert authoring.manage(library, "delete", "contrast_sweep")["ok"]


@pytest.mark.parametrize(
    "action, name, spec, says",
    [
        ("make", "a", {}, "no action"),
        ("create", "a", "{'a': 1}", "not valid JSON"),
        ("create", "a", {"name": "b"}, "use the same name"),
        ("create", "write_a_workflow", {"nodes": {}}, "manual"),
        ("patch", "a", {"nodes": {}}, "to patch"),
        (
            "create",
            "a",
            {"description": "x", "nodes": {"x": {"workflow": "a"}}, "edges": [["start", "x"], ["x", "end"]]},
            "run itself",
        ),
    ],
)
def test_mistakes_are_refused(library, action, name, spec, says):
    reply = authoring.manage(library, action, name, spec)
    assert reply["ok"] is False and any(says in problem for problem in reply["problems"]), reply
    assert library.all() == []


def test_view_goes_from_short_to_one_part(library, sweep, scope):
    authoring.manage(library, "create", "", sweep, "Guide")
    library.save_run(library.workflow("contrast_sweep").run(scope))
    whole = authoring.view(library, "contrast_sweep")
    assert whole["tests"].startswith("1 of 1 runs finished on bench") and whole["nodes"] == sweep["nodes"]
    assert authoring.view(library, "contrast_sweep", "focus")["node"] == sweep["nodes"]["focus"]
    assert authoring.view(library, "contrast_sweep", "spec")["spec"]["nodes"] == sweep["nodes"]
    assert authoring.view(library, "contrast_sweep", "mermaid")["mermaid"].startswith("flowchart LR")
    assert authoring.view(library, "contrast_sweep", "runs")["runs"][0]["status"] == "done"
    assert authoring.view(library, "contrast_sweep", "versions")["versions"][0]["version"] == 1
    assert "Did you mean contrast_sweep" in authoring.view(library, "focus_swep")["problems"][0]


def test_a_lesson_is_learned_after_a_fixed_run(library, sweep, scope):
    broken = copy.deepcopy(sweep)
    broken["edges"][5]["max_visits"] = 3
    authoring.manage(library, "create", "", broken)

    def go():
        record = library.workflow("contrast_sweep").run(scope)
        library.save_run(record)
        return authoring.learn(library, record)

    assert go() is None
    authoring.manage(library, "patch", "contrast_sweep", {"edges": sweep["edges"]}, reason="limit too low")
    lesson = go()
    assert "already ran 3 times" in lesson["problem"] and lesson["fix"] == "limit too low (changed edges)"
    assert go() is None
    assert authoring.view(library, "contrast_sweep")["lessons"][0]["fix"] == lesson["fix"]
    assert authoring.find(library, Finder(library, SearchSettings(model="")), "focus loop limit")["lessons"]
