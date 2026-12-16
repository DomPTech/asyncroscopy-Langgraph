import copy
import json
import re

import pytest

from workflow_server import authoring
from workflow_server.__main__ import main
from workflow_server.library import Library
from workflow_server.roles import roles
from workflow_server.search import Finder
from workflow_server.settings import SearchSettings


def by_words(library):
    return Finder(library, SearchSettings(model=""))


def examples():
    return [json.loads(text) for text in re.findall(r"```json\n(.*?)```", authoring.manual.read_text(encoding="utf-8"), re.S)]


def test_the_manual_examples_load_and_run(library, scope):
    small, loop, judge, change = examples()
    assert authoring.manage(library, "create", judge["name"], judge)["ok"]
    for spec in (small, loop):
        made = authoring.manage(library, "create", spec["name"], spec)
        assert made["ok"], made
        record = library.workflow(spec["name"]).run(scope)
        assert record["status"] == "done", record["error"]
    assert abs(record["outputs"]["defocus_m"]) < 3e-7
    assert authoring.manage(library, "patch", "measure_contrast", change)["version"] == 2
    record = library.workflow("measure_contrast").run(scope)
    assert record["status"] == "done" and scope.calls[-1]["args"] == {"size": 1024, "exposure_s": 0.5}


def test_the_manual_fits_a_small_context():
    assert len(authoring.manual.read_text(encoding="utf-8")) < 10000
    assert authoring.view(None, "write_a_workflow", "loop")["guide"].startswith("This workflow tries")
    assert not authoring.view(None, "write_a_workflow", "nothing")["ok"]


def test_create_gives_everything_the_agent_needs(library, sweep):
    made = authoring.manage(library, "create", "contrast_sweep", sweep, "## When to use\nThin films", "please focus", "gemma")
    assert made["ok"] and made["version"] == 1 and len(made["hash"]) == 64 and "focus" in made["mermaid"] and "run_workflow" in made["next"]
    row = library.latest("contrast_sweep")
    assert (row["author"], row["request"], row["guide"]) == ("gemma", "please focus", "## When to use\nThin films")


def test_json_text_fences_and_capital_ends_are_accepted(library, sweep):
    sweep["edges"][0], sweep["edges"][-1] = ["START", "begin"], ["settle", "END"]
    sweep["nodes"] = json.dumps(sweep["nodes"])
    made = authoring.manage(library, "create", spec=f"```json\n{json.dumps(sweep)}\n```")
    assert made["ok"], made
    assert library.spec("contrast_sweep")["edges"][-1] == ["settle", "end"]


@pytest.mark.parametrize("action, name, spec, says", [
    ("make", "a", {}, "no action"),
    ("create", "a", "{'a': 1}", "not valid JSON"),
    ("create", "a", [1], "must be an object"),
    ("create", "a", None, "spec is missing"),
    ("create", "a", {"name": "b"}, "use the same name"),
    ("create", "", {"nodes": 3}, "nodes must be an object"),
    ("create", "a", {"nodes": {"x": 3}, "edges": 4}, "edges must be a list"),
    ("create", "write_a_workflow", {"nodes": {}}, "manual"),
    ("patch", "a", {"nodes": {}}, "to patch"),
    ("delete", "a", None, "no workflow"),
    ("create", "a", {"description": "x", "nodes": {"x": {"workflow": "a"}}, "edges": [["start", "x"], ["x", "end"]]}, "run itself"),
    (None, None, None, "no action"),
])
def test_mistakes_come_back_as_problems(library, action, name, spec, says):
    reply = authoring.manage(library, action, name, spec)
    assert reply["ok"] is False and reply["next"]
    assert any(says in problem for problem in reply["problems"]), reply
    assert library.all() == []


def test_every_problem_comes_at_once(library, sweep):
    sweep["nodes"]["shot"]["with"] = {"sise": 3}
    sweep["nodes"]["focus"]["with"] = {"defocus_m": "{plan.value}"}
    sweep["outputs"] = {"defocus_m": "{beste.x}"}
    reply = authoring.manage(library, "check", "contrast_sweep", sweep)
    text = " ".join(reply["problems"])
    assert len(reply["problems"]) == 3 and "Did you mean size" in text and "Did you mean values" in text and "Did you mean best" in text


def test_check_saves_nothing_and_patch_merges(library, sweep):
    assert authoring.manage(library, "check", "", sweep)["saved"] is False and library.all() == []
    authoring.manage(library, "create", "", sweep)
    change = {"nodes": {"shot": {"act": "acquire.image", "with": {"size": 128}}}}
    assert authoring.manage(library, "check", "contrast_sweep", change)["ok"] and library.latest("contrast_sweep")["version"] == 1
    assert authoring.manage(library, "patch", "contrast_sweep", change)["version"] == 2
    assert set(library.spec("contrast_sweep")["nodes"]) == set(sweep["nodes"])
    assert "changes nothing" in authoring.manage(library, "patch", "contrast_sweep", change)["problems"][0]
    assert authoring.manage(library, "patch", "contrast_sweep", guide="New guide")["version"] == 3
    removed = authoring.manage(library, "patch", "contrast_sweep", {"nodes": {"settle": None}})
    assert any("settle" in problem for problem in removed["problems"])
    assert authoring.manage(library, "create", "", sweep)["problems"] == ["there is already a workflow named contrast_sweep"]


def test_a_used_workflow_is_protected(library, sweep):
    authoring.manage(library, "create", "", sweep)
    outer = {"description": "Use it.", "nodes": {"inner": {"workflow": "contrast_sweep"}}, "edges": [["start", "inner"], ["inner", "end"]], "outputs": {"x": "{inner.defocus_m}"}}
    assert authoring.manage(library, "create", "outer", outer)["ok"]
    change = {"outputs": {"defocus_m": None, "other": "{best.x}"}}
    for action in ("check", "patch"):
        assert "breaks the workflow outer" in authoring.manage(library, action, "contrast_sweep", change)["problems"][0]
    assert "used by outer" in authoring.manage(library, "delete", "contrast_sweep")["problems"][0]
    assert authoring.manage(library, "delete", "outer")["ok"] and authoring.manage(library, "delete", "contrast_sweep")["ok"]


def test_view_goes_from_short_to_one_part(library, sweep, scope):
    authoring.manage(library, "create", "", sweep, "Guide")
    library.save_run(library.workflow("contrast_sweep").run(scope))
    whole = authoring.view(library, "contrast_sweep")
    assert whole["tests"].startswith("1 of 1 runs finished on bench") and "spec" not in whole
    assert "focus: act optics.focus" in whole["source"]
    assert authoring.view(library, "contrast_sweep", "focus")["node"] == sweep["nodes"]["focus"]
    assert authoring.view(library, "contrast_sweep", "spec")["spec"]["nodes"] == sweep["nodes"]
    assert "graph TD" in authoring.view(library, "contrast_sweep", "mermaid")["mermaid"]
    assert authoring.view(library, "contrast_sweep", "runs")["runs"][0]["status"] == "done"
    assert authoring.view(library, "contrast_sweep", "versions")["versions"][0]["version"] == 1
    assert "Did you mean contrast_sweep" in authoring.view(library, "focus_swep")["problems"][0]
    assert "one of" in authoring.view(library, "contrast_sweep", "nothing")["next"]


def test_finding_says_what_can_run(library, sweep):
    authoring.manage(library, "create", "", sweep)
    here = {"roles": {"optics.focus"}, "tools": set(), "model": False}
    found = authoring.find(library, by_words(library), "focus", "workflow", here=here)["workflows"][0]
    assert found["can_run"] is False and found["missing_roles"] == ["acquire.image"] and "not run yet" in found["tests"]
    assert authoring.find(library, by_words(library), "focus", "workflow", here={**here, "roles": set(roles)})["workflows"][0]["can_run"] is True
    listed = authoring.find(library, None)["workflows"][0]
    assert listed["can_run"] is None and listed["deterministic"] is True
    assert found["servers"] == ["microscope"]
    assert "nothing matches" in authoring.find(library, by_words(library), "spectrum", "workflow")["problems"][0]


def test_listing_puts_what_can_run_first_and_names_the_servers(library, sweep):
    tooled = {"name": "contrast_then_tool", "description": "Take an image, then hand it to another server's tool.",
              "nodes": {"look": {"act": "acquire.image"}, "fix": {"tool": "pytemlib.adjust_contrast", "with": {"image": "look.image"}}},
              "edges": [["start", "look"], ["look", "fix"], ["fix", "end"]], "outputs": {}}
    library.save_tools("pytemlib", {"pytemlib.adjust_contrast": {"name": "pytemlib.adjust_contrast", "server": "pytemlib", "tool": "adjust_contrast",
                                                                  "description": "Adjust contrast.", "role": "", "inputs": {"properties": {"image": {}}}}})
    authoring.manage(library, "create", "", sweep)
    authoring.manage(library, "create", "", tooled)
    here = {"roles": set(roles), "tools": set(), "model": False}
    listed = {card["name"]: card for card in authoring.find(library, None, here=here)["workflows"]}
    assert listed["contrast_then_tool"]["servers"] == ["microscope", "pytemlib"] and listed["contrast_then_tool"]["can_run"] is False
    order = [card["name"] for card in authoring.find(library, None, here=here)["workflows"]]
    assert order.index("contrast_sweep") < order.index("contrast_then_tool")
    assert "no kind" in authoring.find(library, None, "x", "skill")["problems"][0]


def test_blocks_are_short_until_asked(library):
    names = authoring.find(library, None)
    assert set(names["roles"]) == set(roles) and len(json.dumps(names)) < 8000
    one = authoring.find(library, None, "optics.focus contrast")
    assert one["roles"][0]["act_with"]["defocus_m"].startswith("number m, -0.003 to 0.003")
    assert [step["step"] for step in one["steps"]] == ["contrast"] and len(json.dumps(one)) < 2500
    assert authoring.find(library, by_words(library), "take one camera image", "role")["roles"][0]["role"].startswith("acquire")
    assert not authoring.find(library, by_words(library), "zzz")["ok"]


def test_a_lesson_needs_a_failure_a_change_and_a_good_run(library, sweep, scope):
    broken = copy.deepcopy(sweep)
    broken["edges"][5]["max_visits"] = 3
    authoring.manage(library, "create", "", broken)

    def go(inputs=None):
        record = library.workflow("contrast_sweep").run(scope, inputs)
        library.save_run(record)
        return authoring.learn(library, record)

    assert go() is None
    assert go({"count": 3}) is None
    assert go() is None
    authoring.manage(library, "patch", "contrast_sweep", {"edges": sweep["edges"]}, reason="the loop limit was too low")
    lesson = go()
    assert "already ran 3 times" in lesson["problem"] and lesson["fix"] == "the loop limit was too low (changed edges)"
    assert go() is None
    assert authoring.view(library, "contrast_sweep")["lessons"][0]["fix"] == lesson["fix"]
    assert authoring.find(library, by_words(library), "focus loop limit")["lessons"]


def test_the_command_line(tmp_path, sweep, scope, monkeypatch, capsys):
    database, file = str(tmp_path / "cli.db"), tmp_path / "sweep.json"
    file.write_text(json.dumps(sweep))
    file.with_suffix(".md").write_text("A guide")
    scope.problem = ""
    monkeypatch.setattr("workflow_server.__main__.Connected", lambda settings, library: scope)

    def call(*args):
        code = main(["--db", database, *args])
        return code, capsys.readouterr()

    assert call("create", str(file))[0] == 0
    assert call("create", str(file))[0] == 1
    assert "contrast_sweep" in call("list")[1].out
    assert json.loads(call("view", "contrast_sweep")[1].out)["guide"] == "A guide"
    assert "contrast" in call("find", "contrast")[1].out
    where = ["run", "contrast_sweep", "--backend", "direct", "--address", "x:1"]
    code, text = call(*where, "--input", "count=5", "--json")
    assert code == 0 and json.loads(text.out)["role_calls"] == 12
    assert call(*where, "--input", "count=500")[0] == 1
    assert call("run", "nothing", "--backend", "direct", "--address", "x:1")[0] == 1
    scope.fail_on = "acquire.image"
    code, text = call(*where)
    assert code == 1 and "broken on purpose" in text.err
    assert [run["status"] for run in Library(database, seed=False).runs()] == ["failed", "done"]
    config = tmp_path / "open.yaml"
    config.write_text("mcp: {http_host: 0.0.0.0}")
    assert "no login" in call("--config", str(config), "serve")[1].err


def test_the_hermes_folder(tmp_path, capsys):
    assert main(["hermes", str(tmp_path)]) == 0
    text = (tmp_path / "microscope-skills" / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\nname: microscope-skills\n") and "{url}" not in text and "Loop example" in text
    description = re.search(r"^description: (.*)$", text, re.M)[1]
    assert len(description) <= 60 and "mcp__workflow_server__find_nodes" in text
