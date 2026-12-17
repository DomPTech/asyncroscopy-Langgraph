"""Forks, joins, switches, maps, repeats and groups: each runs the same through LangGraph and as generated Python."""

import copy

import pytest
from conftest import BenchScope

from workflow_server.core.runtime import run_flow
from workflow_server.core.scope import plain
from workflow_server.export.codegen import generate, identifier
from workflow_server.graph.compile import graph_of
from workflow_server.graph.graph import Workflow

PRELUDE = (
    "from workflow_server.core.runtime import *\n"
    "from workflow_server.core.expressions import *\n"
    "from workflow_server.core.roles import NodeKind\n"
)


def generated(workflow: Workflow):
    """The flow that the code generator writes for workflow, loaded."""
    code, _ = generate(workflow)
    space: dict = {}
    exec(compile(PRELUDE + code, f"<generated {workflow.name}>", "exec"), space)
    return space[identifier(workflow.name)], code


def both(spec: dict, inputs: dict | None = None):
    """The run record through LangGraph and through the generated code, each on its own bench."""
    workflow = Workflow(copy.deepcopy(spec))
    assert workflow.problems() == []
    graph_scope, code_scope = BenchScope(), BenchScope()
    record = workflow.run(graph_scope, inputs)
    flow, code = generated(workflow)
    again = run_flow(flow, code_scope, inputs)
    calls = lambda scope: [(c["how"], c["role"], c["args"], c["error"]) for c in scope.calls]  # noqa: E731
    assert calls(code_scope) == calls(graph_scope)
    assert [(e["node"], e["visit"], e.get("error")) for e in again["trace"]] == [
        (e["node"], e["visit"], e.get("error")) for e in record["trace"]
    ]
    assert (again["status"], again["error"], plain(again["outputs"])) == (
        record["status"],
        record["error"],
        plain(record["outputs"]),
    )
    return record, code


def calc(value: str) -> dict:
    return {"step": "calculate", "with": {"value": value}}


FORK = {
    "name": "two_ways",
    "description": "Read the focus, then work out two things from it side by side, and join them.",
    "nodes": {
        "begin": {"read": "optics.focus"},
        "x": calc("{begin.defocus_m * 2}"),
        "y": {"act": "optics.focus", "with": {"defocus_m": "{begin.defocus_m + first(x.value, 0)}"}},
        "total": calc("{x.value + y.used.defocus_m}"),
    },
    "edges": [{"from": "begin", "to": ["x", "y"]}, {"from": ["x", "y"], "to": "total"}],
    "outputs": {"total": "{total.value}"},
}


def test_a_fork_runs_its_branches_in_order_and_the_join_waits():
    record, code = both(FORK)
    assert record["status"] == "done", record["error"]
    assert [e["node"] for e in record["trace"]] == ["begin", "x", "y", "total"]
    assert record["outputs"]["total"] == pytest.approx(2e-6 + 3e-6)
    edges = {(e.source, e.target) for e in graph_of(Workflow(FORK)).get_graph().edges}
    assert {("begin", "x"), ("begin", "y"), ("x", "total"), ("y", "total")} <= edges
    assert "while" not in code


def test_a_failing_branch_stops_the_run_the_same_way():
    spec = copy.deepcopy(FORK)
    spec["nodes"]["x"] = calc("{begin.defocus_m * 1e9}")
    record, _ = both(spec)
    assert record["status"] == "failed" and "node y defocus_m=1000 is above its maximum" in record["error"]
    assert [e["node"] for e in record["trace"]] == ["begin", "x", "y"]


def test_a_fork_needs_its_join_and_branches_do_not_read_each_other():
    spec = copy.deepcopy(FORK)
    spec["edges"] = spec["edges"][:1]
    assert any("needs a join" in p for p in Workflow(spec).problems())
    spec = copy.deepcopy(FORK)
    spec["nodes"]["y"]["with"]["defocus_m"] = "{begin.defocus_m + x.value}"
    assert any("x may not have run yet" in p for p in Workflow(spec).problems())


SWITCH = {
    "name": "by_mode",
    "description": "Set the focus one of three ways, chosen by the mode.",
    "inputs": {"mode": {"type": "string", "default": "near"}},
    "nodes": {
        "pick": calc("{inputs.mode}"),
        "close": {"act": "optics.focus", "with": {"defocus_m": 1e-8}},
        "away": {"act": "optics.focus", "with": {"defocus_m": 1e-5}},
        "middle": {"act": "optics.focus", "with": {"defocus_m": 1e-6}},
        "done": {"read": "optics.focus"},
    },
    "edges": [
        {
            "from": "pick",
            "switch": "pick.value",
            "cases": {"near": "close", "far": "away"},
            "default": "middle",
        },
        ["close", "done"],
        ["away", "done"],
    ],
    "outputs": {"focus": "{done.defocus_m}"},
}


@pytest.mark.parametrize("mode, focus", [("near", 1e-8), ("far", 1e-5), ("other", 1e-6)])
def test_a_switch_picks_one_of_many(mode, focus):
    record, code = both(SWITCH, {"mode": mode})
    assert record["outputs"]["focus"] == focus and "choose(" in code


MAP = {
    "name": "each_focus",
    "description": "Set the focus to each of a list of values, then count them.",
    "inputs": {"values": {"type": "list", "default": [1e-7, 2e-7, 3e-7]}},
    "nodes": {
        "plan": calc("{inputs.values}"),
        "shots": {
            "act": "optics.focus",
            "with": {"defocus_m": "{value}"},
            "map": "{plan.value}",
            "as": "value",
        },
        "sum": calc("{sum(shots.all.used.defocus_m) if shots.count else 0}"),
    },
    "outputs": {"count": "{shots.count}", "sum": "{sum.value}"},
}


@pytest.mark.parametrize("values", [[1e-7, 2e-7, 3e-7], [], [1e-7, 1.0, 2e-7]])
def test_a_map_runs_each_item_in_order(values):
    record, code = both(MAP, {"values": values})
    if 1.0 in values:
        assert (
            record["status"] == "failed"
            and "shots[1]" in record["error"]
            and "above its maximum" in record["error"]
        )
        return
    assert record["status"] == "done", record["error"]
    assert record["outputs"] == {"count": len(values), "sum": pytest.approx(sum(values))}
    assert [e["node"] for e in record["trace"] if e["node"].startswith("shots")] == [
        f"shots[{i}]" for i in range(len(values))
    ]
    assert "each=lambda n:" in code


REPEAT = {
    "name": "nudge_until",
    "description": "Step the focus until it has moved three times.",
    "nodes": {
        "nudge": {
            "act": "optics.focus",
            "with": {"defocus_m": "{1e-7 * (visits.nudge + 1)}"},
            "repeat": {"until": "visits.nudge >= inputs.times", "max": 5},
        },
        "done": {"read": "optics.focus"},
    },
    "inputs": {"times": {"type": "integer", "default": 3}},
    "outputs": {"focus": "{done.defocus_m}"},
}


def test_a_repeat_runs_until_its_condition_or_its_limit():
    record, _ = both(REPEAT)
    assert record["outputs"]["focus"] == pytest.approx(3e-7)
    record, _ = both(REPEAT, {"times": 9})
    assert record["status"] == "failed" and "already ran 5 times" in record["error"]


GROUP = {
    "name": "grouped",
    "description": "Read the focus inside a group and double a number given to it.",
    "nodes": {
        "pair": {
            "group": {
                "nodes": {"r": {"read": "optics.focus"}, "s": calc("{inputs.k * 2}")},
                "outputs": {"twice": "{s.value}", "focus": "{r.defocus_m}"},
                "restore": ["optics.focus"],
            },
            "with": {"k": 3},
        },
        "move": {"act": "optics.focus", "with": {"defocus_m": "{pair.focus + 1e-7}"}},
    },
    "outputs": {"twice": "{pair.twice}"},
}


def test_a_group_runs_inline_with_its_own_inputs():
    record, code = both(GROUP)
    assert record["outputs"] == {"twice": 6}
    assert [e["node"] for e in record["trace"]][:2] == ["pair/r", "pair/s"]
    assert "def wf_grouped__pair(" in code
    assert "subgraph pair" in Workflow(GROUP).mermaid()


def test_a_group_with_a_problem_says_so():
    spec = copy.deepcopy(GROUP)
    spec["nodes"]["pair"]["group"]["nodes"]["s"] = calc("{inputs.nothing}")
    assert any("group" in p and "there is no input 'nothing'" in p for p in Workflow(spec).problems())


def test_the_diagram_shows_forks_conditions_and_maps():
    drawn = Workflow(FORK).mermaid()
    assert drawn.startswith("flowchart LR") and "begin ==> x & y" in drawn and "x & y ==> total" in drawn
    assert "for each value in plan.value" in Workflow(MAP).mermaid()
    assert '-->|"pick.value = far"| away' in Workflow(SWITCH).mermaid()
