import json

import anyio
import httpx2
import pytest
from conftest import BenchScope

from workflow_server import server as serving
from workflow_server.authoring.model_writes_workflows import Author, broken
from workflow_server.core.roles import ScopeError
from workflow_server.settings import AgentSettings, from_raw

quiet = from_raw({"search": {"url": "http://127.0.0.1:9", "model": "none"}})


class ScriptedModel:
    """Stands in for Model: gives the turns it was handed, in order, and keeps what it was shown."""

    def __init__(self, turns):
        self.settings, self.turns, self.seen = AgentSettings(model="scripted"), list(turns), []

    def chat(self, name, messages, tools, limit):
        self.seen.append([dict(message) for message in messages])
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


def call(name, args, number=0):
    return {"id": f"call_{number}", "name": name, "args": args}


def test_the_model_drafts_and_runs_a_workflow_through_the_servers_tools(library):
    spec = {
        "name": "look_once",
        "description": "Take one image.",
        "nodes": {"look": {"act": "acquire.image"}},
        "edges": [["start", "look"], ["look", "end"]],
        "outputs": {"pixel_m": "{look.pixel_m}"},
    }
    model = ScriptedModel(
        [
            ("", [call("draft_workflow", {"action": "create", "spec": spec})]),
            ("", [call("run_workflow", json.dumps({"name": "look_once", "wait_s": 30}), 1)]),
            ("Made look_once; it ran.", []),
        ]
    )
    server = serving.make_server(library, quiet, open_scope=BenchScope)
    talk = anyio.run(Author(model, server).write, "Take one image.")
    assert [one["tool"] for one in talk["calls"]] == ["draft_workflow", "run_workflow"]
    assert (
        json.loads(talk["calls"][1]["reply"])["state"] == "done"
        and talk["report"] == "Made look_once; it ran."
    )
    assert library.latest("look_once") and model.seen[-1][-1]["role"] == "tool"


@pytest.mark.parametrize(
    "turns, limit, stopped, tools",
    [
        ([("", [call("find_nodes", "{not json")]), ScopeError("refused"), ("Done.", [])], 20, "answered", 1),
        (
            [("", [call("find_nodes", {"query": "focus"})]), httpx2.ConnectTimeout("timed out")],
            20,
            "unreachable",
            1,
        ),
        ([("Looking.", [call("find_nodes", {"query": "focus"}, n)]) for n in range(2)], 2, "step limit", 2),
        ([ScopeError("refused")] * 3, 20, "refused", 0),
    ],
    ids=["bad arguments go back", "unreachable", "step limit", "three refusals"],
)
def test_the_conversation_ends_for_its_reason(library, turns, limit, stopped, tools):
    model = ScriptedModel(turns)
    server = serving.make_server(library, quiet, open_scope=BenchScope)
    talk = anyio.run(Author(model, server, turns=limit).write, "Anything.")
    assert talk["stopped"] == stopped and len(talk["calls"]) == tools and not model.turns
    if stopped == "answered":
        assert talk["calls"][0]["reply"] == broken and model.seen[-1][-1] == {
            "role": "user",
            "content": broken,
        }
