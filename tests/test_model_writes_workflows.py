import json

import anyio
import httpx2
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


def test_a_model_that_cannot_be_reached_ends_the_talk_and_keeps_it(library):
    model = ScriptedModel(
        [("", [call("find_nodes", {"query": "focus"})]), httpx2.ConnectTimeout("timed out")]
    )
    talk = anyio.run(
        Author(model, serving.make_server(library, quiet, open_scope=BenchScope)).write, "Anything."
    )
    assert [one["tool"] for one in talk["calls"]] == ["find_nodes"] and talk[
        "report"
    ] == "the model scripted could not be reached: timed out"


def test_bad_arguments_and_refusals_go_back_to_the_model(library):
    model = ScriptedModel([("", [call("find_nodes", "{not json")]), ScopeError("refused"), ("Done.", [])])
    talk = anyio.run(
        Author(model, serving.make_server(library, quiet, open_scope=BenchScope)).write, "Anything."
    )
    assert talk["calls"][0]["reply"] == broken and model.seen[-1][-1] == {"role": "user", "content": broken}
    assert talk["report"] == "Done." and talk["stopped"] == "answered"


def test_ollama_is_asked_for_a_workflow_as_text_and_the_server_reads_it(library):
    spec = {
        "name": "look_once",
        "description": "Take one image.",
        "nodes": {"look": {"act": "acquire.image"}},
        "edges": [["start", "look"], ["look", "end"]],
    }

    class Ollama(ScriptedModel):
        native = True

        def chat(self, name, messages, tools, limit):
            self.offered = {
                tool["function"]["name"]: tool["function"]["parameters"]["properties"] for tool in tools
            }
            return super().chat(name, messages, tools, limit)

    model = Ollama(
        [("", [call("draft_workflow", {"action": "create", "spec": json.dumps(spec)})]), ("Made it.", [])]
    )
    anyio.run(
        Author(model, serving.make_server(library, quiet, open_scope=BenchScope)).write, "Take one image."
    )
    assert model.offered["draft_workflow"]["spec"]["type"] == "string" and library.latest("look_once")


def test_a_model_still_calling_tools_after_the_last_turn_stops_at_the_step_limit(library):
    model = ScriptedModel([("Looking.", [call("find_nodes", {"query": "focus"}, n)]) for n in range(2)])
    talk = anyio.run(
        Author(model, serving.make_server(library, quiet, open_scope=BenchScope), turns=2).write, "Anything."
    )
    assert talk["stopped"] == "step limit" and len(talk["calls"]) == 2 and not model.turns


def test_three_refusals_stop_the_conversation(library):
    model = ScriptedModel([ScopeError("refused")] * 3)
    talk = anyio.run(
        Author(model, serving.make_server(library, quiet, open_scope=BenchScope)).write, "Anything."
    )
    assert talk["stopped"] == "refused" and talk["calls"] == []
