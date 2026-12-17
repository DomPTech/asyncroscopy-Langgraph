import socket
import threading
import time

import anyio
import pytest
from fastmcp import FastMCP

from workflow_server.graph.graph import run
from workflow_server.microscopes.servers import Connected
from workflow_server.settings import AgentSettings, from_raw

judge = {
    "name": "focus_judge",
    "description": "Say if the focus is good enough.",
    "skill": "Less contrast is better.",
    "inputs": {"image": {"type": "image"}},
    "tools": ["optics.focus"],
    "answer": {"good_enough": {"type": "boolean"}, "why": {"type": "string", "default": ""}},
}


def chain(name, nodes, outputs=None, **more):
    order = ["start", *nodes, "end"]
    return {
        "name": name,
        "description": f"{name} for a test.",
        "nodes": nodes,
        "edges": [list(pair) for pair in zip(order, order[1:])],
        "outputs": outputs or {},
        **more,
    }


class Script:
    def __init__(self, *turns):
        self.turns, self.heard = list(turns), []
        self.settings = AgentSettings(model="script", max_turns=4)

    def name(self, agent):
        return agent.spec.get("model") or "script"

    def ask(self, name, messages, tools, job):
        self.heard.append(
            (name, [dict(message) for message in messages], [tool["function"]["name"] for tool in tools])
        )
        turn = self.turns.pop(0)
        return (
            (turn, [])
            if isinstance(turn, str)
            else ("", [{"id": str(i), "name": call[0], "args": call[1]} for i, call in enumerate(turn)])
        )


def free_port():
    with socket.create_server(("127.0.0.1", 0)) as plug:
        return plug.getsockname()[1]


def listen(server, port):
    threading.Thread(
        daemon=True,
        target=lambda: anyio.run(
            lambda: server.run_http_async(host="127.0.0.1", port=port, show_banner=False)
        ),
    ).start()
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return f"http://127.0.0.1:{port}/mcp"
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("the test server did not start")


def analysis_server():
    server = FastMCP("analysis")
    server.did = []

    @server.tool
    def add(a: float, b: float = 2.0, note: str | None = None) -> dict:
        """Add two numbers."""
        server.did.append((a, b, note))
        return {"sum": a + b}

    @server.tool
    def refuse() -> dict:
        """Always refuses."""
        return {"ok": False, "problems": ["the lamp is off"]}

    @server.tool
    def broken() -> dict:
        """Always breaks."""
        raise RuntimeError("the wire is cut")

    return server


@pytest.fixture(scope="module")
def analysis():
    server = analysis_server()
    return server, listen(server, free_port())


@pytest.fixture
def joined(analysis, library):
    scope = Connected(from_raw({"servers": {"maths": {"url": analysis[1]}}}), library)
    yield scope
    scope.close()


def test_any_servers_tools_are_nodes(analysis, joined, library):
    library.create(
        chain(
            "sums",
            {
                "one": {"tool": "maths.add", "with": {"a": "{inputs.a}"}},
                "two": {"tool": "maths.add", "with": {"a": "{one.value.sum}", "b": 10}},
            },
            {"total": "{two.value.sum}"},
            inputs={"a": {"type": "number"}},
        )
    )
    record = library.workflow("sums").run(joined, {"a": 1})
    assert record["status"] == "done", record["error"]
    assert record["outputs"] == {"total": 13.0} and analysis[0].did[0] == (1, 2.0, None)


@pytest.mark.parametrize("tool, says", [("refuse", "the lamp is off"), ("broken", "the wire is cut")])
def test_a_tool_that_fails_fails_the_run(joined, library, tool, says):
    library.create(chain("bad", {"x": {"tool": f"maths.{tool}"}}))
    record = library.workflow("bad").run(joined)
    assert record["status"] == "failed" and says in record["error"] and "node x" in record["error"]


def looped(library):
    library.create(judge)
    library.create(
        {
            "name": "look_and_focus",
            "description": "Focus until the agent is content.",
            "nodes": {
                "shot": {"act": "acquire.image", "with": {"size": 64}},
                "judge": {"agent": "focus_judge", "with": {"image": "{shot.image}"}},
                "focus": {"act": "optics.focus", "with": {"defocus_m": "{1e-7 * visits.judge}"}},
            },
            "edges": [
                ["start", "shot"],
                ["shot", "judge"],
                {
                    "from": "judge",
                    "when": "judge.good_enough",
                    "to": "end",
                    "otherwise": "focus",
                    "max_visits": 3,
                },
                ["focus", "shot"],
            ],
            "outputs": {"looks": "{visits.judge}"},
        }
    )
    return library.workflow("look_and_focus")


def test_an_agents_answer_chooses_the_way(library, scope):
    workflow = looped(library)
    script = Script(
        [("read_optics_focus", {})],
        [("answer", {"good_enough": False})],
        "let me think",
        [("answer", {"good_enough": "yes"})],
        [("answer", {"good_enough": True})],
    )
    record = run(workflow, scope, model=script)
    assert record["status"] == "done" and record["outputs"] == {"looks": 2}, record["error"]
    assert workflow.agents() == ["focus_judge"] and workflow.roles() == {"optics.focus", "acquire.image"}
    assert any(entry["node"] == "judge/read_optics_focus" for entry in record["trace"])
    first, last = script.heard[0], script.heard[-1]
    assert first[2] == ["set_optics_focus", "read_optics_focus", "answer", "give_up"]
    assert "Less contrast is better" in first[1][0]["content"] and first[1][1]["images"]
    assert "Call a tool" in last[1][3]["content"] and "must be boolean" in last[1][-1]["content"]
