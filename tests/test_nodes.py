import base64
import io
import json
import socket
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anyio
import numpy as np
import pytest
from conftest import BenchScope, workbench
from fastmcp import Client, FastMCP
from mcp.types import ImageContent
from skimage.io import imsave

from workflow_server.authoring import authoring
from workflow_server.core.roles import ScopeError
from workflow_server.core.steps import steps
from workflow_server.graph.agents import Model, picture
from workflow_server.graph.graph import entry, run
from workflow_server.library.search import Finder, fuse
from workflow_server.microscopes import servers
from workflow_server.microscopes.servers import Connected
from workflow_server.server import make_server
from workflow_server.settings import AgentSettings, SearchSettings, from_raw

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


def png(value):
    file = io.BytesIO()
    imsave(file, np.full((8, 8), value, np.uint8), extension=".png", check_contrast=False)
    return base64.b64encode(file.getvalue()).decode()


def analysis_server():
    server = FastMCP("analysis")
    server.did = []

    @server.tool
    def add(a: float, b: float = 2.0, note: str | None = None) -> dict:
        """Add two numbers."""
        server.did.append((a, b, note))
        return {"sum": a + b}

    @server.tool
    def photo() -> ImageContent:
        """A picture."""
        return ImageContent(type="image", data=png(7), mimeType="image/png")

    @server.tool
    def refuse() -> dict:
        """Always refuses."""
        return {"ok": False, "problems": ["the lamp is off"]}

    @server.tool
    def broken() -> dict:
        """Always breaks."""
        raise RuntimeError("the wire is cut")

    @server.tool
    def slow() -> str:
        """Takes long."""
        time.sleep(5)
        return "late"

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
    assert {"maths.add", "maths.photo"} <= set(joined.tools())
    library.create(
        chain(
            "sums",
            {
                "one": {"tool": "maths.add", "with": {"a": "{inputs.a}"}},
                "two": {"tool": "maths.add", "with": {"a": "{one.value.sum}", "b": 10}},
                "see": {"tool": "maths.photo"},
            },
            {"total": "{two.value.sum}", "pictures": "{len(see.images)}"},
            inputs={"a": {"type": "number"}},
        )
    )
    record = library.workflow("sums").run(joined, {"a": 1})
    assert record["status"] == "done", record["error"]
    assert record["outputs"] == {"total": 13.0, "pictures": 1} and analysis[0].did[0] == (1, 2.0, None)


@pytest.mark.parametrize(
    "node, says",
    [
        ({"tool": "maths.ad"}, "no connected tool"),
        ({"tool": "maths.add"}, "needs a"),
        ({"tool": "maths.add", "with": {"a": "x"}}, "must be number"),
        ({"tool": "maths.add", "with": {"a": 1, "c": 1}}, "has no input 'c'"),
    ],
)
def test_a_tool_node_is_checked_before_it_runs(joined, library, node, says):
    reply = authoring.manage(library, "check", "wrong", chain("wrong", {"x": node}))
    assert says in " ".join(reply["problems"])


@pytest.mark.parametrize("tool, says", [("refuse", "the lamp is off"), ("broken", "the wire is cut")])
def test_a_tool_that_fails_fails_the_run(joined, library, tool, says):
    library.create(chain("bad", {"x": {"tool": f"maths.{tool}"}}))
    record = library.workflow("bad").run(joined)
    assert record["status"] == "failed" and says in record["error"] and "node x" in record["error"]


def test_a_slow_tool_can_be_stopped_and_has_a_limit(joined, library):
    library.create(chain("slowly", {"x": {"tool": "maths.slow"}}))
    record = library.workflow("slowly").run(joined, max_seconds=0.5)
    assert (
        record["status"] == "failed"
        and record["seconds"] < 3
        and "may still have happened" in record["error"]
    )
    threading.Timer(0.5, joined.stop_flag.set).start()
    record = library.workflow("slowly").run(joined)
    assert record["status"] == "stopped" and record["seconds"] < 3
    joined.stop_flag.clear()


def test_a_workflow_with_a_lost_server_does_not_start(library, joined, scope):
    library.create(chain("sums", {"one": {"tool": "maths.add", "with": {"a": 1}}}))
    with pytest.raises(ScopeError, match="no connected server has it"):
        library.workflow("sums").run(scope)
    card = authoring.find(
        library, None, "sums maths.add", here={"roles": set(), "tools": set(), "model": False}
    )
    assert card["workflows"][0]["can_run"] is False and card["tools"][0]["can_run"] is False


def test_a_server_that_failed_is_not_in_use(library):
    connected = Connected(from_raw({"servers": {"gone": {"url": "http://127.0.0.1:9/mcp"}}}), library)
    try:
        assert [(one["state"], one["in_use"]) for one in connected.status()] == [("failed", False)]
    finally:
        connected.close()


def test_a_whole_workflow_is_a_node(library, sweep, scope):
    library.create(sweep)
    library.create(
        chain(
            "twice",
            {"a": {"workflow": "contrast_sweep", "with": {"count": 3}}, "b": {"workflow": "contrast_sweep"}},
            {"x": "{b.defocus_m}"},
        )
    )
    library.create(chain("outer", {"c": {"workflow": "twice"}}, {"x": "{c.x}"}))
    record = library.workflow("outer").run(scope)
    assert record["status"] == "done", record["error"]
    assert (
        any(entry["node"] == "c/b/shot" for entry in record["trace"])
        and library.workflow("outer").agents() == []
    )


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
    assert (
        first[2] == ["set_optics_focus", "read_optics_focus", "answer", "give_up"]
        and "Less contrast is better" in first[1][0]["content"]
    )
    assert (
        first[1][1]["images"]
        and "Call a tool" in last[1][3]["content"]
        and "must be boolean" in last[1][-1]["content"]
    )


def test_an_agent_that_gives_up_or_never_ends_fails_the_run(library, scope):
    workflow = looped(library)
    record = run(workflow, scope, model=Script([("give_up", {"reason": "the image is black"})]))
    assert record["status"] == "failed" and "the image is black" in record["error"]
    record = run(workflow, scope, model=Script(*["hm"] * 4))
    assert record["status"] == "failed" and "no answer in 4 turns" in record["error"]
    with pytest.raises(ScopeError, match="no model is set"):
        run(workflow, scope)


def test_an_agent_uses_only_its_tools_and_stays_in_their_limits(library, scope):
    workflow = looped(library)
    script = Script(
        [("set_stage_move", {"x_m": 1e-6})],
        [("set_optics_focus", {"defocus_m": 1})],
        [("answer", {"good_enough": True})],
    )
    record = run(workflow, scope, model=script)
    heard = [message["content"] for message in script.heard[-1][1] if message["role"] == "tool"]
    assert (
        record["status"] == "done"
        and "no tool set_stage_move" in heard[0]
        and "above its maximum" in heard[1]
    )
    assert scope.state["stage.move"]["x_m"] == 0 and scope.state["optics.focus"]["defocus_m"] == 1e-6


def test_an_agent_can_run_workflows_but_not_itself(library, sweep, scope):
    library.create(sweep)
    library.create({**judge, "name": "defocus_agent", "inputs": {}, "tools": ["contrast_sweep"]})
    record = run(
        library.workflow("defocus_agent"),
        scope,
        model=Script([("contrast_sweep", {"count": 5})], [("answer", {"good_enough": True})]),
    )
    assert record["status"] == "done" and any(
        entry["node"] == "contrast_sweep/focus" for entry in record["trace"]
    ), record["error"]
    reply = authoring.manage(
        library,
        "patch",
        "contrast_sweep",
        {"nodes": {"focus": {"agent": "defocus_agent"}}},
    )
    assert "run itself" in " ".join(reply["problems"])
    assert "used by defocus_agent" in authoring.manage(library, "delete", "contrast_sweep")["problems"][0]


def test_a_supervisor_works_itself_and_hands_a_task_to_an_agent(library, scope):
    library.create({**judge, "name": "checker", "inputs": {}})
    library.create({**judge, "name": "supervisor", "inputs": {}, "tools": ["optics.focus", "checker"]})
    script = Script(
        [("set_optics_focus", {"defocus_m": 2e-6}), ("checker", {})],
        [("read_optics_focus", {}), ("answer", {"good_enough": True})],
        [("answer", {"good_enough": False, "why": "checked by the helper"})],
    )
    record = run(library.workflow("supervisor"), scope, model=script)
    assert record["status"] == "done", record["error"]
    assert [tools for _, _, tools in script.heard][:2] == [
        ["set_optics_focus", "read_optics_focus", "checker", "answer", "give_up"],
        ["set_optics_focus", "read_optics_focus", "answer", "give_up"],
    ]
    helper_said = [m["content"] for m in script.heard[2][1] if m.get("tool") == "checker"]
    assert '"good_enough": true' in helper_said[0] and scope.state["optics.focus"]["defocus_m"] == 2e-6
    assert any(entry["node"] == "checker/read_optics_focus" for entry in record["trace"])
    assert library.workflow("supervisor").agents() == ["checker", "supervisor"]
    assert "used by supervisor" in authoring.manage(library, "delete", "checker")["problems"][0]


def test_an_agent_cannot_hand_a_task_back_to_itself(library):
    library.create({**judge, "name": "helper", "inputs": {}})
    library.create({**judge, "name": "boss", "inputs": {}, "tools": ["helper"]})
    reply = authoring.manage(library, "patch", "helper", {"tools": ["boss"]})
    assert "run itself" in " ".join(reply["problems"]), reply


@pytest.mark.parametrize(
    "change, says",
    [
        ({"skill": ""}, "skill is empty"),
        ({"answer": {}}, "answer is empty"),
        ({"answer": {"a": {"type": "image"}}}, "answer with an image"),
        ({"tools": ["optics.focsu"]}, "Did you mean optics.focus"),
        ({"tools": ["contrast"]}, "is a step"),
        ({"nodse": {}}, "unknown key"),
        ({"max_turns": 0}, "max_turns"),
        ({"tools": ["nothing_here"]}, "no workflow"),
    ],
)
def test_a_bad_agent_is_refused(library, change, says):
    reply = authoring.manage(library, "create", "", {**judge, **change})
    assert says in " ".join(reply["problems"]), reply


class Answering(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.heard.append((self.path, body, self.headers.get("Authorization")))
        args = {"good_enough": True}
        call = {
            "id": "c1",
            "function": {
                "name": "answer",
                "arguments": args if self.path == "/api/chat" else json.dumps(args),
            },
        }
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
        reply = json.dumps(
            {"message": message} if self.path == "/api/chat" else {"choices": [{"message": message}]}
        ).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *_):
        return


@pytest.mark.parametrize("path, hears", [("", "/api/chat"), ("/v1", "/v1/chat/completions")])
def test_both_kinds_of_model_server(library, scope, monkeypatch, path, hears):
    web = ThreadingHTTPServer(("127.0.0.1", 0), Answering)
    web.heard = []
    threading.Thread(target=web.serve_forever, daemon=True).start()
    monkeypatch.setenv("TEST_MODEL_KEY", "hush")
    library.create(judge)
    library.create(
        chain(
            "ask_once",
            {
                "shot": {"act": "acquire.image", "with": {"size": 64}},
                "judge": {"agent": "focus_judge", "with": {"image": "{shot.image}"}},
            },
            {"ok": "{judge.good_enough}"},
        )
    )
    record = run(
        library.workflow("ask_once"),
        scope,
        model=Model(
            AgentSettings(
                url=f"http://127.0.0.1:{web.server_port}{path}", model="m", key_env="TEST_MODEL_KEY"
            )
        ),
    )
    web.shutdown()
    assert record["outputs"] == {"ok": True}, record["error"]
    assert (
        web.heard[0][0] == hears
        and web.heard[0][2] == "Bearer hush"
        and "hush" not in json.dumps(record, default=str)
    )
    assert base64.b64decode(picture(np.zeros((9, 9)))).startswith(b"\x89PNG")


def test_a_model_that_is_off_fails_the_run(library, scope):
    library.create({**judge, "inputs": {}})
    record = run(
        library.workflow("focus_judge"),
        scope,
        model=Model(AgentSettings(url=f"http://127.0.0.1:{free_port()}", model="m")),
    )
    assert record["status"] == "failed" and "did not answer" in record["error"]


def test_the_apps_servers_become_nodes_and_leave_again(analysis, library):
    made = make_server(library, from_raw({"search": {"model": ""}}))

    async def go():
        async with Client(made) as client:

            async def call(tool, **args):
                return (await client.call_tool(tool, args)).structured_content

            listed = [
                {"name": "My Maths!", "url": analysis[1].replace("127.0.0.1", "localhost")},
                {"name": "people", "url": "http://127.0.0.1:1/mcp", "role": "operator"},
                {"name": "gone", "url": f"http://127.0.0.1:{free_port()}/mcp"},
            ]
            first = await call("set_connected_servers", servers=listed)
            found = await call("find_nodes", query="add two numbers", kind="tool")
            saved = await call(
                "draft_workflow",
                action="create",
                spec=json.dumps(
                    chain(
                        "sums", {"one": {"tool": "my_maths.add", "with": {"a": 1}}}, {"x": "{one.value.sum}"}
                    )
                ),
            )
            ran = await call("run_workflow", name="sums")
            last = await call("set_connected_servers", servers=[])
            refused = await call("run_workflow", name="sums")
            return (
                first,
                found,
                saved,
                ran,
                last,
                refused,
                await call("set_connected_servers", servers=[{"url": 3}]),
            )

    first, found, saved, ran, last, refused, bad = anyio.run(go)
    made.runner.close()
    states = {one["name"]: one["state"] for one in first["servers"]}
    assert states == {"my_maths": "connected", "gone": "failed"} and first["microscope"] is None
    assert found["tools"][0]["tool"] == "my_maths.add" and "a" in found["tools"][0]["node"]["with"]
    assert saved["ok"] and ran["outputs"] == {"x": 3.0}, ran
    assert last["servers"] == [] and "no connected server has it" in refused["error"] and not bad["ok"]


def test_this_server_and_operators_are_not_used(library):
    port = free_port()
    own = make_server(
        library,
        from_raw({"servers": {"me": {"url": f"http://127.0.0.1:{port}/mcp"}}, "search": {"model": ""}}),
    )
    listen(own, port)
    people = FastMCP("people")
    people.tool(lambda: {"role": "operator"}, name="endpoint_info")
    people.tool(lambda: "yes", name="approve_call")
    own.runner.look(10, listed=[{"name": "people", "url": listen(people, free_port())}])
    shown = {one["name"]: (one["state"], one["tools"]) for one in own.runner.scope.status()}
    own.runner.close()
    assert shown == {"me": ("refused", 0), "people": ("refused", 0)} and library.tools() == {}


def test_angstroms_saved_servers_are_read(tmp_path, analysis, library):
    file = tmp_path / "app.db"
    db = sqlite3.connect(file)
    db.execute(
        "create table mcp_server_configs(id text primary key, name text, host text, port integer, transport text, auth_token text)"
    )
    db.execute(
        "insert into mcp_server_configs values('1', 'Maths', '127.0.0.1', ?, 'streamable_http', null)",
        (int(analysis[1].split(":")[2].split("/")[0]),),
    )
    db.commit()
    scope = Connected(from_raw({"app": str(file)}), library)
    assert (
        scope.status()[0]["state"] == "connected"
        and scope.status()[0]["origin"] == "app"
        and "maths.add" in scope.tools()
    )
    db.execute("delete from mcp_server_configs")
    db.commit()
    db.close()
    scope.refresh()
    assert scope.status() == []
    scope.close()


def test_excluded_tools_are_not_offered(analysis, library):
    scope = Connected(
        from_raw({"servers": {"maths": {"url": analysis[1], "exclude": ["s*", "add"]}}}), library
    )
    assert set(scope.tools()) == {"maths.photo", "maths.refuse", "maths.broken"} == set(library.tools())
    with pytest.raises(ScopeError, match="no connected server has the tool"):
        scope.use("maths.add", {"a": 1}, 5)
    scope.close()


def test_a_picture_for_the_eye_is_not_measured(joined, library):
    library.create(
        chain(
            "look",
            {
                "see": {"tool": "maths.photo"},
                "score": {"step": "contrast", "with": {"image": "{see.images[0]}"}},
            },
        )
    )
    record = library.workflow("look").run(joined)
    assert (
        record["status"] == "failed"
        and "raw counts" in record["error"]
        and "acquire.image" in record["error"]
    )


def test_an_author_hears_what_stays_changed(library, sweep):
    spec = {**sweep, "restore": []}
    assert "optics.focus" in authoring.manage(library, "check", spec["name"], spec)["leaves_changed"]
    assert "leaves_changed" not in authoring.manage(
        library, "check", spec["name"], {**spec, "restore": ["optics.focus"]}
    )


def test_an_author_hears_when_restore_undoes_a_workflow_nodes_change(library):
    library.create(chain("lift", {"up": {"act": "stage.move", "with": {"z_m": 1e-6}}}))
    outer = chain("lift_twice", {"lift": {"workflow": "lift"}}, restore=["stage.move"])
    assert "stage.move" in authoring.manage(library, "check", outer["name"], outer)["restore_undoes"]
    assert "restore_undoes" not in authoring.manage(library, "check", outer["name"], {**outer, "restore": []})


def test_search_keeps_a_place_for_every_kind(joined, library):
    found = authoring.find(
        library, Finder(library, SearchSettings(model="")), "add a picture image of two numbers"
    )
    assert found["roles"] and found["steps"] and found["tools"]


def test_a_node_tells_what_it_ran_with(library, sweep, scope):
    library.create(sweep)
    library.create(
        chain(
            "doubling",
            {
                "shot": {
                    "act": "acquire.image",
                    "with": {"exposure_s": "{0.01 * 2 ** visits.shot}", "size": 64},
                },
                "inner": {"workflow": "contrast_sweep", "with": {"count": 3}},
            },
            {
                "exposure_s": "{shot.used.exposure_s}",
                "count": "{inner.used.count}",
                "size": "{shot.used.size}",
            },
        )
    )
    record = library.workflow("doubling").run(scope)
    assert record["outputs"] == {"exposure_s": 0.01, "count": 3, "size": 64}, record["error"]


def test_a_weak_match_fails_unless_trusted():
    noise = np.random.default_rng(1)
    a, b = noise.normal(size=(128, 128)), noise.normal(size=(128, 128))
    with pytest.raises(ValueError, match="do not match well enough"):
        steps["image_shift"].run({"before": a, "after": b, "pixel_m": 1.0, "reversed": False, "trust": 10.0})
    assert steps["image_shift"].run(
        {"before": a, "after": np.roll(a, 3, axis=1), "pixel_m": 1.0, "reversed": False, "trust": 10.0}
    )["x_px"] == pytest.approx(3, abs=0.05)
    with pytest.raises(ValueError, match="lets noise through"):
        steps["image_shift"].run({"before": a, "after": b, "pixel_m": 1.0, "reversed": False, "trust": 5.0})
    with pytest.raises(ValueError, match="same image"):
        steps["image_shift"].run({"before": a, "after": a, "pixel_m": 1.0, "reversed": False, "trust": 0.0})


def test_only_the_chosen_microscope_offers_tools(library, monkeypatch, analysis):
    monkeypatch.setattr(servers, "connect", lambda address: BenchScope())
    scope = Connected(
        from_raw(
            {
                "microscope": "left",
                "servers": {
                    "left": {"autoscript": "a:1"},
                    "right": {"autoscript": "b:1"},
                    "maths": {"url": analysis[1]},
                },
            }
        ),
        library,
    )
    shown = {one["name"]: one["in_use"] for one in scope.status()}
    assert shown == {"left": True, "right": False, "maths": True} and "maths.add" in scope.tools()
    scope.close()


def test_a_wait_can_be_stopped_and_has_a_limit(library, scope):
    library.create(
        chain("pause", {"rest": {"step": "wait", "with": {"seconds": 0.2}}}, {"waited": "{rest.seconds}"})
    )
    assert library.workflow("pause").run(scope)["outputs"]["waited"] >= 0.2
    library.create(chain("long", {"rest": {"step": "wait", "with": {"seconds": 30}}}))
    assert "time limit" in library.workflow("long").run(scope, max_seconds=1)["error"]
    threading.Timer(0.3, scope.stop_flag.set).start()
    record = library.workflow("long").run(scope)
    assert record["status"] == "stopped" and record["seconds"] < 3
    scope.stop_flag.clear()


def test_particles_outside_the_sizes_are_kept_apart():
    picture = np.full((128, 128), 100.0)
    for row, column, radius in ((30, 30, 6), (90, 90, 2), (30, 90, 6)):
        rows, columns = np.ogrid[:128, :128]
        picture[(rows - row) ** 2 + (columns - column) ** 2 <= radius**2] = 300.0
    got = steps["size_particles"].run(
        {
            "image": picture,
            "pixel_m": 1e-9,
            "smallest_m": 8e-9,
            "largest_m": 20e-9,
            "tone": "bright",
            "strength": 5.0,
            "least_aspect": 1.0,
        }
    )
    assert got["count"] == len(got["found"]) == 2 and len(got["everything"]) == 3


@pytest.mark.parametrize(
    "output, says",
    [
        ("{first(f.defocus_m.value, 42)}", "has no 'value'"),
        ("{f.defocus_m[0]}", ""),
        ("{max(f.defocus_m, key=1)}", "cannot name arguments"),
        ("{p.values[::-1]}", "cannot have a step"),
    ],
)
def test_an_expression_that_cannot_be_right_is_refused(library, scope, output, says):
    spec = chain(
        "bad_path",
        {
            "f": {"read": "optics.focus"},
            "p": {"step": "spread", "with": {"centre": 0, "span": 1, "count": 3}},
        },
        {"v": output},
    )
    problems = authoring.manage(library, "check", "bad_path", spec).get("problems", [])
    record = (
        None
        if problems
        else authoring.manage(library, "create", "bad_path", spec) and library.workflow("bad_path").run(scope)
    )
    said = " ".join(problems) or record["error"]
    assert (record is None or record["status"] == "failed") and says in said


def test_a_computed_negative_index_is_not_there_yet(library, scope):
    library.create(
        chain(
            "early",
            {
                "p": {"step": "spread", "with": {"centre": 0, "span": 2, "count": 3}},
                "f": {"step": "calculate", "with": {"value": "{first(p.values[visits.f - 1], 9)}"}},
            },
            {"v": "{f.value}", "last": "{p.values[-1]}"},
        )
    )
    assert library.workflow("early").run(scope)["outputs"] == {"v": 9, "last": 1.0}


def test_rules_and_limits_are_checked(library, scope):
    bad = authoring.manage(
        library,
        "check",
        "rules",
        chain(
            "rules",
            {"f": {"read": "optics.focus"}},
            inputs={"a": {"type": "number", "min": 5, "max": 1}, "b": {"type": "string", "choices": 5}},
        ),
    )
    assert "min is above max" in " ".join(bad["problems"]) and "choices must be a list" in " ".join(
        bad["problems"]
    )
    library.create(chain("inner_slow", {"rest": {"step": "wait", "with": {"seconds": 5}}}, max_seconds=0.3))
    library.create(chain("outer", {"in": {"workflow": "inner_slow"}}))
    record = library.workflow("outer").run(scope)
    assert record["status"] == "failed" and record["seconds"] < 2


def test_a_number_that_is_not_finite_fails_the_node(library, scope):
    spec = chain(
        "nan",
        {
            "t": {
                "step": "turning_point",
                "with": {"x": [0, 1, 2, 3], "y": [1, float("nan"), 5, 6], "kind": "lowest"},
            }
        },
    )
    assert "not a finite number" in authoring.manage(library, "check", "nan", spec)["problems"][0]
    library.create(
        chain(
            "nan",
            {
                "t": {"step": "calculate", "with": {"value": 1}},
                "c": {"step": "spread", "with": {"centre": "{t.value * 1e308 * 10}", "span": 1, "count": 3}},
            },
        )
    )
    assert "finite" in library.workflow("nan").run(scope)["error"]


def test_an_output_of_the_wrong_type_is_found_before_the_run(library):
    spread = {"step": "spread", "with": {"centre": 1, "span": 1, "count": 3}}
    wrong = chain(
        "wrong_type",
        {
            "s": spread,
            "p": {"step": "pick", "with": {"rows": "{s.values}", "name": "{s.values}", "kind": "highest"}},
        },
        inputs={"label": {"type": "list", "default": []}},
    )
    problems = authoring.manage(library, "check", "", wrong)["problems"]
    assert problems == ["node p name must be string, but {s.values} gives a list"], problems
    wrong["nodes"]["p"]["with"]["name"] = "{inputs.label}"
    problems = authoring.manage(library, "check", "", wrong)["problems"]
    assert problems == ["node p name must be string, but {inputs.label} gives a list"], problems
    right = chain(
        "right_type",
        {
            "s": spread,
            "c": {"step": "calculate", "with": {"value": 2}},
            "t": {"step": "spread", "with": {"centre": "{s.step}", "span": "{c.value}", "count": "{s.step}"}},
            "u": {"step": "spread", "with": {"centre": "{s.step + 1}", "span": 1, "count": 3}},
        },
    )
    assert authoring.manage(library, "check", "", right)["ok"]


def test_agent_tools_may_not_share_a_name(library, sweep):
    library.create(sweep)
    library.create({**sweep, "name": "answer"})
    reply = authoring.manage(library, "check", "", {**judge, "tools": ["answer", "contrast_sweep"]})
    assert "answer or give_up" in " ".join(reply["problems"])


def test_a_second_instrument_that_failed_to_load_offers_nothing(library, monkeypatch, analysis):
    monkeypatch.setattr(
        servers,
        "open_scope",
        lambda link, device=None: (_ for _ in ()).throw(
            ScopeError("more than one device here could be the microscope")
        ),
    )
    scope = Connected(from_raw({"servers": {"maths": {"url": analysis[1]}}}), library)
    assert scope.tools() == {} and scope.status()[0]["in_use"] is False
    scope.close()


def test_bad_app_addresses_are_left_out_and_said(library, analysis):
    scope = Connected(from_raw({}), library)
    scope.adopt(
        [
            {"name": "a", "url": "http://127.0.0.1:99999/mcp"},
            {"name": "b", "url": "http://me:secret@127.0.0.1:9/mcp"},
            "x",
            {"name": "ok", "url": analysis[1]},
        ]
    )
    scope.refresh()
    assert (
        [one["name"] for one in scope.status()] == ["ok"]
        and "secret" not in scope.problem
        and "left out" in scope.problem
    )
    scope.close()


def test_every_problem_is_told_even_after_a_bad_node(library):
    spec = chain(
        "many",
        {
            "zoom": {"act": "optics.magnificaton", "with": {"magnification": 1000}},
            "shot": {"act": "acquire.image"},
            "score": {"step": "contrast", "with": {"picture": "{shot.image}"}},
        },
        {"z": "{zoom.magnification}", "c": "{[one for one in score.all]}"},
    )
    said = " ".join(authoring.manage(library, "check", "many", spec)["problems"])
    assert (
        "optics.magnificaton" in said
        and "no input 'picture'" in said
        and "cannot use" in said
        and "right shape" not in said
    )


def test_two_microscopes_need_a_choice(library, monkeypatch):
    monkeypatch.setattr(servers, "connect", lambda address: BenchScope())
    raw = {"servers": {"left": {"autoscript": "a:1"}, "right": {"autoscript": "b:1"}}}
    scope = Connected(from_raw(raw), library)
    assert "more than one" in scope.problem and "left, right" in scope.problem and scope.available() == set()
    scope = Connected(from_raw({**raw, "microscope": "right"}), library)
    assert (
        scope.problem == ""
        and scope.microscope.settings.name == "right"
        and "optics.focus" in scope.available()
    )


@pytest.mark.parametrize(
    "raw, says",
    [
        ({"servers": {"a": {"url": "http://x/mcp", "autoscript": "x:1"}}}, "either url or autoscript"),
        ({"servers": {"A b": {"url": "http://x/mcp"}}}, "lowercase"),
        ({"servers": {"a": {"url": "http://me:pw@x/mcp"}}}, "token_env"),
        ({"servers": {"a": {"url": "ftp://x"}}}, "not an http"),
        ({"servers": {"a": {"url": "http://x/mcp", "exclude": "twin"}}}, "exclude must be a list"),
        ({"servers": {"a": {"url": "http://x/mcp", "scan_size": "512"}}}, "scan_size must be a whole number"),
        ({"serverz": {}}, "unknown keys"),
        ({"microscope": "b", "servers": {"a": {"url": "http://x/mcp"}}}, "not one of the enabled"),
        ({"mcp": {"http_port": "x"}}, "http_port"),
        ([], "mapping"),
    ],
)
def test_a_bad_config_is_refused(raw, says):
    with pytest.raises(ValueError, match=says):
        from_raw(raw)


def test_search_by_meaning_joins_search_by_words(library, sweep, monkeypatch):
    library.create(sweep)
    meaning = {"sharpen": 0, "contrast_sweep": 0}

    def embed(self, texts, seconds):
        return np.array(
            [
                [1.0, 0.1]
                if any(word in text for word in meaning) or "contrast sweep" in text
                else [0.1, 1.0]
                for text in texts
            ],
            np.float32,
        )

    asked = []
    monkeypatch.setattr(Finder, "_model", lambda self: "fake@1")
    monkeypatch.setattr(
        Finder, "_embed", lambda self, texts, seconds: asked.append(len(texts)) or embed(self, texts, seconds)
    )
    finder = Finder(library, SearchSettings(model="fake"))
    found = authoring.find(library, finder, "sharpen the picture", "workflow")
    assert found["best"] == ["workflow contrast_sweep"] and found["search"] == "by meaning and words"
    authoring.find(library, finder, "sharpen it again", "workflow")
    assert asked == [1, 1, 1]
    library.patch("contrast_sweep", {"description": "Another text."})
    authoring.find(library, finder, "sharpen it again", "workflow")
    assert asked == [1, 1, 1, 1, 1]
    assert fuse([0, 1, 2], [2], {0: 0.9, 1: 0.8, 2: 0.7})[0] == 2


def test_search_says_when_the_model_is_off(library, sweep):
    library.create(sweep)
    found = authoring.find(
        library,
        Finder(library, SearchSettings(url=f"http://127.0.0.1:{free_port()}")),
        "focus sweep",
        "workflow",
    )
    assert found["best"] == ["workflow contrast_sweep"] and "by words only" in found["search"]


def test_an_agent_node_takes_on_a_skill(library, scope):
    library.create(
        {
            "name": "helper",
            "description": "Any small task.",
            "skill": "Be brief.",
            "tools": ["optics.focus"],
            "answer": {"done": {"type": "boolean"}},
        }
    )
    library.create(
        {
            "name": "check_value",
            "description": "Check a value.",
            "skill": "Accept values below one.",
            "inputs": {"value": {"type": "number"}},
            "tools": ["stage.move"],
            "answer": {"accepted": {"type": "boolean"}},
        }
    )
    library.create(
        chain(
            "checked",
            {"check": {"agent": "helper", "skill": "check_value", "with": {"value": 0.5}}},
            {"ok": "{check.accepted}"},
        )
    )
    script = Script([("answer", {"accepted": True})])
    record = run(library.workflow("checked"), scope, model=script)
    assert record["outputs"] == {"ok": True}, record["error"]
    _, messages, offered = script.heard[0]
    assert (
        "Be brief." in messages[0]["content"]
        and "# Skill: check_value" in messages[0]["content"]
        and "Accept values below one." in messages[0]["content"]
    )
    assert {"set_optics_focus", "set_stage_move", "answer"} <= set(offered) and '"value": 0.5' in messages[1][
        "content"
    ]
    assert library.parents("check_value")[0]["name"] == "checked"
    wrong = [
        chain("w1", {"check": {"agent": "helper", "skill": "nothing_here"}}),
        chain("w2", {"check": {"workflow": "checked", "skill": "check_value"}}),
        chain("w3", {"check": {"agent": "helper", "skill": "check_value", "with": {"value": "x"}}}),
    ]
    problems = [entry(spec, library).problems() for spec in wrong]
    assert "nothing_here" in problems[0][0] and "unknown keys skill" in problems[1][0] and problems[2]
    twice = chain(
        "twice",
        {
            "one": {"agent": "helper", "skill": "check_value", "with": {"value": 1}},
            "two": {"agent": "helper"},
        },
    )
    assert {"stage.move", "optics.focus"} <= entry(twice, library).roles()
    assert (
        "own agent"
        in entry(chain("self", {"one": {"agent": "helper", "skill": "helper"}}), library).problems()[0]
    )


def test_the_shipped_coordinator_checks_a_defocus(tmp_path):
    shipped = workbench(tmp_path / "shipped.db")
    for name in ("coordinator", "check_defocus"):
        assert shipped.workflow(name).problems() == []
    node = chain(
        "checked",
        {"check": {"agent": "coordinator", "skill": "check_defocus", "with": {"defocus_m": 1e-7}}},
        {"ok": "{check.accepted}"},
    )
    made = entry(node, shipped)
    assert made.problems() == [] and made.ports(node["nodes"]["check"])[1]["accepted"]["type"] == "boolean"
    assert (
        made.agents() == ["check_defocus", "coordinator"]
        and "measure_defocus" in made.children()["coordinator+check_defocus"].tools
    )
    shipped.close()


def test_a_proven_workflow_keeps_the_skill_chosen_for_its_agent_node():
    from workflow_server.library.library import Drafts, Library, Verdict

    library = Library(":memory:", seed=False)
    drafts = Drafts(library, shipped=True)
    drafts.create(
        chain(
            "checked",
            {"check": {"agent": "coordinator", "skill": "check_defocus", "with": {"defocus_m": 1e-7}}},
            {"ok": "{check.accepted}"},
        ),
        "",
        "agent",
        "",
    )
    runs = [
        {"seed": s, "passed": True, "clean": True, "seconds": 1, "error": "", "measured": {}}
        for s in (1, 2, 3)
    ]
    admitted = library.admit(drafts, "checked", Verdict("t", "b", runs, 1.0, []))
    assert {"checked", "coordinator", "check_defocus"} <= set(admitted)
    assert library.latest("coordinator")["spec"] == drafts.latest("coordinator")["spec"]
    assert library.workflow("checked").check().hash() == drafts.workflow("checked").hash()


def test_an_author_hears_which_inputs_a_caller_must_give(library, sweep):
    spec = {**sweep, "inputs": {**(sweep.get("inputs") or {}), "stage_x_m": {"type": "number", "unit": "m"}}}
    notes = authoring.manage(library, "check", spec["name"], spec)
    assert notes["caller_must_give"].startswith("stage_x_m")
