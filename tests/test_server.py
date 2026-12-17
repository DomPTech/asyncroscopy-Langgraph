import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import anyio
import pytest
from conftest import BenchScope
from fastmcp import Client

from workflow_server import server as serving
from workflow_server.library.library import Drafts, Library
from workflow_server.settings import from_raw

with socket.create_server(("127.0.0.1", 0)) as free:
    port = free.getsockname()[1]
quiet = from_raw({"search": {"url": "http://127.0.0.1:9", "model": "none"}})
address = f"http://127.0.0.1:{port}/mcp"


class SlowScope(BenchScope):
    pause = 0.0

    def _do(self, role, args):
        time.sleep(self.pause)
        return super()._do(role, args)


class Bench:
    def __init__(self):
        self.scopes = []

    def open(self):
        self.scopes.append(SlowScope())
        return self.scopes[-1]

    def raw(self, tool, **arguments):
        async def go():
            async with Client(address) as client:
                return await client.call_tool(tool, arguments, raise_on_error=False)

        return anyio.run(go)

    def call(self, tool, **arguments):
        result = self.raw(tool, **arguments)
        assert not result.is_error, result.content
        assert json.loads(result.content[0].text) == result.structured_content
        return result.structured_content


def listen(library, open_scope):
    made = serving.make_server(library, quiet, open_scope)
    thread = threading.Thread(
        daemon=True,
        target=lambda: anyio.run(
            lambda: made.run_http_async(
                host="127.0.0.1", port=port, show_banner=False, host_origin_protection="auto", sockets=[plug]
            )
        ),
    )
    plug = socket.create_server(("127.0.0.1", port))
    thread.start()
    return made


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    bench = Bench()
    library = Drafts(Library(tmp_path_factory.mktemp("server") / "library.db", seed=False))
    made = listen(library, bench.open)
    bench.server, bench.library = made, library
    yield bench
    made.runner.close()


@pytest.fixture
def bench(line, sweep):
    if not line.library.latest("contrast_sweep"):
        assert line.call("draft_workflow", action="create", spec=json.dumps(sweep), reason="please focus")[
            "ok"
        ]
    if line.scopes:
        line.scopes[-1].pause = 0.0
    return line


def test_tools_find_draft_run_status_and_stop(bench):
    reply = bench.call("run_workflow", name="contrast_sweep", inputs=json.dumps({"count": 5}), wait_s=20)
    assert reply["state"] == "done" and reply["calls"] == 12 and "defocus_m" in reply["outputs"], reply
    assert bench.library.run_record(reply["run_id"])["status"] == "done"
    assert bench.call("workflow_status", run_id=reply["run_id"])["state"] == "done"
    assert bench.call("find_nodes", query="focus")["workflows"][0]["can_run"] is True
    bench.call("draft_workflow", action="patch", name="contrast_sweep", spec={"restore": ["optics.focus"]})
    scope = bench.scopes[-1]
    before, scope.pause = scope.state["optics.focus"]["defocus_m"], 0.2
    started = bench.call("run_workflow", name="contrast_sweep", wait_s=0.5)
    assert started["state"] == "running" and started["progress"]["tool_calls"] and started["at_node"]
    listed = bench.call("list_runs")["runs"][0]
    assert listed["run_id"] == started["run_id"] and listed["state"] == "running"
    ended = bench.call("stop_workflow", run_id=started["run_id"])
    assert ended["state"] == "stopped" and ended["seconds"] < 3
    assert scope.state["optics.focus"]["defocus_m"] == before
    assert bench.library.run_record(started["run_id"])["status"] == "stopped"
    assert (
        bench.call("run_workflow", name="contrast_sweep", inputs={"count": 3}, wait_s=20)["state"] == "done"
    )


def test_two_runs_at_once_give_one_run(bench):
    bench.scopes[-1].pause = 0.05
    with ThreadPoolExecutor(2) as pool:
        replies = list(
            pool.map(lambda _: bench.call("run_workflow", name="contrast_sweep", wait_s=20), range(2))
        )
    assert sorted(reply["state"] for reply in replies) == ["done", "refused"]
    refused = next(reply for reply in replies if reply["state"] == "refused")
    done = next(reply for reply in replies if reply["state"] == "done")
    assert done["run_id"] in refused["problems"][0] and "run_id" not in refused


def test_mistakes_and_failures_are_answers_and_not_errors(bench):
    bad = bench.call("draft_workflow", action="check", name="other", spec="{'nodes': 1}")
    assert not bad["ok"] and "not valid JSON" in bad["problems"][0]
    picture = {"description": "x", "nodes": {"a": {"act": "acquire.picture"}}, "edges": []}
    assert (
        "Did you mean"
        in bench.call("draft_workflow", action="create", name="other", spec=picture)["problems"][0]
    )
    for tool, arguments, expected in [
        ("run_workflow", {"name": "nothing"}, ""),
        ("run_workflow", {"name": "contrast_sweep", "inputs": {"count": 99}}, "above its maximum"),
        ("workflow_status", {"run_id": "x"}, "no run"),
        ("stop_workflow", {"run_id": "x"}, "no run"),
    ]:
        reply = bench.call(tool, **arguments)
        assert reply.get("state", "refused") == "refused" and expected in reply["problems"][0], (tool, reply)
    bench.scopes[-1].fail_on = "acquire.image"
    reply = bench.call("run_workflow", name="contrast_sweep", wait_s=20)
    bench.scopes[-1].fail_on = None
    assert reply["state"] == "failed" and reply["at_node"] == "shot"
    assert "broken on purpose" in reply["last_steps"][-1]["error"] and len(json.dumps(reply)) < 3000



def test_a_run_the_server_lost_in_a_restart_is_marked_failed(tmp_path):
    library = Library(tmp_path / "library.db", seed=False)
    started = time.time() - 700
    record = {"run_id": "lost", "workflow": "w", "hash": "h", "backend": "bench", "inputs": {}, "outputs": {}}
    library.save_run({**record, "status": "running", "error": "", "started": started})
    library.save_progress("lost", [{"node": "scan"}], 30.0)
    library.end_lost_runs(600)
    lost = library.run_record("lost")
    assert lost["status"] == "failed" and "server stopped" in lost["error"] and lost["trace"] == [{"node": "scan"}]
    library.save_run({**record, "run_id": "going", "status": "running", "error": "", "started": time.time()})
    library.end_lost_runs(600)
    assert library.run_record("going")["status"] == "running"
