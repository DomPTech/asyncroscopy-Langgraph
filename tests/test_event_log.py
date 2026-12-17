import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import BenchScope
from test_nodes import looped

from workflow_server.authoring.model_writes_workflows import Author
from workflow_server.graph.agents import Model
from workflow_server.graph.graph import run
from workflow_server.server import make_server
from workflow_server.settings import AgentSettings
from workflow_server.utils import event_log
from workflow_server.utils.event_log import Event


@pytest.fixture
def log(tmp_path):
    event_log.start(tmp_path / "logs")
    yield lambda event=None: [
        line for line in event_log.lines(tmp_path / "logs") if event in (None, line["event"])
    ]
    event_log.stop()


@pytest.fixture
def model_server():
    """An Ollama-style model server that gives its turns in order, with token counts."""

    class Answer(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            call = self.server.turns.pop(0)
            if call is None:
                self.send_error(500, "broken")
                return
            name, args = call
            calls = [{"id": "1", "function": {"name": name, "arguments": args}}] if name else []
            body = {
                "message": {"content": "", "tool_calls": calls},
                "prompt_eval_count": 100,
                "eval_count": 7,
            }
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.url = f"http://127.0.0.1:{server.server_port}"
    yield server
    server.shutdown()
    server.server_close()


def test_a_run_with_an_agent_logs_its_tokens_tools_and_nodes(library, scope, log, model_server):
    model_server.turns = [("read_optics_focus", {}), ("answer", {"good_enough": True})]
    model = Model(AgentSettings(url=model_server.url, model="m"))
    record = run(looped(library), scope, model=model)
    assert record["status"] == "done", record["error"]
    (done,) = log(Event.RUN)
    assert (done["model_calls"], done["tokens_read"], done["tokens_written"]) == (2, 200, 14)
    assert done["status"] == "done" and done["role_calls"] == record["role_calls"]
    assert [line["calls"] for line in log(Event.MODEL)] == [["read_optics_focus"], ["answer"]]
    assert any(line["node"].endswith("read_optics_focus") for line in log(Event.NODE))
    assert {line["run_id"] for line in log()} == {record["run_id"]}


def test_a_model_that_writes_is_logged_with_the_tools_it_called(library, log, model_server, tmp_path):
    model_server.turns = [None, ("view_workflow", {"name": "nope"}), ("", {})]
    author = Author(Model(AgentSettings(url=model_server.url, model="m")), make_server(library))
    event_log.start(tmp_path / "logs")
    talk = asyncio.run(author.write("find focus"))
    assert talk["usage"] == {"model_calls": 2, "tokens_read": 200, "tokens_written": 14}
    (whole,) = log(Event.CONVERSATION)
    assert whole["tokens_read"] == 200 and whole["tool_calls"] == 1 and whole["task"] == "find focus"
    assert "500" in log(Event.MODEL)[0]["error"]
    assert {line["conversation"] for line in log(Event.MODEL)} == {whole["conversation"]}
    (tool,) = log(Event.TOOL)
    assert tool["tool"] == "view_workflow" and tool["arguments"] == {"name": "nope"}
    assert "there is no workflow 'nope'" in tool["error"]


def test_a_failed_call_says_its_error_type_wait_and_microscope(library, log):
    class ApiException(Exception):
        """Stands in for autoscript_core.common.ApiException, which a hung twin gives after its own wait."""

    class Hung(BenchScope):
        address = "127.0.0.1:7524"

        def _get(self, role):
            raise ApiException("TimeoutError: ")

    library.create(
        {
            "name": "read_focus",
            "description": "Read the focus.",
            "nodes": {"look": {"read": "optics.focus"}},
            "edges": [["start", "look"], ["look", "end"]],
            "outputs": {"defocus_m": "{look.defocus_m}"},
        }
    )
    record = run(library.workflow("read_focus"), Hung())
    assert record["status"] == "failed"
    assert "read optics.focus failed after 0.0 s on bench at 127.0.0.1:7524: " in record["error"]
    assert record["error"].endswith(".ApiException: TimeoutError: ")
    (line,) = log(Event.RUN)
    assert line["address"] == "127.0.0.1:7524" and line["error"] == record["error"]
