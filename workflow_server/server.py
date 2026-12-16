import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as NotYet
from typing import Annotated, Any, Callable

from fastmcp import FastMCP
from fastmcp.exceptions import ValidationError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from mcp.types import CallToolRequestParams
from pydantic import WithJsonSchema

from . import authoring
from .agents import Model
from .graph import Entry, run
from .library import Library
from .scope import Scope, plain
from .search import Finder
from .servers import Connected
from .settings import Settings
from .standalone import Names, RunStatus, TraceEntry

longest_wait = 100.0
Object = Annotated[Any, WithJsonSchema({"type": "object"})]
ServerList = Annotated[Any, WithJsonSchema({"type": "array", "items": {"type": "object"}})]
services = {
    "workflows": {"list": "find_nodes", "get": "view_workflow", "run": "run_workflow", "status": "workflow_status", "stop": "stop_workflow",
                  "list_runs": "list_runs", "list_blocks": "find_nodes"},
    "skills": {"manage": "draft_workflow", "servers": "connected_servers"},
    "servers": {"update": "set_connected_servers"}}
Live = dict[str, Any]
Reply = authoring.Reply
acting = {"run_workflow": "high", "stop_workflow": "low"}
policy = ("Workflows written by agents run on the connected instruments without a separate approval here. An instrument's own server still applies its "
          "approvals and limits to every call. A direct connection refuses anything but a known simulator.")
instructions = (f"A library of microscope workflows. Each one is a graph whose nodes are microscope roles, calculations, tools of connected servers, agents or other workflows. "
                f"1. find_nodes with the task. 2. If a workflow fits, run_workflow. 3. If none fits, read view_workflow with name {authoring.manual_name}, then draft_workflow, then run_workflow. {policy}")


class Lenient(Middleware):
    async def on_call_tool(self, context: MiddlewareContext[CallToolRequestParams], call_next: CallNext[CallToolRequestParams, ToolResult]) -> ToolResult:
        given = dict(context.message.arguments or {})
        given.pop("with_tiles", None)
        try:
            return await call_next(context.copy(message=context.message.model_copy(update={"arguments": given})))
        except ValidationError as problem:
            found = problem.__cause__.errors() if hasattr(problem.__cause__, "errors") else []
            problems = [f"{'.'.join(map(str, one['loc']))}: {one['msg']}" for one in found] or [str(problem)]
            return ToolResult(structured_content=authoring.fail(problems, "nothing was done. Call the tool again with the inputs it lists"))


class RunQueue:
    """The server's runs: one at a time on the microscope, each in the worker thread, with the live records of the latest 50."""

    def __init__(self, library: Library, open_scope: Callable[[], Scope] | None = None, model: Model | None = None) -> None:
        self.library = library
        self.open_scope = open_scope
        self.model = model
        self.worker = ThreadPoolExecutor(1, "microscope")
        self.lock = threading.Lock()
        self.scope: Scope | None = None
        self.roles: set[str] | None = None
        self.opening: Future | None = None
        self.problem = "" if open_scope else "this server was started without a microscope; the person must name its servers in the config"
        self.looked = 0.0
        self.runs: dict[str, Live] = {}

    def ready(self, listed: list[Any] | None = None, needed: set[str] | None = None) -> Scope:
        try:
            if self.scope:
                try:
                    if listed is not None:
                        self.scope.adopt(listed)
                    self.scope.refresh(needed)
                except Exception:
                    self.drop()
            if not self.scope:
                scope = self.open_scope()
                if listed is not None:
                    scope.adopt(listed)
                    scope.refresh()
                self.scope = scope
            self.roles, self.problem = set(self.scope.available()), getattr(self.scope, "problem", "")
            return self.scope
        except Exception as problem:
            self.roles = set()
            self.problem = f"the microscope cannot be reached: {problem}"
            raise
        finally:
            self.looked = time.monotonic()

    def drop(self) -> None:
        scope, self.scope = self.scope, None
        try:
            if scope:
                scope.close()
        except Exception:
            return

    def look(self, wait_s: float = 5.0, again: bool = False, listed: list[Any] | None = None) -> None:
        if not self.open_scope:
            return
        old = self.roles is None or self.problem
        if listed is None and (self.current() or not (again or (old and (not self.looked or time.monotonic() - self.looked > 30)))):
            return
        if listed is not None or self.opening is None or self.opening.done():
            self.opening = self.worker.submit(self.ready, listed)
        try:
            self.opening.result(wait_s)
        except NotYet:
            self.problem = self.problem or "the servers have not answered yet"
        except Exception:
            return

    def here(self) -> dict[str, Any] | None:
        self.look()
        return {"roles": self.roles, "tools": set(self.scope.tools()) if self.scope else set(), "model": bool(self.model)} if self.roles is not None else None

    def current(self) -> Live | None:
        return next((live for live in self.runs.values() if not live["ended"].is_set()), None)

    def start(self, name: str, inputs: Any) -> Live:
        again = "nothing was run. Fix this and call run_workflow again"
        try:
            workflow = self.library.workflow(name).check()
            inputs = authoring.unpack(inputs, "inputs") or {}
            if not isinstance(inputs, dict):
                raise ValueError(f"inputs must be an object of name: value, not {type(inputs).__name__}")
            workflow.check_inputs(inputs)
        except (KeyError, ValueError) as problem:
            return {**authoring.fail(authoring.say(problem), again), "state": RunStatus.REFUSED}
        if not self.open_scope:
            return {**authoring.fail(self.problem, "nothing was run. Tell the user"), "state": RunStatus.REFUSED}
        with self.lock:
            busy = self.current()
            if busy:
                return {**authoring.fail(f"run {busy['run_id']} of {busy['workflow']} is still going, and the microscope does one run at a time",
                                         f"nothing was run. Wait with workflow_status and run_id {busy['run_id']}, then call run_workflow again"), "state": RunStatus.REFUSED}
            live = {"run_id": uuid.uuid4().hex[:12], "workflow": workflow.name, "status": RunStatus.RUNNING, "inputs": inputs, "outputs": {}, "error": "",
                    "started": time.time(), "trace": [], "ended": threading.Event(), "stopping": False, "left_changed": sorted(workflow.leaves())}
            self.runs[live["run_id"]] = live
            for old in list(self.runs)[:-50]:
                del self.runs[old]
            self.worker.submit(self.work, live, workflow)
        return live

    def work(self, live: Live, workflow: Entry) -> None:
        try:
            if self.scope:
                self.scope.stop_flag.clear()
            scope = self.ready(needed={name.split(".")[0] for name in workflow.outside()})
            with self.lock:
                scope.calls.clear()
                if live["stopping"]:
                    scope.stop_flag.set()
            record = run(workflow, scope, live["inputs"], on_event=live["trace"].append, run_id=live["run_id"], model=self.model)
            live.update(record)
            self.library.save_run(record)
            live["lesson"] = authoring.learn(self.library, record)
        except Exception as problem:
            if live["status"] == RunStatus.RUNNING:
                live["status"] = RunStatus.REFUSED
            live["error"] = "; ".join(dict.fromkeys(part for part in (live["error"], authoring.say(problem), self.problem) if part and part not in live["error"]))
        finally:
            live.setdefault("seconds", round(time.time() - live["started"], 2))
            live["ended"].set()

    def find(self, run_id: str) -> Live:
        return self.runs.get(run_id) or self.library.run_record(run_id)

    def stop(self, run_id: str) -> Live:
        record = self.find(run_id)
        with self.lock:
            if "ended" in record and not record["ended"].is_set():
                record["stopping"] = True
                if self.scope:
                    self.scope.stop_flag.set()
        return record

    def close(self) -> None:
        live = self.current()
        if live:
            self.stop(live["run_id"])
        self.worker.submit(self.drop)
        self.worker.shutdown(wait=True)

    def progress(self) -> dict[str, Any]:
        calls = list(self.scope.calls) if self.scope else []
        failed = [call for call in calls if call["error"]]
        return {"tool_calls": len(calls), "acquisitions": sum(call["role"].startswith("acquire.") for call in calls),
                "last_call": calls[-1]["role"] if calls else None, "failed_calls": len(failed)}


def brief_step(entry: TraceEntry) -> Names:
    return {key: plain(value, 4) if key in ("given", "gave") else value for key, value in entry.items() if key != "seconds"}


def reply(record: Live, runner: RunQueue | None = None, wait_s: float = 0.0) -> Reply:
    ended = record.get("ended")
    if ended:
        ended.wait(max(0.0, min(float(wait_s), longest_wait)))
    state, trace = record["status"], list(record.get("trace") or [])
    going = state == RunStatus.RUNNING and ended and not ended.is_set()
    out = {"ok": state in (RunStatus.RUNNING, RunStatus.DONE), "run_id": record["run_id"], "workflow": record["workflow"], "state": state, "started": record["started"],
           "inputs": plain(record["inputs"], 8)}
    if record.get("outputs"):
        out["outputs"] = plain(record["outputs"], 8)
    if record["error"]:
        out["error"] = record["error"]
    if trace and state != RunStatus.DONE:
        out["at_node"] = trace[-1]["node"]
    if going:
        out["progress"] = {**runner.progress(), "step": out.get("at_node")}
        return {**out, "next": f"still running. Call workflow_status with run_id {record['run_id']}, or stop_workflow to end it"}
    out.update(ended=record["started"] + (record.get("seconds") or 0), seconds=record.get("seconds"), calls=record.get("role_calls"))
    if record.get("left_changed"):
        out["left_changed"] = record["left_changed"]
    if record.get("lesson"):
        out["lesson"] = record["lesson"]
    if state == RunStatus.FAILED:
        out["last_steps"] = [brief_step(entry) for entry in trace[-3:]]
    out["next"] = {RunStatus.DONE: "Execution finished. Report outputs and left_changed. Scientific accuracy and benchmark results remain unverified.",
                   RunStatus.FAILED: "read error and last_steps. Fix the inputs, or patch the workflow with draft_workflow and say in reason what was wrong. Then run it again",
                   RunStatus.STOPPED: "it was stopped. Do not start it again unless the user asks",
                   RunStatus.REFUSED: "nothing was run. Tell the user the error"}.get(state, "")
    return out


def make_server(library: Library, settings: Settings | None = None, open_scope: Callable[[], Scope] | None = None, model: Model | None = None) -> FastMCP:
    settings = settings or Settings()
    instance = uuid.uuid4().hex

    def connected() -> Scope:
        return Connected(settings, library, instance)

    model = model or (Model(settings.agent) if settings.agent.model else None)
    runner = RunQueue(library, open_scope or connected, model)
    finder = Finder(library, settings.search)
    server = FastMCP(settings.name, instructions=instructions, middleware=[Lenient()])
    server.runner = runner
    reads = {"readOnlyHint": True}

    @server.tool(output_schema=None, annotations=reads)
    def endpoint_info() -> dict:
        """What this server offers, for apps."""
        names = list(dict.fromkeys(name for group in services.values() for name in group.values()))
        info = runner.scope.info() if runner.scope else {}
        return {"role": "agent_server", "name": settings.name, "instance": instance, "services": services, "urls": {},
                "tools": {name: {"acts": name in acting} for name in names}, "risks": {name: acting.get(name, "low") for name in names},
                "simulated": info.get("simulated"), "approvals": policy, "agent_model": settings.agent.model or None,
                "microscope": {"backend": runner.scope.kind if runner.scope else None, "connected": bool(runner.roles), "problem": runner.problem}}

    @server.tool(output_schema=None, annotations=reads)
    def find_nodes(query: str = "", kind: str = "", limit: int = 10) -> dict:
        """Search everything this library can use, by meaning: whole workflows, agents, microscope roles, calculation steps and the tools of connected servers.
        Call this first for every task, with the task in plain words. If a workflow fits, start it with run_workflow.
        To build a workflow, call it again with exact names, for example "optics.focus contrast", to get their inputs, units and outputs.
        kind keeps one of: workflow, agent, role, step, tool. An empty query lists all names, with the workflows that can run now first.
        Each workflow card names the servers it needs: "microscope" for its roles, and the server of each tool node."""
        found = authoring.find(library, finder, query, kind, max(1, min(int(limit), 30)), runner.here())
        return {**found, "microscope": runner.problem} if runner.problem else found

    @server.tool(output_schema=None, annotations=reads)
    def view_workflow(name: str = "", part: str = "") -> dict:
        """Read one workflow or agent: its guide, inputs, outputs and nodes. part gives one thing only: guide, spec, mermaid, lessons, runs, versions or a node name.
        The name write_a_workflow gives the manual. Read it before you use draft_workflow."""
        return authoring.view(library, name, part)

    @server.tool(output_schema=None)
    def draft_workflow(action: str = "", name: str = "", spec: Object = None, guide: str | None = None, reason: str = "") -> dict:
        """Write a workflow, or an agent that a workflow can use. action is create, patch, delete or check. check finds the problems and saves nothing.
        spec is one object. A workflow has description, inputs, nodes, edges and outputs. An agent has description, inputs, skill, tools and answer.
        For patch, spec holds only what changes. guide is Markdown for the next user. reason is the user's request, or what a patch fixes.
        Read view_workflow with name write_a_workflow first."""
        return authoring.manage(library, action, name, spec, guide, reason, finder=finder)

    @server.tool(output_schema=None)
    def run_workflow(name: str = "", inputs: Object = None, wait_s: float = 30.0) -> dict:
        """Run a workflow on the connected instruments. inputs holds only the values that differ from the defaults.
        It waits up to wait_s seconds (at most 100). If state is still running, call workflow_status with the run_id."""
        started = runner.start(name, inputs)
        return started if "run_id" not in started else reply(started, runner, wait_s)

    @server.tool(output_schema=None, annotations=reads)
    def workflow_status(run_id: str = "", wait_s: float = 30.0) -> dict:
        """See how a run is going, or its result. It waits up to wait_s seconds (at most 100) for the run to end."""
        try:
            return reply(runner.find(run_id), runner, wait_s)
        except KeyError as problem:
            return authoring.fail(authoring.say(problem), "call list_runs for the run ids")

    @server.tool(output_schema=None)
    def stop_workflow(run_id: str = "") -> dict:
        """Stop a run before its next instrument call. Settings the workflow promised to restore are put back."""
        try:
            return reply(runner.stop(run_id), runner, 15.0)
        except KeyError as problem:
            return authoring.fail(authoring.say(problem), "call list_runs for the run ids")

    @server.tool(output_schema=None, annotations=reads)
    def list_runs(limit: int = 10, name: str = "") -> dict:
        """List the latest runs, newest first. name keeps the runs of one workflow."""
        live = [record for record in reversed(list(runner.runs.values())) if not name or record["workflow"] == name]
        known = {record["run_id"] for record in live}
        rows = live + [row for row in library.runs(name or None, max(1, limit)) if row["run_id"] not in known]
        rows = sorted(rows, key=lambda row: -row["started"])[:max(1, limit)]
        return {"ok": True, "runs": [{"run_id": row["run_id"], "workflow": row["workflow"], "state": row["status"], "started": row["started"],
                                      "ended": None if row["status"] == RunStatus.RUNNING else row["started"] + (row.get("seconds") or 0),
                                      **({"error": row["error"][:200]} if row["error"] else {})} for row in rows]}

    def shown() -> Reply:
        scope = runner.scope
        return {"ok": True, "microscope": scope.microscope.settings.name if getattr(scope, "microscope", None) else None, "problem": runner.problem,
                "servers": scope.status() if hasattr(scope, "status") else []}

    @server.tool(output_schema=None, annotations=reads)
    def connected_servers() -> dict:
        """List the servers whose tools a workflow can use as nodes, with their state, and which one is the microscope."""
        runner.look(10.0, again=True)
        return shown()

    @server.tool(output_schema=None)
    def set_connected_servers(servers: ServerList = None) -> dict:
        """For apps: give the list of servers the app is connected to. It replaces the list the app gave before."""
        if not isinstance(servers, list) or len(servers) > 50 or not all(isinstance(one, dict) and isinstance(one.get("name"), str) and isinstance(one.get("url"), str) and one["url"] for one in servers):
            return authoring.fail("servers must be a list of at most 50 objects with name and url as text", "nothing was changed")
        runner.look(5.0, listed=servers)
        return shown()

    return server


def serve(library: Library, settings: Settings) -> None:

    server = make_server(library, settings)
    server.runner.look(0.0)
    try:
        server.run(transport="http", host=settings.http_host, port=settings.http_port, show_banner=False, host_origin_protection=False if settings.allow_network else "auto")
    finally:
        server.runner.close()
