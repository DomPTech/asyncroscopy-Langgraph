"""The MCP server that agents use: its tools, and the queue that does one run at a time on the microscope."""

import json
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as NotYet
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Callable

from fastmcp import FastMCP
from fastmcp.exceptions import ValidationError
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import ToolResult
from mcp.types import CallToolRequestParams
from pydantic import WithJsonSchema

from .authoring import authoring
from .authoring.read_spec import unpack
from .authoring.skill_source import Skills, open_skills
from .core.scope import Scope, plain
from .core.walk_workflow import Names, RunStatus, TraceEntry
from .graph.agents import Model
from .graph.graph import Entry, run
from .library.library import Library
from .library.search import Finder
from .microscopes.servers import Connected
from .settings import Settings
from .utils import event_log
from .utils.event_log import Event

longest_wait = 100.0
Object = Annotated[Any, WithJsonSchema({"type": "object"})]
ServerList = Annotated[Any, WithJsonSchema({"type": "array", "items": {"type": "object"}})]
services = {
    "workflows": {
        "list": "find_nodes",
        "get": "view_workflow",
        "run": "run_workflow",
        "status": "workflow_status",
        "stop": "stop_workflow",
        "list_runs": "list_runs",
        "list_blocks": "find_nodes",
    },
    "skills": {"manage": "draft_workflow", "servers": "connected_servers"},
    "servers": {"update": "set_connected_servers"},
}
Live = dict[str, Any]
Reply = authoring.Reply
acting = {"run_workflow": "high", "stop_workflow": "low"}
unlogged = {"set_connected_servers"}
policy = (
    "Workflows written by agents run on the connected instruments without a separate approval here. An instrument's own server still applies its "
    "approvals and limits to every call. A direct connection refuses anything but a known simulator."
)
instructions = (
    f"A library of microscope workflows. Each one is a graph whose nodes are microscope roles, calculations, tools of connected servers, agents or other workflows. "
    f"1. find_nodes with the task. 2. If a workflow fits, run_workflow. 3. If none fits, read view_workflow with name {authoring.manual_name}, then draft_workflow, then run_workflow. {policy}"
)


after_run = {
    RunStatus.DONE: "it ran without an error, which does not mean it did what the user asked. "
    "Compare each output with the user's goal, in the same unit (outputs are in metres, radians and seconds). "
    "Then tell the user the outputs, whether they meet the goal, and any setting in left_changed",
    RunStatus.FAILED: "read error and last_steps. Fix the inputs, or patch the workflow with draft_workflow "
    "and say in reason what was wrong. Then run it again",
    RunStatus.STOPPED: "it was stopped. Do not start it again unless the user asks",
    RunStatus.REFUSED: "nothing was run. Tell the user the error",
}


class Lenient(Middleware):
    """Answer a call with wrong arguments with a list of the problems, in place of an error."""

    async def on_call_tool(
        self,
        context: MiddlewareContext[CallToolRequestParams],
        call_next: CallNext[CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        """Make the call. When its arguments are wrong, answer with the problems."""
        try:
            return await call_next(context)
        except ValidationError as problem:
            found = problem.__cause__.errors() if hasattr(problem.__cause__, "errors") else []
            problems = [f"{'.'.join(map(str, one['loc']))}: {one['msg']}" for one in found] or [str(problem)]
            return ToolResult(
                structured_content=authoring.fail(problems, await self.how_to_call(context, found))
            )

    @staticmethod
    async def how_to_call(context: MiddlewareContext[CallToolRequestParams], found: list[dict]) -> str:
        """Name the inputs the tool takes. Keys it does not take belong inside its one object input, when it has one."""
        name = context.message.name
        tool = await context.fastmcp_context.fastmcp.get_tool(name) if context.fastmcp_context else None
        takes = (tool.parameters.get("properties") or {}) if tool else {}
        if not takes:
            return "nothing was done. Call the tool again with the inputs it lists"
        extra = [str(one["loc"][-1]) for one in found if one.get("type") == "unexpected_keyword_argument"]
        objects = [key for key, rule in takes.items() if "object" in json.dumps(rule)]
        inside = f" Put {', '.join(extra)} inside {objects[0]}." if extra and len(objects) == 1 else ""
        return f"nothing was done. {name} takes only {', '.join(takes)}.{inside} Call it again"


class CallLog(Middleware):
    """Write each tool call to the event log, with its run_id and error."""

    async def on_call_tool(
        self,
        context: MiddlewareContext[CallToolRequestParams],
        call_next: CallNext[CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        """Make the call, and log it."""
        tool = context.message.name
        with event_log.timed(Event.TOOL, tool=tool) as facts:
            if tool not in unlogged:
                facts["arguments"] = context.message.arguments
            result = await call_next(context)
            got = result.structured_content or {}
            if "run_id" in got:
                facts["run_id"] = got["run_id"]
            if got.get("ok") is False:
                facts["error"] = "; ".join(got.get("problems") or [str(got.get("error", ""))])
            return result


def refused(problem: str, next: str) -> Reply:
    """The answer for a run that was not started."""
    return {**authoring.fail(problem, next), "state": RunStatus.REFUSED}


def new_record(workflow: Entry, inputs: Names) -> Live:
    """The live record of a run that is about to start."""
    return {
        "run_id": uuid.uuid4().hex[:12],
        "workflow": workflow.name,
        "status": RunStatus.RUNNING,
        "inputs": inputs,
        "outputs": {},
        "error": "",
        "started": time.time(),
        "trace": [],
        "ended": threading.Event(),
        "stopping": False,
        "left_changed": sorted(workflow.leaves()),
    }


class RunQueue:
    """The server's runs: one at a time on the microscope, each in the worker thread, with the live records of the latest 50."""

    def __init__(
        self, library: Library, open_scope: Callable[[], Scope] | None = None, model: Model | None = None
    ) -> None:
        """open_scope connects to the microscope. Without it, every run is refused."""
        self.library = library
        self.open_scope = open_scope
        self.model = model
        self.remember: Callable[..., None] | None = None
        self.worker = ThreadPoolExecutor(1, "microscope")
        self.lock = threading.Lock()
        self.scope: Scope | None = None
        self.roles: set[str] | None = None
        self.opening: Future | None = None
        self.problem = (
            ""
            if open_scope
            else "this server was started without a microscope; the person must name its servers in the config"
        )
        self.looked = 0.0
        self.runs: dict[str, Live] = {}

    def ready(self, listed: list[Any] | None = None, needed: set[str] | None = None) -> Scope:
        """The open scope, connected again where that is needed. listed is an app's new list of servers."""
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
        """Close the open scope, if there is one, and forget it."""
        scope, self.scope = self.scope, None
        try:
            if scope:
                scope.close()
        except Exception:
            return

    def look(self, wait_s: float = 5.0, again: bool = False, listed: list[Any] | None = None) -> None:
        """Look at the servers in the worker thread, and wait for at most wait_s. It never disturbs a run."""
        if not self.open_scope:
            return
        old = self.roles is None or self.problem
        if listed is None and (
            self.current()
            or not (again or (old and (not self.looked or time.monotonic() - self.looked > 30)))
        ):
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
        """The roles, tools and model that a workflow can use now, or None when no server has answered yet."""
        self.look()
        return (
            {
                "roles": self.roles,
                "tools": set(self.scope.tools()) if self.scope else set(),
                "model": bool(self.model),
                "scan_size": self.scope.info().get("scan_size") if self.scope else None,
                "bench": self.scope.bench if self.scope else "",
                "notes": self.scope.notes if self.scope else "",
            }
            if self.roles is not None
            else None
        )

    def current(self) -> Live | None:
        """The run that has not ended yet, or None."""
        return next((live for live in self.runs.values() if not live["ended"].is_set()), None)

    def start(self, name: str, inputs: Any) -> Live:
        """Put a run in the queue. Returns its live record, or the answer that refuses it."""
        try:
            workflow = self.library.workflow(name).check()
            inputs = unpack(inputs, "inputs") or {}
            if not isinstance(inputs, dict):
                raise ValueError(f"inputs must be an object of name: value, not {type(inputs).__name__}")
            workflow.check_inputs(inputs)
        except (KeyError, ValueError) as problem:
            return refused(authoring.say(problem), "nothing was run. Fix this and call run_workflow again")
        if not self.open_scope:
            return refused(self.problem, "nothing was run. Tell the user")
        with self.lock:
            busy = self.current()
            if busy:
                return refused(
                    f"run {busy['run_id']} of {busy['workflow']} is still going, and the microscope does one run at a time",
                    f"nothing was run. Wait with workflow_status and run_id {busy['run_id']}, then call run_workflow again",
                )
            live = new_record(workflow, inputs)
            self.runs[live["run_id"]] = live
            for old in list(self.runs)[:-50]:
                del self.runs[old]
            self.worker.submit(self.work, live, workflow)
        return live

    def work(self, live: Live, workflow: Entry) -> None:
        """Do one run in the worker thread, and fill in its live record."""
        try:
            if self.scope:
                self.scope.stop_flag.clear()
            scope = self.ready(needed={name.split(".")[0] for name in workflow.outside()})
            with self.lock:
                scope.calls.clear()
                if live["stopping"]:
                    scope.stop_flag.set()
            record = run(
                workflow,
                scope,
                live["inputs"],
                on_event=live["trace"].append,
                run_id=live["run_id"],
                model=self.model,
                remember=self.remember,
            )
            live.update(record)
            self.library.save_run(record)
            live["lesson"] = authoring.learn(self.library, record)
        except Exception as problem:
            if live["status"] == RunStatus.RUNNING:
                live["status"] = RunStatus.REFUSED
            live["error"] = "; ".join(
                dict.fromkeys(
                    part
                    for part in (live["error"], authoring.say(problem), self.problem)
                    if part and part not in live["error"]
                )
            )
        finally:
            live.setdefault("seconds", round(time.time() - live["started"], 2))
            live["ended"].set()

    def find(self, run_id: str) -> Live:
        """The live record of a run, or its saved record. Raises KeyError for an unknown run_id."""
        return self.runs.get(run_id) or self.library.run_record(run_id)

    def stop(self, run_id: str) -> Live:
        """Ask a run to stop before its next instrument call."""
        record = self.find(run_id)
        with self.lock:
            if "ended" in record and not record["ended"].is_set():
                record["stopping"] = True
                if self.scope:
                    self.scope.stop_flag.set()
        return record

    def close(self) -> None:
        """Stop the current run, close the scope and end the worker thread."""
        live = self.current()
        if live:
            self.stop(live["run_id"])
        self.worker.submit(self.drop)
        self.worker.shutdown(wait=True)

    def progress(self) -> dict[str, Any]:
        """Counts of the instrument calls of the current run."""
        calls = list(self.scope.calls) if self.scope else []
        failed = [call for call in calls if call["error"]]
        return {
            "tool_calls": len(calls),
            "acquisitions": sum(call["role"].startswith("acquire.") for call in calls),
            "last_call": calls[-1]["role"] if calls else None,
            "failed_calls": len(failed),
        }


def brief_step(entry: TraceEntry) -> Names:
    """A trace entry without its time, with its values cut short."""
    return {
        key: plain(value, 4) if key in ("given", "gave") else value
        for key, value in entry.items()
        if key != "seconds"
    }


def reply(record: Live, runner: RunQueue | None = None, wait_s: float = 0.0) -> Reply:
    """What run_workflow and workflow_status say about a run, after waiting up to wait_s for it to end."""
    ended = record.get("ended")
    if ended:
        ended.wait(max(0.0, min(float(wait_s), longest_wait)))
    state, everything = record["status"], list(record.get("trace") or [])
    is_restore = lambda entry: entry["node"].rsplit("/", 1)[-1].startswith("restore ")  # noqa: E731
    trace = [entry for entry in everything if not is_restore(entry)]
    put_back = [
        entry["node"].removeprefix("restore ") for entry in everything if entry["node"].startswith("restore ")
    ]
    going = state == RunStatus.RUNNING and ended and not ended.is_set()
    out = {
        "ok": state in (RunStatus.RUNNING, RunStatus.DONE),
        "run_id": record["run_id"],
        "workflow": record["workflow"],
        "state": state,
        "started": record["started"],
        "inputs": plain(record["inputs"], 8),
    }
    if record.get("outputs"):
        out["outputs"] = plain(record["outputs"], 8)
    if record["error"]:
        out["error"] = record["error"]
    if trace and state != RunStatus.DONE:
        out["at_node"] = trace[-1]["node"]
    if going:
        out["progress"] = {**runner.progress(), "step": out.get("at_node")}
        again = (
            f"still running. Call workflow_status with run_id {record['run_id']}, or stop_workflow to end it"
        )
        return {**out, "next": again}
    out["ended"] = record["started"] + (record.get("seconds") or 0)
    out["seconds"], out["calls"] = record.get("seconds"), record.get("role_calls")
    for key in ("left_changed", "lesson"):
        if record.get(key):
            out[key] = record[key]
    if put_back:
        out["put_back"] = (
            f"{', '.join(put_back)}: restore set these back to their start at the end, so the run left them unchanged. "
            f'If the user asked to change {put_back[0]}, patch the workflow to take "{put_back[0]}" out of its "restore" list'
        )
    if state == RunStatus.FAILED:
        out["last_steps"] = [brief_step(entry) for entry in trace[-3:]]
    return {**out, "next": after_run.get(state, "")}


def start_log(library: Library, settings: Settings) -> None:
    """Write the log where the config says, or else in the folder logs beside the library file."""
    place = log_folder(library, settings)
    if place:
        event_log.start(place)


def log_folder(library: Library, settings: Settings) -> Path | None:
    """The log folder from the config, or logs beside the library file. None for a library in memory."""
    if settings.log:
        return Path(settings.log)
    return None if library.home.path == ":memory:" else Path(library.home.path).parent / "logs"


def names_a_server(one: Any) -> bool:
    """Whether one is an object with name and url as text, and the url is not empty."""
    texts = [one.get("name"), one.get("url")] if isinstance(one, dict) else [None]
    return all(isinstance(text, str) for text in texts) and bool(one["url"])


def listed_run(row: dict[str, Any]) -> Reply:
    """A run in one line, for list_runs."""
    running = row["status"] == RunStatus.RUNNING
    return {
        "run_id": row["run_id"],
        "workflow": row["workflow"],
        "state": row["status"],
        "started": row["started"],
        "ended": None if running else row["started"] + (row.get("seconds") or 0),
        **({"error": row["error"][:200]} if row["error"] else {}),
    }


def make_server(
    library: Library,
    settings: Settings | None = None,
    open_scope: Callable[[], Scope] | None = None,
    model: Model | None = None,
) -> FastMCP:
    """The MCP server for agents, with its run queue in server.runner and its skills in server.skills."""
    settings = settings or Settings()
    start_log(library, settings)
    instance = uuid.uuid4().hex
    model = model or (Model(settings.agent) if settings.agent.model else None)
    runner = RunQueue(library, open_scope or (lambda: Connected(settings, library, instance)), model)
    finder = Finder(library, settings.search)
    skills = open_skills(settings.skills) if library.writable else None
    if skills:
        runner.remember = partial(skills.heard, library)
    synced(library, skills)
    server = FastMCP(settings.name, instructions=instructions, middleware=[CallLog(), Lenient()])
    server.runner, server.skills = runner, skills
    add_library_tools(server, library, settings, instance, finder)
    add_run_tools(server, library)
    add_server_tools(server)
    return server


def synced(library: Library, skills: Skills | None) -> list[str]:
    """Bring in skills changed on disk, and say what could not come in."""
    return skills.sync(library) if skills else []


def add_library_tools(
    server: FastMCP, library: Library, settings: Settings, instance: str, finder: Finder
) -> None:
    """Add the tools that describe the server, search the library, read workflows and write them."""
    runner, skills = server.runner, server.skills
    reads = {"readOnlyHint": True}

    @server.tool(output_schema=None, annotations=reads)
    def endpoint_info() -> dict:
        """What this server offers, for apps."""
        names = list(dict.fromkeys(name for group in services.values() for name in group.values()))
        info = runner.scope.info() if runner.scope else {}
        return {
            "role": "agent_server",
            "name": settings.name,
            "instance": instance,
            "services": services,
            "urls": {},
            "tools": {name: {"acts": name in acting} for name in names},
            "risks": {name: acting.get(name, "low") for name in names},
            "simulated": info.get("simulated"),
            "approvals": policy,
            "agent_model": settings.agent.model or None,
            "microscope": {
                "backend": runner.scope.kind if runner.scope else None,
                "bench": runner.scope.bench if runner.scope else None,
                "connected": bool(runner.roles),
                "problem": runner.problem,
            },
        }

    @server.tool(output_schema=None, annotations=reads)
    def find_nodes(query: str = "", kind: str = "", limit: int = 10) -> dict:
        """Search everything this library can use, by meaning: whole workflows, agents, microscope roles, calculation steps and the tools of connected servers.
        Call this first for every task, with the task in plain words. If a workflow fits, start it with run_workflow.
        To build a workflow, call it again with exact names, for example "optics.focus contrast", to get their inputs, units and outputs.
        kind keeps one of: workflow, agent, role, step, tool. An empty query lists all names, with the workflows that can run now first.
        Each workflow card names the servers it needs: "microscope" for its roles, and the server of each tool node."""
        notes = synced(library, skills)
        found = authoring.find(library, finder, query, kind, max(1, min(int(limit), 30)), runner.here())
        found = {**found, "skills": notes} if notes else found
        return {**found, "microscope": runner.problem} if runner.problem else found

    @server.tool(output_schema=None, annotations=reads)
    def view_workflow(name: str = "", part: str = "") -> dict:
        """Read one workflow or agent: its guide, inputs, outputs and nodes. part gives one thing only: guide, spec, mermaid, lessons, runs, versions or a node name.
        The name write_a_workflow gives the manual. Read it before you use draft_workflow."""
        return authoring.view(library, name, part, skills)

    @server.tool(output_schema=None)
    def draft_workflow(
        action: str = "", name: str = "", spec: Object = None, guide: str | None = None, reason: str = ""
    ) -> dict:
        """Write a workflow, or an agent that a workflow can use. action is create, patch, delete or check. check finds the problems and saves nothing.
        spec is one object. A workflow has description, inputs, nodes, edges and outputs. An agent has description, inputs, skill, tools and answer.
        For patch, spec holds only what changes. guide is Markdown for the next user. reason is the user's request, or what a patch fixes.
        Read view_workflow with name write_a_workflow first."""
        return authoring.manage(library, action, name, spec, guide, reason, finder=finder, skills=skills)


def add_run_tools(server: FastMCP, library: Library) -> None:
    """Add the tools that start, follow, stop and list runs."""
    runner, skills = server.runner, server.skills
    reads = {"readOnlyHint": True}

    @server.tool(output_schema=None)
    def run_workflow(name: str = "", inputs: Object = None, wait_s: float = 30.0) -> dict:
        """Run a workflow on the connected instruments. inputs holds only the values that differ from the defaults.
        It waits up to wait_s seconds (at most 100). If state is still running, call workflow_status with the run_id."""
        synced(library, skills)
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
        live = [
            record
            for record in reversed(list(runner.runs.values()))
            if not name or record["workflow"] == name
        ]
        known = {record["run_id"] for record in live}
        rows = live + [row for row in library.runs(name or None, max(1, limit)) if row["run_id"] not in known]
        rows = sorted(rows, key=lambda row: -row["started"])[: max(1, limit)]
        return {"ok": True, "runs": [listed_run(row) for row in rows]}


def servers_reply(runner: RunQueue) -> Reply:
    """The connected servers and their state, and which one is the microscope."""
    scope = runner.scope
    return {
        "ok": True,
        "microscope": scope.microscope.settings.name if getattr(scope, "microscope", None) else None,
        "problem": runner.problem,
        "servers": scope.status() if hasattr(scope, "status") else [],
    }


def add_server_tools(server: FastMCP) -> None:
    """Add the tools that show and set the servers whose tools a workflow can use."""
    runner = server.runner
    reads = {"readOnlyHint": True}

    @server.tool(output_schema=None, annotations=reads)
    def connected_servers() -> dict:
        """List the servers whose tools a workflow can use as nodes, with their state, and which one is the microscope."""
        runner.look(10.0, again=True)
        return servers_reply(runner)

    @server.tool(output_schema=None)
    def set_connected_servers(servers: ServerList = None) -> dict:
        """For apps: give the list of servers the app is connected to. It replaces the list the app gave before."""
        if not isinstance(servers, list) or len(servers) > 50 or not all(map(names_a_server, servers)):
            return authoring.fail(
                "servers must be a list of at most 50 objects with name and url as text",
                "nothing was changed",
            )
        runner.look(5.0, listed=servers)
        return servers_reply(runner)


def serve(library: Library, settings: Settings) -> None:
    """Serve the MCP server over http until it is stopped, then close the microscope and the skills."""
    server = make_server(library, settings)
    server.runner.look(0.0)
    try:
        server.run(
            transport="http",
            host=settings.http_host,
            port=settings.http_port,
            show_banner=False,
            host_origin_protection=False if settings.allow_network else "auto",
        )
    finally:
        server.runner.close()
        if server.skills:
            server.skills.close()
