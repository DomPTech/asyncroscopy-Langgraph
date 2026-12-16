"""Run a workflow from its JSON, without LangGraph.

Runner holds what every run of a workflow does: time limits, stops, node calls and their checks, the trace,
and putting settings back. graph.Job extends it for LangGraph, agents and tools of other servers. The plain walk
here is what exported skill files use: the exporter copies this module whole, so it may import only the
standard library and the copied modules (roles, expressions, steps, scope).
"""
import math
import time
import uuid
from typing import Any, Callable, Iterator, TypedDict

from .expressions import Names, evaluate, fill, is_expression
from .roles import NodeKind, Rules, ScopeError, Stopped, TextEnum, check_args, roles
from .scope import Scope, plain
from .steps import steps

Spec = dict[str, Any]
START, END = "start", "end"
EDGE_KEYS = ("from", "to", "when", "otherwise", "max_visits")


class RunStatus(TextEnum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    STOPPED = "stopped"
    REFUSED = "refused"


Edge = TypedDict("Edge", {"from": str, "to": str, "when": str | None, "otherwise": str | None, "max_visits": int | None})


class TraceEntry(TypedDict, total=False):
    node: str
    visit: int
    given: Any
    gave: Any
    error: str
    seconds: float


class RunRecord(TypedDict, total=False):
    run_id: str
    workflow: str
    hash: str
    backend: str
    inputs: Names
    status: RunStatus
    outputs: Names
    error: str
    started: float
    seconds: float
    role_calls: int
    trace: list[TraceEntry]


def kind_of(node: Spec) -> NodeKind:
    return next(kind for kind in NodeKind if kind in node)


def edge_routes(edges: list) -> Iterator[Edge]:
    for edge in edges:
        if isinstance(edge, dict):
            yield {key: edge.get(key) for key in EDGE_KEYS}
        else:
            yield {"from": edge[0], "to": edge[1], "when": None, "otherwise": None, "max_visits": None}


def edge_condition(edge: Edge) -> str | None:
    return edge["when"][1:-1] if is_expression(edge["when"]) else edge["when"]


def next_node(edge: Edge, names: Names) -> str:
    to = edge["to"] if edge["when"] is None or evaluate(edge_condition(edge), names) else edge["otherwise"]
    if edge["max_visits"] is not None and to != END and names["visits"][to] >= edge["max_visits"]:
        raise ScopeError(f"{to} already ran {edge['max_visits']} times, the limit on the edge from {edge['from']}")
    return to


def step_limit(spec: Spec) -> int:
    return 10 + len(spec["nodes"]) * (2 + sum(edge["max_visits"] or 0 for edge in edge_routes(spec.get("edges") or [])))


def base_ports(node: Spec) -> tuple[Rules, Rules] | None:
    """The inputs and outputs of a role or step node; None for the kinds a runner defines itself."""
    kind = kind_of(node)
    if kind is NodeKind.ACT:
        return roles[node[kind]].sets, roles[node[kind]].outputs(False)
    if kind is NodeKind.READ:
        return {}, roles[node[kind]].outputs(True)
    if kind is NodeKind.STEP:
        return steps[node[kind]].inputs, steps[node[kind]].outputs
    return None


def is_setting(value: Any) -> bool:
    return value is None or isinstance(value, (bool, int, float, str)) or (isinstance(value, (list, tuple)) and len(value) <= 20 and all(isinstance(one, (int, float)) for one in value))


class Runner:
    """One run. Subclasses change ports and nested to support more kinds of node."""

    def __init__(self, scope: Scope, max_seconds: float, specs: dict[str, Spec] | None = None) -> None:
        self.scope = scope
        self.specs = specs or {}
        self.deadline = time.perf_counter() + max_seconds
        self.trace: list[TraceEntry] = []
        self.path: list[str] = []
        self.unrestored: list[str] = []

    def left(self) -> float:
        if self.scope.stop_flag.is_set():
            raise Stopped("the run was stopped")
        left = self.deadline - time.perf_counter()
        if left <= 0:
            raise ScopeError("the run used up its time limit (max_seconds)")
        return left

    def pause(self, seconds: float) -> None:
        if seconds > self.left():
            raise ScopeError(f"waiting {seconds:g} s would pass the time limit of the run (max_seconds)")
        if self.scope.stop_flag.wait(seconds):
            raise Stopped("the run was stopped")

    def report(self, entry: TraceEntry) -> None:
        pass

    def logged(self, entry: TraceEntry, work: Callable[[TraceEntry], Names]) -> Names:
        started = time.perf_counter()
        try:
            got = work(entry)
            entry["gave"] = plain(got)
            return got
        except Stopped as problem:
            entry["error"] = str(problem)
            raise
        except Exception as problem:
            entry["error"] = str(problem)
            raise ScopeError(str(problem) if str(problem).startswith("node ") else f"node {entry['node']}: {problem}") from problem
        finally:
            entry["seconds"] = round(time.perf_counter() - started, 3)
            self.trace.append(entry)
            self.report(entry)

    def ports(self, owner: Any, node: Spec) -> tuple[Rules, Rules]:
        """The inputs and outputs of a node of owner, the workflow it is in."""
        known = base_ports(node)
        if known:
            return known
        if NodeKind.WORKFLOW in node:
            child = self.specs[node[NodeKind.WORKFLOW]]
            return child.get("inputs") or {}, {name: {"type": "any"} for name in child.get("outputs") or {}}
        raise ScopeError(f"this runner runs only act, read, step and workflow nodes, not {kind_of(node)}")

    def nested(self, owner: Any, name: str, node: Spec, args: Names) -> Names:
        """Run a node that is not a role or a step."""
        return self.inside(name, self.specs[node[NodeKind.WORKFLOW]], args)

    def inside(self, name: str, one: Any, args: Names) -> Names:
        """Run one, a nested workflow, as the node name."""
        self.path.append(name)
        try:
            return self.enter(one, args)
        finally:
            self.path.pop()

    def call(self, owner: Any, name: str, node: Spec, args: Names) -> Names:
        kind = kind_of(node)
        if kind is NodeKind.ACT:
            return self.scope.act(node[kind], **args)
        if kind is NodeKind.READ:
            return self.scope.read(node[kind])
        if kind is NodeKind.STEP:
            if node[kind] == "wait":
                return steps["wait"].work(**args, pause=self.pause)
            return steps[node[kind]].run(args)
        return self.nested(owner, name, node, args)

    def run_node(self, owner: Any, name: str, node: Spec, names: Names) -> tuple[Names, int]:
        """Run one node with names, the values it can refer to. Returns its outputs and its visit count."""
        self.left()
        label = "/".join([*self.path, name])
        visit = names["visits"][name] + 1
        taken: Names = {}

        def work(entry: TraceEntry) -> Names:
            given = fill(node.get("with") or {}, names)
            entry["given"] = plain(given)
            takes, gives = self.ports(owner, node)
            taken.update(check_args(f"node {label}", given, takes))
            got = self.call(owner, name, node, taken)
            missing = sorted(set(gives) - set(got))
            if missing:
                raise ScopeError(f"it did not return {', '.join(missing)}")
            for key, rule in gives.items():
                value = got[key]
                if rule.get("type") in ("number", "integer") and isinstance(value, float) and not math.isfinite(value):
                    raise ScopeError(f"it gave {key} = {value}, which is not a finite number")
            return got

        got = self.logged({"node": label, "visit": visit}, work)
        got = {"used": {key: value for key, value in taken.items() if is_setting(value)}, **got}
        if node.get("collect"):
            got = {**got, "all": [*names.get(name, {}).get("all", []), dict(got)]}
        return got, visit

    def within(self, spec: Spec, work: Callable[[], Names]) -> Names:
        """Run work under the time limit of spec, if it has one, inside the limit of the run."""
        outer = self.deadline
        if spec.get("max_seconds"):
            self.deadline = min(outer, time.perf_counter() + float(spec["max_seconds"]))
        try:
            return work()
        finally:
            self.deadline = outer

    def restoring(self, spec: Spec, work: Callable[[], Names]) -> Names:
        """Run work, then put back the roles listed in restore, also after an error."""
        saved = {role: self.scope.read(role) for role in spec.get("restore") or []}
        try:
            return work()
        finally:
            self.scope.restoring = True
            try:
                for role, value in reversed(list(saved.items())):
                    try:
                        self.scope.act(role, **{k: v for k, v in value.items() if v is not None})
                    except Exception as problem:
                        self.unrestored.append(f"{role}: {problem}")
            finally:
                self.scope.restoring = False

    def spec_of(self, one: Any) -> Spec:
        """The JSON of a workflow as this runner holds it."""
        return one

    def enter(self, one: Any, inputs: Names) -> Names:
        spec = self.spec_of(one)
        return self.within(spec, lambda: self.restoring(spec, lambda: self.walk(one, inputs)))

    def walk(self, spec: Spec, inputs: Names) -> Names:
        """Follow the edges from start to end, one node at a time."""
        leaving = {edge["from"]: edge for edge in edge_routes(spec.get("edges") or [])}
        outputs: Names = {}
        visits: dict[str, int] = dict.fromkeys(spec["nodes"], 0)
        limit = step_limit(spec)

        def names() -> Names:
            return {"inputs": inputs, "visits": dict(visits), **outputs}

        here = next_node(leaving[START], names())
        while here != END:
            limit -= 1
            if limit < 0:
                raise ScopeError(f"{spec['name']} took more than {step_limit(spec)} steps")
            outputs[here], visits[here] = self.run_node(spec, here, spec["nodes"][here], names())
            here = next_node(leaving[here], names())
        return {name: fill(value, names()) for name, value in (spec.get("outputs") or {}).items()}


def run_record(runner: Runner, one: Any, inputs: Names, tools: set[str] | None = None,
               run_id: str | None = None, **more: Any) -> RunRecord:
    """Run the workflow one as a whole run, and return the run record."""
    scope, name = runner.scope, runner.spec_of(one)["name"]
    record: RunRecord = {"run_id": run_id or uuid.uuid4().hex[:12], "workflow": name, **more, "backend": scope.kind, "inputs": inputs,
                         "status": RunStatus.RUNNING, "outputs": {}, "error": "", "started": time.time()}
    begin, calls_before = time.perf_counter(), len(scope.calls)
    try:
        scope.begin(record["run_id"], name, tools or set())
        runner.deadline += time.perf_counter() - begin
        record["outputs"] = runner.enter(one, inputs)
        record["status"] = RunStatus.DONE
    except Stopped as problem:
        record.update(status=RunStatus.STOPPED, error=str(problem))
    except Exception as problem:
        record.update(status=RunStatus.FAILED, error=str(problem) or type(problem).__name__)
    finally:
        try:
            scope.finish()
        except Exception as problem:
            runner.unrestored.append(f"finish: {problem}")
    if runner.unrestored:
        record["status"] = RunStatus.FAILED
        record["error"] = "; ".join([*([record["error"]] if record["error"] else []), "could not put back " + ", ".join(runner.unrestored)])
    record["seconds"] = round(time.perf_counter() - begin, 2)
    record["role_calls"] = len(scope.calls) - calls_before
    record["trace"] = runner.trace
    return record


def run_spec(specs: dict[str, Spec], name: str, scope: Scope, inputs: Names | None = None,
             max_seconds: float | None = None) -> RunRecord:
    """Run the workflow name from specs, a dict of workflow names to their JSON, and return the run record."""
    spec = specs[name]
    inputs = check_args(f"workflow {name}", inputs or {}, spec.get("inputs") or {})
    runner = Runner(scope, float(max_seconds or spec.get("max_seconds") or 600), specs)
    return run_record(runner, spec, inputs)
