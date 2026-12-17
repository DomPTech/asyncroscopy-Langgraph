"""What every run does, whatever drives its control flow: time limits, stops, node calls and their checks, the trace,
mapped nodes, and putting settings back.

The LangGraph backend drives a Run from a compiled graph; an exported skill drives the same Run from generated Python.
So this module may import only the standard library and the other core modules: export copies what a skill uses.
"""

import math
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, TypedDict

from .expressions import Names, NotReady
from .roles import NodeKind, Rules, ScopeError, Stopped, TextEnum, check_args, roles
from .scope import Scope, plain
from .steps import steps

START, END = "start", "end"
Given = Callable[[Names], Any]
Ports = tuple[Rules, Rules]


class RunStatus(TextEnum):
    """Where a run stands, or how it ended."""

    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    STOPPED = "stopped"
    REFUSED = "refused"


class TraceEntry(TypedDict, total=False):
    """One visit to a node: what it was given, what it gave, and how long it took."""

    node: str
    visit: int
    given: Any
    gave: Any
    error: str
    seconds: float


class RunRecord(TypedDict, total=False):
    """What a run did, from its inputs to its outputs, with the trace of every node."""

    run_id: str
    workflow: str
    hash: str
    backend: str
    bench: str
    inputs: Names
    status: RunStatus
    outputs: Names
    error: str
    started: float
    seconds: float
    role_calls: int
    trace: list[TraceEntry]


def nothing(n: Names) -> Names:
    return {}


@dataclass(frozen=True)
class Node:
    """One node as a Run runs it. given computes its with from the names n; each, when set, the list it maps over."""

    name: str
    kind: NodeKind
    target: Any
    given: Given = nothing
    collect: bool = False
    each: Given | None = None
    alias: str = "item"
    ports: Ports | None = None


class Flow(ABC):
    """Something a Run can enter: a workflow, an agent, or a group, with its own inputs, outputs and time limit."""

    name: str = ""
    inputs: Rules = {}
    outputs: Any = ()
    max_seconds: float | None = None

    def restores(self, inputs: Names) -> list[str]:
        """The roles to put back after a run with these inputs."""
        return []

    @abstractmethod
    def walk(self, run: "Run", inputs: Names) -> Names:
        """Run the flow and give its outputs."""


class Written(Flow):
    """A flow written as a Python function, as in an exported skill."""

    def __init__(self, function: Callable[["Run", Names], Names], name: str, inputs: Rules,
                 outputs: tuple[str, ...], restore: Any = (), max_seconds: float | None = None) -> None:  # fmt: skip
        self.function, self.name, self.inputs, self.outputs = function, name, inputs, outputs
        self.restore, self.max_seconds = restore, max_seconds
        self.__doc__ = function.__doc__

    def restores(self, inputs: Names) -> list[str]:
        return self.restore(inputs) if callable(self.restore) else list(self.restore)

    def walk(self, run: "Run", inputs: Names) -> Names:
        return self.function(run, inputs)


def flow(name: str, inputs: Rules, outputs: tuple[str, ...], restore: Any = (), max_seconds: float | None = None
         ) -> Callable[[Callable[["Run", Names], Names]], Written]:  # fmt: skip
    """Make the decorated function a flow."""
    return lambda function: Written(function, name, inputs, outputs, restore, max_seconds)


class Extension:
    """Extra behaviour for some nodes, such as survey scans. Return None to leave a node to the Run."""

    def ports(self, node: Node, given: Names) -> Ports | None:
        return None

    def call(self, run: "Run", node: Node, args: Names) -> Names | None:
        return None


def is_setting(value: Any) -> bool:
    """Whether value is small enough to keep in the used output: a plain value or a short list of numbers."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    return (
        isinstance(value, (list, tuple))
        and len(value) <= 20
        and all(isinstance(v, (int, float)) for v in value)
    )


def check_outputs(gives: Rules, got: Names) -> None:
    """Refuse outputs that miss a key of gives, or a number output that is not finite."""
    missing = sorted(set(gives) - set(got))
    if missing:
        raise ScopeError(f"it did not return {', '.join(missing)}")
    for key, rule in gives.items():
        value = got[key]
        if (
            rule.get("type") in ("number", "integer")
            and isinstance(value, float)
            and not math.isfinite(value)
        ):
            raise ScopeError(f"it gave {key} = {value}, which is not a finite number")


def said_plainly(problem: Exception) -> str:
    """The error in words a model can act on. A KeyError on its own says only the missing key.
    NotReady, an output that a node has not made yet, already says so in words."""
    if isinstance(problem, NotReady) and problem.args:
        return str(problem.args[0])
    if isinstance(problem, KeyError) and problem.args:
        return f"an object it was given has no key {problem.args[0]!r}; read the outputs of the node that made it"
    return str(problem)


def choose(value: Any, cases: dict[str, str], default: str | None) -> str:
    """Where a switch goes for value: the case of its text (true, false, null and numbers as JSON writes them)."""
    if isinstance(value, str):
        key = value
    elif isinstance(value, bool) or value is None:
        key = {True: "true", False: "false", None: "null"}[value]
    else:
        key = str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
    if key in cases:
        return cases[key]
    if default is None:
        raise ScopeError(
            f"the switch gave {key!r}, which matches none of {', '.join(cases)} and there is no default"
        )
    return default


class Run:
    """One run. Subclasses add node kinds (tools, agents); extensions add behaviour to some nodes."""

    def __init__(self, scope: Scope, max_seconds: float, extensions: tuple[Extension, ...] = ()) -> None:
        self.scope, self.extensions = scope, extensions
        self.deadline = time.perf_counter() + max_seconds
        self.trace: list[TraceEntry] = []
        self.path: list[str] = []
        self.unrestored: list[str] = []

    # ---- time ----

    def left(self) -> float:
        """The seconds the run has left. Raise when it was stopped or has no time left."""
        if self.scope.stop_flag.is_set():
            raise Stopped("the run was stopped")
        left = self.deadline - time.perf_counter()
        if left <= 0:
            raise ScopeError("the run used up its time limit (max_seconds)")
        return left

    def pause(self, seconds: float) -> None:
        """Wait seconds, unless the run is stopped first or the wait would pass the time limit."""
        if seconds > self.left():
            raise ScopeError(f"waiting {seconds:g} s would pass the time limit of the run (max_seconds)")
        if self.scope.stop_flag.wait(seconds):
            raise Stopped("the run was stopped")

    def within(self, limit: float | None, work: Callable[[], Names]) -> Names:
        """Run work under its own time limit, if it has one, inside the limit of the run."""
        outer = self.deadline
        if limit:
            self.deadline = min(outer, time.perf_counter() + float(limit))
        try:
            return work()
        finally:
            self.deadline = outer

    # ---- the trace ----

    def report(self, entry: TraceEntry) -> None:
        """Tell a watcher about a trace entry. A subclass can send it on."""

    def logged(self, entry: TraceEntry, work: Callable[[TraceEntry], Names]) -> Names:
        """Run work and add entry to the trace, with its outputs or its error and its time."""
        started = time.perf_counter()
        try:
            got = work(entry)
            entry["gave"] = plain(got)
        except Stopped as problem:
            entry["error"] = str(problem)
            self.record(entry, started)
            raise
        except Exception as problem:
            said = entry["error"] = said_plainly(problem)
            self.record(entry, started)
            raise ScopeError(
                said if said.startswith("node ") else f"node {entry['node']}: {said}"
            ) from problem
        self.record(entry, started)
        return got

    def record(self, entry: TraceEntry, started: float) -> None:
        entry["seconds"] = round(time.perf_counter() - started, 3)
        self.trace.append(entry)
        self.report(entry)

    # ---- nodes ----

    def names(self, inputs: Names, nodes: Any) -> Names:
        """The names a workflow's expressions read at its start: its inputs and no visits yet."""
        return {"inputs": inputs, "visits": dict.fromkeys(nodes, 0)}

    def ports(self, node: Node, given: Names) -> Ports:
        """The rules of what a node takes and gives, which may depend on what it is given."""
        if node.ports is not None:
            return node.ports
        for extension in self.extensions:
            known = extension.ports(node, given)
            if known:
                return known
        if node.kind is NodeKind.ACT:
            return roles[node.target].sets, roles[node.target].outputs(False)
        if node.kind is NodeKind.READ:
            return {}, roles[node.target].outputs(True)
        if node.kind is NodeKind.STEP:
            return steps[node.target].inputs, steps[node.target].outputs
        if isinstance(node.target, Flow):
            return node.target.inputs, {name: {"type": "any"} for name in node.target.outputs}
        raise ScopeError(f"this runner runs only act, read, step, group and workflow nodes, not {node.kind}")

    def call(self, node: Node, args: Names) -> Names:
        """Do what the node does with its checked args."""
        for extension in self.extensions:
            got = extension.call(self, node, args)
            if got is not None:
                return got
        if node.kind is NodeKind.ACT:
            return self.scope.act(node.target, **args)
        if node.kind is NodeKind.READ:
            return self.scope.read(node.target)
        if node.kind is NodeKind.STEP:
            if node.target == "wait":
                return steps["wait"].work(**args, pause=self.pause)
            return steps[node.target].run(args)
        if isinstance(node.target, Flow):
            return self.inside(node.name, node.target, args)
        raise ScopeError(f"this runner cannot run {node.kind} nodes")

    def run_node(self, n: Names, node: Node, index: int | None = None) -> tuple[Names, int]:
        """Run one node, or one item of a mapped node, with the names n. Gives its outputs and its visit count."""
        self.left()
        label = "/".join([*self.path, node.name]) + ("" if index is None else f"[{index}]")
        visit = n["visits"][node.name] + 1
        taken: Names = {}

        def work(entry: TraceEntry) -> Names:
            given = node.given(n)
            entry["given"] = plain(given)
            takes, gives = self.ports(node, given)
            taken.update(check_args(f"node {label}", given, takes))
            got = self.call(node, taken)
            check_outputs(gives, got)
            return got

        got = self.logged({"node": label, "visit": visit}, work)
        got = {"used": {key: value for key, value in taken.items() if is_setting(value)}, **got}
        if node.collect:
            got = {**got, "all": [*n.get(node.name, {}).get("all", []), dict(got)]}
        return got, visit

    def items(self, n: Names, node: Node) -> list:
        """The list a mapped node runs over."""
        try:
            found = node.each(n)  # type: ignore[misc]
        except Exception as problem:
            raise ScopeError(f"node {node.name}: {said_plainly(problem)}") from problem
        if not isinstance(found, (list, tuple)):
            raise ScopeError(f"node {node.name}: map must give a list, not {type(found).__name__}")
        return list(found)

    def run_item(self, n: Names, node: Node, index: int, value: Any) -> Names:
        """One item of a mapped node, with the item under its alias."""
        return self.run_node({**n, node.alias: value}, node, index)[0]

    def run(self, n: Names, node: Node) -> Names:
        """Run a node, mapped or not, and keep its outputs and visit count in n."""
        if node.each is None:
            got, visit = self.run_node(n, node)
        else:
            done = [self.run_item(n, node, i, one) for i, one in enumerate(self.items(n, node))]
            got, visit = {"all": done, "count": len(done)}, n["visits"][node.name] + 1
        n[node.name] = got
        n["visits"][node.name] = visit
        return got

    @staticmethod
    def go(n: Names, to: str, source: str, limit: int | None = None) -> str:
        """to, after checking that it has visits left under the limit of the edge from source."""
        if limit is not None and to != END and n["visits"][to] >= limit:
            raise ScopeError(f"{to} already ran {limit} times, the limit on the edge from {source}")
        return to

    # ---- flows ----

    def inside(self, name: str, one: Flow, args: Names) -> Names:
        """Run one, a nested flow, as the node name."""
        self.path.append(name)
        try:
            return self.enter(one, args)
        finally:
            self.path.pop()

    def enter(self, one: Flow, inputs: Names) -> Names:
        """Run one with inputs under its time limit, then put back what it changed."""
        return self.within(
            one.max_seconds, lambda: self.restoring(one.restores(inputs), lambda: one.walk(self, inputs))
        )

    def restoring(self, restore: list[str], work: Callable[[], Names]) -> Names:
        """Run work, then put back the roles in restore, also after an error."""
        saved, mode = {}, ""
        for role in restore:
            saved[role] = self.scope.read(role)
            if role == "optics.intensity":
                mode = self.scope.mode()
        try:
            return work()
        finally:
            self.put_back(saved, mode)

    def put_back(self, saved: dict[str, Names], mode: str) -> None:
        """Set each saved role back, in reverse order, and say in the trace what was put back."""
        if not saved:
            return
        self.scope.restoring = True
        put_back: list[TraceEntry] = []
        try:
            for role, value in reversed(list(saved.items())):
                try:
                    if role == "optics.intensity":
                        self.scope.enter(mode)
                    self.scope.act(role, **{k: v for k, v in value.items() if v is not None})
                except Exception as problem:
                    self.unrestored.append(f"{role}: {problem}")
                    continue
                node = "/".join([*self.path, f"restore {role}"])
                put_back.append({"node": node, "visit": 1, "given": plain(value), "seconds": 0.0})
        finally:
            self.scope.restoring = False
        for entry in put_back:
            self.trace.append(entry)
            self.report(entry)


def run_record(run: Run, one: Flow, inputs: Names, tools: set[str] | None = None, run_id: str | None = None,
               **more: Any) -> RunRecord:  # fmt: skip
    """Run the flow one as a whole run, and return the run record."""
    scope = run.scope
    record: RunRecord = {
        "run_id": run_id or uuid.uuid4().hex[:12],
        "workflow": one.name,
        **more,  # type: ignore[typeddict-item]
        "backend": scope.kind,
        "bench": scope.bench,
        "inputs": inputs,
        "status": RunStatus.RUNNING,
        "outputs": {},
        "error": "",
        "started": time.time(),
    }
    begin, calls_before = time.perf_counter(), len(scope.calls)
    try:
        scope.begin(record["run_id"], one.name, tools or set())
        run.deadline += time.perf_counter() - begin
        record["outputs"] = run.enter(one, inputs)
        record["status"] = RunStatus.DONE
    except Stopped as problem:
        record.update(status=RunStatus.STOPPED, error=str(problem))
    except Exception as problem:
        record.update(status=RunStatus.FAILED, error=str(problem) or type(problem).__name__)
    finally:
        try:
            scope.finish()
        except Exception as problem:
            run.unrestored.append(f"finish: {problem}")
    if run.unrestored:
        if record["status"] != RunStatus.STOPPED:
            record["status"] = RunStatus.FAILED
        record["error"] = "; ".join(
            [*filter(None, [record["error"]]), "could not put back " + ", ".join(run.unrestored)]
        )
    record["seconds"] = round(time.perf_counter() - begin, 2)
    record["role_calls"] = len(scope.calls) - calls_before
    record["trace"] = run.trace
    return record


def run_flow(one: Flow, scope: Scope, inputs: Names | None = None, extensions: tuple[Extension, ...] = ()
             ) -> RunRecord:  # fmt: skip
    """Run a flow from its inputs, without anything else, and return the run record."""
    inputs = check_args(f"workflow {one.name}", inputs or {}, one.inputs)
    return run_record(Run(scope, float(one.max_seconds or 600), extensions), one, inputs)
