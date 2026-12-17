"""A workflow as a LangGraph graph.

Every node of the workflow is a graph node that runs through the Job. Routes become edges:
    Go             add_edge, or a conditional edge when it has max_visits
    Branch, Switch add_conditional_edges
    Fork           a conditional edge that returns every branch: they run in one superstep
    Join           add_edge([branches], to): the join waits for all of them
    a mapped node  a node that finds the items, one Send per item to "<name>.each", and "<name>.gather"

Parallel parts are logical: the microscope is one instrument, so a Sequence runs the branches or items one after
another in the order written, whichever thread LangGraph gives them, exactly as the generated skill code does.
Graphs are compiled once per workflow hash and get the Job through the config.
"""

import threading
from typing import TYPE_CHECKING, Annotated, Any, Callable, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END as GRAPH_END
from langgraph.graph import START as GRAPH_START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send

from ..core.expressions import compiled, fill, to_python
from ..core.runtime import END, START, Names, Node, Run, choose
from .ir import Branch, Fork, Go, Join, Route, Switch, routes, step_limit

if TYPE_CHECKING:
    from .graph import Job, Workflow


def merge(old: dict[str, Any] | None, new: dict[str, Any] | None) -> dict[str, Any]:
    """Join two dicts of state. The values of new win."""
    return {**(old or {}), **(new or {})}


class State(TypedDict, total=False):
    """What LangGraph carries from node to node."""

    inputs: Names
    outputs: Annotated[dict[str, Names], merge]
    visits: Annotated[dict[str, int], merge]


class Sequence:
    """Work that LangGraph runs as parallel tasks, done one after another in the written order.

    Whichever task asks first does every piece up to its own, under a lock; a failure stops the pieces after it,
    and each later task raises the same error."""

    def __init__(self, pieces: list[Callable[[], Any]]) -> None:
        self.pieces, self.results, self.lock = pieces, [], threading.Lock()
        self.failed: BaseException | None = None

    def result(self, index: int) -> Any:
        with self.lock:
            while len(self.results) <= index and self.failed is None:
                try:
                    self.results.append(self.pieces[len(self.results)]())
                except BaseException as problem:
                    self.failed = problem
            if len(self.results) > index:
                return self.results[index]
            raise self.failed  # type: ignore[misc]


def names(workflow: "Workflow", state: State) -> Names:
    """The names that an expression can read in this state: inputs, visits and node outputs."""
    visits = {**dict.fromkeys(workflow.nodes, 0), **(state.get("visits") or {})}
    return {"inputs": state.get("inputs") or {}, "visits": visits, **(state.get("outputs") or {})}


def job_of(config: RunnableConfig) -> "Job":
    return config["configurable"]["job"]


def key(job: "Job", workflow: "Workflow", name: str) -> tuple:
    """Where a Sequence for name waits: per workflow and per place in the run."""
    return (workflow.name, name, tuple(job.path))


def place(name: str) -> str:
    return {START: GRAPH_START, END: GRAPH_END}.get(name, name)


class Lowering:
    """Builds the graph of one workflow."""

    def __init__(self, workflow: "Workflow") -> None:
        self.workflow = workflow
        self.routes = routes(workflow.spec)
        self.nodes = {name: workflow.node(name) for name in workflow.nodes}
        self.graph = StateGraph(State)
        self.branch_of = {
            t: (one.source, i) for one in self.routes if isinstance(one, Fork) for i, t in enumerate(one.to)
        }

    def exit(self, name: str) -> str:
        """The graph node that a workflow node leaves from: a mapped node leaves from its gather."""
        node = self.nodes.get(name)
        return f"{name}.gather" if node is not None and node.each is not None else place(name)

    def build(self) -> CompiledStateGraph:
        for name, node in self.nodes.items():
            if node.each is not None:
                self.add_map(node)
            elif name in self.branch_of:
                self.graph.add_node(name, self.branch(node))
            else:
                self.graph.add_node(name, self.single(node))
        for one in self.routes:
            self.add_route(one)
        return self.graph.compile()

    def single(self, node: Node) -> Callable[[State, RunnableConfig], State]:
        workflow = self.workflow

        def work(state: State, config: RunnableConfig) -> State:
            n = names(workflow, state)
            got = job_of(config).run(n, node)
            return {"outputs": {node.name: got}, "visits": {node.name: n["visits"][node.name]}}

        work.__name__ = node.name
        return work

    def branch(self, node: Node) -> Callable[[State, RunnableConfig], State]:
        """A branch of a fork takes its result from the fork's Sequence."""
        workflow, (source, index) = self.workflow, self.branch_of[node.name]

        def work(state: State, config: RunnableConfig) -> State:
            got, visit = job_of(config).ordered[key(job_of(config), workflow, source)].result(index)
            return {"outputs": {node.name: got}, "visits": {node.name: visit}}

        return work

    def add_map(self, node: Node) -> None:
        workflow, name = self.workflow, node.name

        def find(state: State, config: RunnableConfig) -> State:
            job, n = job_of(config), names(workflow, state)
            found = job.items(n, node)
            pieces = [lambda i=i, one=one: job.run_item(n, node, i, one) for i, one in enumerate(found)]
            job.ordered[key(job, workflow, name)] = Sequence(pieces)
            return {}

        def send(state: State, config: RunnableConfig) -> list[Send] | str:
            count = len(job_of(config).ordered[key(job_of(config), workflow, name)].pieces)
            return [Send(f"{name}.each", i) for i in range(count)] or f"{name}.gather"

        def each(index: Any, config: RunnableConfig) -> State:
            job_of(config).ordered[key(job_of(config), workflow, name)].result(index)
            return {}

        def gather(state: State, config: RunnableConfig) -> State:
            job = job_of(config)
            sequence = job.ordered.pop(key(job, workflow, name))
            done = [sequence.result(i) for i in range(len(sequence.pieces))]
            visit = (state.get("visits") or {}).get(name, 0) + 1
            return {"outputs": {name: {"all": done, "count": len(done)}}, "visits": {name: visit}}

        self.graph.add_node(name, find)
        self.graph.add_node(f"{name}.each", each)
        self.graph.add_node(f"{name}.gather", gather)
        self.graph.add_conditional_edges(name, send, [f"{name}.each", f"{name}.gather"])
        self.graph.add_edge(f"{name}.each", f"{name}.gather")

    def add_route(self, one: Route) -> None:
        workflow = self.workflow
        if isinstance(one, Join):
            self.graph.add_edge([self.exit(s) for s in one.sources], place(one.to))
            return
        here = self.exit(one.sources[0])
        if isinstance(one, Go) and one.limit is None:
            self.graph.add_edge(here, place(one.to))
            return
        if isinstance(one, Fork):
            nodes = [self.nodes[t] for t in one.to]

            def fork(state: State, config: RunnableConfig) -> list[str]:
                job, n = job_of(config), names(workflow, state)
                pieces = [lambda node=node: (job.run(n, node), n["visits"][node.name]) for node in nodes]
                job.ordered[key(job, workflow, one.source)] = Sequence(pieces)
                return list(one.to)

            fork.__name__ = "fork"
            self.graph.add_conditional_edges(here, fork, list(one.to))
            return
        self.graph.add_conditional_edges(here, self.router(one), {t: place(t) for t in one.targets})

    def router(self, one: Route) -> Callable[[State], str]:
        workflow, source = self.workflow, one.sources[0]
        if isinstance(one, Branch):
            when = compiled(to_python(one.when, True))
            pick = lambda n: one.to if when(n) else one.otherwise  # noqa: E731
        elif isinstance(one, Switch):
            on = compiled(to_python(one.on))
            pick = lambda n: choose(on(n), one.cases, one.default)  # noqa: E731
        else:
            pick = lambda n: one.targets[0]  # noqa: E731

        def route(state: State) -> str:
            n = names(workflow, state)
            return Run.go(n, pick(n), source, one.limit)

        route.__name__ = one.label or "choose"
        return route


compiled_graphs: dict[str, CompiledStateGraph] = {}  # the graph holds its book, so its id stays unique


def graph_of(workflow: "Workflow") -> CompiledStateGraph:
    """The compiled graph of a checked workflow, built once per hash."""
    digest = f"{workflow.hash()} {workflow.name} {id(workflow.book)}"
    if digest not in compiled_graphs:
        if len(compiled_graphs) > 256:
            compiled_graphs.clear()
        compiled_graphs[digest] = Lowering(workflow).build()
    return compiled_graphs[digest]


def walk(workflow: "Workflow", job: "Job", inputs: Names) -> Names:
    """Run the graph of a workflow and give its outputs."""
    state = graph_of(workflow).invoke(
        {"inputs": inputs, "outputs": {}, "visits": {}},
        {"recursion_limit": 3 * step_limit(workflow.spec), "configurable": {"job": job}},
    )
    n = names(workflow, state)
    return {name: fill(value, n) for name, value in workflow.outputs.items()}
