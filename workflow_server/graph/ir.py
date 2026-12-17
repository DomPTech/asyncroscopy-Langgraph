"""The typed form of a workflow: its nodes and its routes, read once from the JSON spec.

Both backends work from this: the LangGraph compiler and the Python code generator of the exported skills.

Routes (the "edges" of the JSON):
    ["a", "b"]                                                   Go: a goes on to b
    {"from": "a", "when": "x > 1", "to": "b", "otherwise": "c"}   Branch: one of two ways
    {"from": "a", "switch": "x", "cases": {"k": "b"}, "default": "c"}   Switch: one of many ways
    {"from": "a", "to": ["b", "c"]}                              Fork: b and c both run, in that order
    {"from": ["b", "c"], "to": "d"}                              Join: d runs once b and c have both run
Any route except a fork and a join may have max_visits, the most times its target may run.

A node without a route leaving it goes on to the next node listed. A node with "repeat": {"until": ..., "max": n}
runs again until the condition holds; that is a Branch back to itself.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..core.expressions import Names, evaluate, is_expression
from ..core.roles import NodeKind, Rules
from ..core.runtime import END, START, choose

Spec = dict[str, Any]
Link = tuple[str, str]


def same_spec(old: Spec, new: Spec) -> bool:
    """Whether two specs are the same workflow. Dict equality misses the node order, which sets the run order."""
    return old == new and list(old.get("nodes") or {}) == list(new.get("nodes") or {})


def bare(text: str) -> str:
    """An expression without its braces, if it has them."""
    return text[1:-1] if is_expression(text) else text


@dataclass(frozen=True)
class Route(ABC):
    """Where the run goes after a node."""

    @property
    @abstractmethod
    def sources(self) -> tuple[str, ...]:
        """The nodes this route leaves."""

    @property
    @abstractmethod
    def targets(self) -> tuple[str, ...]:
        """Every place this route can lead to."""

    @property
    def limit(self) -> int | None:
        return None

    @property
    def label(self) -> str:
        """What a diagram writes on the route."""
        return ""

    def ways(self, inputs: Names) -> tuple[str, ...]:
        """Where the route can lead when only the inputs are known."""
        return self.targets

    def links(self) -> list[Link]:
        return [(source, target) for source in self.sources for target in self.targets]


@dataclass(frozen=True)
class Go(Route):
    source: str
    to: str
    max_visits: int | None = None

    sources = property(lambda self: (self.source,))
    targets = property(lambda self: (self.to,))
    limit = property(lambda self: self.max_visits)


@dataclass(frozen=True)
class Branch(Route):
    source: str
    when: str
    to: str
    otherwise: str
    max_visits: int | None = None
    repeat: bool = False

    sources = property(lambda self: (self.source,))
    targets = property(lambda self: (self.to, self.otherwise))
    limit = property(lambda self: self.max_visits)
    label = property(lambda self: self.when)

    def ways(self, inputs: Names) -> tuple[str, ...]:
        try:
            return (self.to if evaluate(self.when, {"inputs": inputs}) else self.otherwise,)
        except Exception:
            return self.targets


@dataclass(frozen=True)
class Switch(Route):
    source: str
    on: str
    cases: dict[str, str]
    default: str | None = None
    max_visits: int | None = None

    sources = property(lambda self: (self.source,))
    targets = property(
        lambda self: tuple(dict.fromkeys([*self.cases.values(), *filter(None, [self.default])]))
    )
    limit = property(lambda self: self.max_visits)
    label = property(lambda self: self.on)

    def ways(self, inputs: Names) -> tuple[str, ...]:
        try:
            return (choose(evaluate(self.on, {"inputs": inputs}), self.cases, self.default),)
        except Exception:
            return self.targets


@dataclass(frozen=True)
class Fork(Route):
    source: str
    to: tuple[str, ...]

    sources = property(lambda self: (self.source,))
    targets = property(lambda self: self.to)


@dataclass(frozen=True)
class Join(Route):
    froms: tuple[str, ...]
    to: str

    sources = property(lambda self: self.froms)
    targets = property(lambda self: (self.to,))


@dataclass(frozen=True)
class NodeSpec:
    """One node of the JSON, typed."""

    name: str
    kind: NodeKind
    target: Any
    given: Any = field(default_factory=dict)
    collect: bool = False
    each: str | None = None
    alias: str = "item"
    skill: str | None = None
    repeat: tuple[str, int] | None = None


def kind_of(node: Spec) -> NodeKind:
    """What the node does, from the first kind key it has."""
    return next(kind for kind in NodeKind if kind in node)


def node_spec(name: str, node: Spec) -> NodeSpec:
    """The typed form of one node of the JSON. The node must have the right shape."""
    kind = kind_of(node)
    repeat = node.get("repeat")
    return NodeSpec(
        name,
        kind,
        node[kind],
        node.get("with") or {},
        bool(node.get("collect")),
        bare(node["map"]) if node.get("map") is not None else None,
        node.get("as") or "item",
        node.get("skill"),
        (bare(repeat["until"]), repeat["max"]) if isinstance(repeat, dict) else None,
    )


def edge_start(edge: Any) -> list[str]:
    """The nodes an edge of the JSON leaves, or [] when it has no shape the checks take."""
    if isinstance(edge, list) and len(edge) == 2:
        return [edge[0]]
    if isinstance(edge, dict):
        begin = edge.get("from")
        return list(begin) if isinstance(begin, list) else [begin]
    return []


def in_order(spec: Spec) -> list:
    """The edges of a workflow with the listed order filled in: start goes to the first node, and a node that no edge
    leaves goes to the next node, the last one to end. A spec keeps only the edges its author wrote."""
    edges, nodes = spec.get("edges") or [], spec.get("nodes")
    if not isinstance(edges, list) or not isinstance(nodes, dict):
        return edges
    leaving = {start for edge in edges for start in edge_start(edge)}
    names = list(nodes)
    filled = [] if START in leaving or not names else [[START, names[0]]]
    filled += edges
    for place, name in enumerate(names):
        if name not in leaving:
            filled.append([name, names[place + 1] if place + 1 < len(names) else END])
    return filled


def route(edge: Any) -> Route:
    """The typed form of one edge of the JSON. The edge must have the right shape."""
    if isinstance(edge, list):
        return Go(edge[0], edge[1])
    begin, to, limit = edge["from"], edge.get("to"), edge.get("max_visits")
    if "switch" in edge:
        return Switch(begin, bare(edge["switch"]), dict(edge["cases"]), edge.get("default"), limit)
    if isinstance(begin, list):
        return Join(tuple(begin), to)
    if isinstance(to, list):
        return Fork(begin, tuple(to))
    if edge.get("when") is not None:
        return Branch(begin, bare(edge["when"]), to, edge["otherwise"], limit)
    return Go(begin, to, limit)


def routes(spec: Spec) -> list[Route]:
    """Every route of the workflow, with the listed order filled in and repeats made into branches."""
    nodes = spec.get("nodes") or {}
    made = []
    for one in map(route, in_order(spec)):
        repeat = (
            nodes.get(one.sources[0], {}).get("repeat") if isinstance(one, Go) and one.limit is None else None
        )
        if isinstance(repeat, dict):
            one = Branch(one.sources[0], bare(repeat["until"]), one.to, one.sources[0], repeat["max"], True)
        made.append(one)
    return made


def arrows(made: list[Route]) -> list[Link]:
    """Every arrow that the routes draw."""
    return [link for one in made for link in one.links()]


def reach(begin: str, made: list[Route], without: str | None = None, inputs: Names | None = None) -> set[str]:
    """The places that can be reached from begin, not through without. A join is reached once all its sources are.
    With inputs, a route that the inputs decide leads only one way."""
    seen: set[str] = set()
    todo = [begin]
    while todo:
        here = todo.pop()
        if here in seen or here == without:
            continue
        seen.add(here)
        for one in made:
            if here in one.sources and (not isinstance(one, Join) or set(one.sources) <= seen):
                todo += one.targets if inputs is None else one.ways(inputs)
    return seen


def reachable(spec: Spec, inputs: Names) -> set[str]:
    """The nodes a run with these inputs can reach. A branch that the inputs rule out needs none of its roles."""
    return reach(START, routes(spec), inputs=inputs) - {START, END}


def restored(spec: Spec, inputs: Names, near: set[str] | None = None) -> list[str]:
    """The roles of restore that a run with these inputs can change: those a reachable node uses, or that no node names."""
    nodes = spec.get("nodes") or {}
    near = reachable(spec, inputs) if near is None else near
    named = {
        node[k]: name for name, node in nodes.items() for k in (NodeKind.ACT, NodeKind.READ) if k in node
    }
    used = {
        node[k]
        for name, node in nodes.items()
        if name in near
        for k in (NodeKind.ACT, NodeKind.READ)
        if k in node
    }
    return [role for role in spec.get("restore") or [] if role in used or role not in named]


def step_limit(spec: Spec) -> int:
    """The most node visits a run of spec may take before it counts as stuck."""
    return 10 + len(spec["nodes"]) * (2 + sum(one.limit or 0 for one in routes(spec)))


@dataclass(frozen=True)
class Program:
    """A workflow, typed: its nodes in listed order and its routes."""

    name: str
    description: str
    inputs: Rules
    nodes: dict[str, NodeSpec]
    routes: list[Route]
    outputs: dict[str, Any]
    restore: list[str]
    max_seconds: float | None

    def leaving(self, name: str) -> Route:
        """The route that leaves name: the one the checks allow."""
        return next(one for one in self.routes if name in one.sources)


def program(spec: Spec) -> Program:
    """The typed form of a checked workflow spec."""
    return Program(
        spec["name"],
        spec.get("description", ""),
        spec.get("inputs") or {},
        {name: node_spec(name, node) for name, node in (spec.get("nodes") or {}).items()},
        routes(spec),
        spec.get("outputs") or {},
        list(spec.get("restore") or []),
        spec.get("max_seconds"),
    )
