import difflib
import hashlib
import json
import re
from typing import TYPE_CHECKING, Annotated, Any, Callable, Iterable, Iterator, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from . import steps as step_module
from .agents import converse
from .expressions import expressions_in, fill, references
from .particle_scope import SurveyRunner, scope_for_workflow, survey_ports
from .roles import ScopeError, ValueType, check_args, check_value, roles, types
from .standalone import (END as LAST, START as FIRST, Edge, Names, NodeKind, Rules, RunRecord, Spec, TraceEntry, base_ports, edge_condition as condition,
                         edge_routes as routes, next_node, run_record, step_limit)
from .tools import tool_inputs, tool_outputs

workflow_keys = {"name", "description", "inputs", "nodes", "edges", "outputs", "restore", "max_seconds"}
agent_keys = {"name", "description", "inputs", "skill", "tools", "answer", "model", "max_turns", "max_seconds"}
node_kinds = tuple(NodeKind)
kind_words = ", ".join(NodeKind)
input_types = (*types, ValueType.IMAGE)
nested_kinds = (NodeKind.WORKFLOW, NodeKind.AGENT)
SKILL = "skill"  # an agent node may name another agent whose task it takes on
name_rule = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
taken = {"inputs", "visits", "start", "end", "first", "pi", "true", "false", "none"}


Link = tuple[str, str]
Memo = dict[tuple[str, bool, tuple[str, ...]], list[str]]


def merge(old: dict[str, Any] | None, new: dict[str, Any] | None) -> dict[str, Any]:
    return {**(old or {}), **(new or {})}


class State(TypedDict, total=False):
    inputs: Names
    outputs: Annotated[dict[str, Names], merge]
    visits: Annotated[dict[str, int], merge]


def close_to(word: Any, options: Iterable[Any]) -> str:
    near = difflib.get_close_matches(str(word), [str(o) for o in options], 3, 0.5)
    return f" Did you mean {' or '.join(near)}?" if near else ""


def arrows(edges: list) -> Iterator[Link]:
    for edge in routes(edges):
        yield edge["from"], edge["to"]
        if edge["when"] is not None:
            yield edge["from"], edge["otherwise"]


def reach(begin: str, links: list[Link], without: str | None = None) -> set[str]:
    seen, todo = set(), [begin]
    while todo:
        here = todo.pop()
        if here in seen or here == without:
            continue
        seen.add(here)
        todo += [b for a, b in links if a == here]
    return seen


class Shelf:
    def __init__(self, specs: dict[str, Spec] | None = None, under: "Book | None" = None) -> None:
        self.specs, self.under = specs or {}, under

    def spec(self, name: str) -> Spec | None:
        return self.specs.get(name) or (self.under.spec(name) if self.under else None)

    def tool(self, name: str) -> Spec | None:
        return self.under.tool(name) if self.under else None


if TYPE_CHECKING:
    from .library import Library
    Book = Shelf | Library  # where an entry finds the workflows and connected tools it names


def is_agent(spec: Any) -> bool:
    return isinstance(spec, dict) and "nodes" not in spec and bool({SKILL, "answer"} & set(spec))


def entry(spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None) -> "Entry":
    return (Agent if is_agent(spec) else Workflow)(spec, book, above, memo)


class Entry:
    keys: frozenset[str] = frozenset()
    word = ""

    def __init__(self, spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None) -> None:
        self.memo = {} if memo is None else memo
        if not isinstance(spec, dict):
            raise ValueError("a workflow is an object with name, description, inputs, nodes, edges and outputs")
        self.spec = json.loads(json.dumps(spec))
        self.book = book or Shelf()
        self.name = str(self.spec.get("name", ""))
        self.above = (*above, self.name)
        self.inputs = self.spec.get("inputs") or {}

    def child(self, name: str, agent: bool = False) -> "Entry":
        if name in self.above:
            raise ValueError(f"{name} would run itself")
        if len(self.above) > 5:
            raise ValueError("workflows may be nested at most 5 deep")
        spec = self.book.spec(name)
        if spec is None:
            raise ValueError(f"there is no {'agent' if agent else 'workflow'} {name!r} in the library")
        if is_agent(spec) != agent:
            raise ValueError(f"{name} is {'a workflow' if agent else 'an agent'}; use it with {'workflow' if agent else 'agent'}")
        return entry(spec, self.book, self.above, self.memo)

    def inner_problems(self, name: str, agent: bool = False) -> list[str]:
        key = (name, agent, self.above)
        if key not in self.memo:
            try:
                self.memo[key] = self.child(name, agent).problems()
            except ValueError as problem:
                self.memo[key] = [str(problem)]
        return self.memo[key]

    def children(self) -> dict[str, "Entry"]:
        return {}

    def own_roles(self, reading: bool) -> set[str]:
        return set()

    def own_tools(self) -> set[str]:
        return set()

    def leaves(self) -> set[str]:
        return set()

    def _problems(self) -> list[str]:
        return []

    def tree(self) -> Iterator["Entry"]:
        yield self
        for child in self.children().values():
            yield from child.tree()

    def hash(self) -> str:
        parts = {"spec": self.spec, "workflows": {name: child.hash() for name, child in sorted(self.children().items())}}
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def roles(self, reading: bool = False) -> set[str]:
        return {role for one in self.tree() for role in one.own_roles(reading)}

    def outside(self) -> set[str]:
        return {tool for one in self.tree() for tool in one.own_tools()}

    def agents(self) -> list[str]:
        return sorted({one.name for one in self.tree() if isinstance(one, Agent)})

    def problems(self) -> list[str]:
        try:
            return self._problems()
        except (TypeError, AttributeError, KeyError, IndexError) as problem:
            return [f"the {self.word} does not have the right shape: {type(problem).__name__}: {problem}"]

    def _head_problems(self) -> list[str]:
        spec = self.spec
        bad = [f"unknown key {key!r}; {self.word} has {', '.join(sorted(self.keys))}" for key in sorted(set(spec) - self.keys)]
        if not name_rule.match(self.name):
            bad.append("name must be lowercase letters, digits and underscores, starting with a letter")
        elif self.name in step_module.steps:
            bad.append(f"{self.name} is already the name of a step; choose another name")
        if not str(spec.get("description", "")).strip():
            bad.append(f"description is empty; say what the {self.word} does and when to use it")
        limit = spec.get("max_seconds")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0 < limit <= 86400):
            bad.append("max_seconds must be a number from 0 to 86400")
        return bad

    def _rule_problems(self, what: str, rules: Rules) -> list[str]:
        bad = []
        for name, rule in rules.items():
            if not name_rule.match(name):
                bad.append(f"{what} name {name!r} must be lowercase letters, digits and underscores")
            if not isinstance(rule, dict) or rule.get("type") not in input_types:
                bad.append(f"{what} {name} needs a type: {', '.join(input_types)}")
                continue
            ends = [rule.get(key) for key in ("min", "max")]
            if any(end is not None and (isinstance(end, bool) or not isinstance(end, (int, float))) for end in ends):
                bad.append(f"{what} {name}: min and max must be numbers")
                continue
            if None not in ends and ends[0] > ends[1]:
                bad.append(f"{what} {name}: min is above max")
            if rule.get("choices") is not None and not isinstance(rule["choices"], list):
                bad.append(f"{what} {name}: choices must be a list")
                continue
            if rule.get("default") is not None:
                try:
                    check_value(f"{what} {name} default", rule["default"], rule)
                except ValueError as problem:
                    bad.append(str(problem))
        return bad

    def check(self) -> "Entry":
        bad = self.problems()
        if bad:
            raise ValueError(f"{self.word} {self.name or '?'} has {len(bad)} problem(s): " + "; ".join(bad))
        return self

    def check_inputs(self, given: Names | None) -> Names:
        return check_args(f"{self.word} {self.name}", given or {}, self.inputs)

    def run(self, scope: Any, inputs: Names | None = None, **options: Any) -> RunRecord:
        return run(self, scope, inputs, **options)


def tool_names(name: str) -> list[str]:
    safe = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    if name not in roles:
        return [safe]
    role = roles[name]
    return [*([f"set_{safe}" if role.can_read else safe] if role.can_act else []), *([f"read_{safe}"] if role.can_read else [])]


class Agent(Entry):
    word = "agent"
    keys = agent_keys

    def __init__(self, spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None) -> None:
        super().__init__(spec, book, above, memo)
        self.answer: Rules = self.spec.get("answer") or {}
        self.tools: list[str] = self.spec.get("tools") or []

    def children(self) -> dict[str, Entry]:
        return {name: self.child(name) for name in self.tools if name not in roles and "." not in name}

    def taking(self, skill: "Agent") -> "Agent":
        """This agent doing the task of skill: its model and rules, the skill's task, inputs and answer, and both sets of tools."""
        spec = {**self.spec, "description": skill.spec.get("description", ""), "inputs": skill.inputs, "answer": skill.answer,
                "tools": list(dict.fromkeys([*self.tools, *skill.tools])), "skill": f"{self.spec['skill']}\n\n# Skill: {skill.name}\n\n{skill.spec['skill']}"}
        spec.update({key: skill.spec[key] for key in ("max_turns", "max_seconds") if key in skill.spec})
        return Agent(spec, self.book, self.above[:-1], self.memo)

    def leaves(self) -> set[str]:
        used = {name for name in self.own_roles(False) if roles[name].can_act and roles[name].can_read}
        return used.union(*(child.leaves() for child in self.children().values()))

    def own_roles(self, reading: bool) -> set[str]:
        return {name for name in self.tools if name in roles and not (reading and roles[name].can_act)}

    def own_tools(self) -> set[str]:
        return {name for name in self.tools if name not in roles and "." in name}

    def _problems(self) -> list[str]:
        bad = self._head_problems()
        for key, shape in (("inputs", dict), ("answer", dict), ("tools", list)):
            if self.spec.get(key) is not None and not isinstance(self.spec[key], shape):
                return bad + [f"{key} must be {'an object' if shape is dict else 'a list'}"]
        if not isinstance(self.spec.get("skill"), str) or not self.spec["skill"].strip():
            bad.append("skill is empty; write in Markdown how the agent must do its task")
        elif len(self.spec["skill"]) > 20000:
            bad.append("skill may have at most 20000 characters")
        if not self.answer:
            bad.append("answer is empty; list the values the agent must give, each with a type")
        bad += self._rule_problems("input", self.inputs) + self._rule_problems("answer", self.answer)
        if any(isinstance(rule, dict) and rule.get("type") == ValueType.IMAGE for rule in self.answer.values()):
            bad.append("an agent cannot answer with an image")
        turns = self.spec.get("max_turns")
        if turns is not None and (isinstance(turns, bool) or not isinstance(turns, int) or not 1 <= turns <= 100):
            bad.append("max_turns must be a whole number from 1 to 100")
        if self.spec.get("model") is not None and not isinstance(self.spec["model"], str):
            bad.append("model must be the name of a model")
        for name in self.tools:
            problem = self._tool_problem(name)
            if problem:
                bad.append(f"tools: {problem}")
        called = [called for name in self.tools if isinstance(name, str) for called in tool_names(name)]
        for name in sorted({name for name in called if called.count(name) > 1 or name in ("answer", "give_up")}):
            bad.append(f"tools: two tools would both be called {name}, or it is the name of answer or give_up; leave one out")
        return bad

    def _tool_problem(self, name: Any) -> str:
        if not isinstance(name, str):
            return f"{name!r} is not a name"
        if name in roles:
            return ""
        if "." in name:
            return "" if self.book.tool(name) else f"there is no role or connected tool {name!r}.{close_to(name, roles)}"
        if name in step_module.steps:
            return f"{name} is a step, and an agent can only use roles, connected tools and workflows"
        inner = self.inner_problems(name)
        return f"{name}: {inner[0]}" if inner and not inner[0].startswith(("there is no", f"{name} would")) else (inner[0] if inner else "")


class Workflow(Entry):
    word = "workflow"
    keys = workflow_keys

    def __init__(self, spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None) -> None:
        super().__init__(spec, book, above, memo)
        self.nodes: dict[str, Spec] = self.spec.get("nodes") or {}
        self.edges: list = self.spec.get("edges") or []
        self.outputs: Names = self.spec.get("outputs") or {}

    def children(self) -> dict[str, Entry]:
        return {f"{node[kind]}+{node[SKILL]}" if SKILL in node else node[kind]: self.agent_of(node) if kind is NodeKind.AGENT else self.child(node[kind])
                for node in self.nodes.values() for kind in nested_kinds if kind in node}

    def agent_of(self, node: Spec) -> Agent:
        """The agent of an agent node, given the node's skill if it names one."""
        agent = cast(Agent, self.child(node[NodeKind.AGENT], True))
        return agent.taking(cast(Agent, self.child(node[SKILL], True))) if SKILL in node else agent

    def own_roles(self, reading: bool) -> set[str]:
        used = set(self.spec.get("restore") or [])
        for node in self.nodes.values():
            used |= {node[kind] for kind in ((NodeKind.READ,) if reading else (NodeKind.ACT, NodeKind.READ)) if kind in node}
        return used

    def leaves(self) -> set[str]:
        used = {node[NodeKind.ACT] for node in self.nodes.values() if NodeKind.ACT in node and roles[node[NodeKind.ACT]].can_read}
        for child in self.children().values():
            used |= child.leaves()
        return used - set(self.spec.get("restore") or [])

    def own_tools(self) -> set[str]:
        return {node[NodeKind.TOOL] for node in self.nodes.values() if NodeKind.TOOL in node}

    def ports(self, node: Spec) -> tuple[Rules, Rules]:
        known = survey_ports(node) or base_ports(node)
        if known:
            return known
        if NodeKind.TOOL in node:
            return tool_inputs(self.book.tool(node[NodeKind.TOOL])), tool_outputs
        if NodeKind.AGENT in node:
            agent = self.agent_of(node)
            return agent.inputs, agent.answer
        child = self.child(node[NodeKind.WORKFLOW])
        return child.inputs, {name: {"type": ValueType.ANY} for name in child.outputs}

    def _problems(self) -> list[str]:
        spec = self.spec
        bad = self._head_problems()
        for key, shape in (("inputs", dict), ("nodes", dict), ("edges", list), ("outputs", dict), ("restore", list)):
            if spec.get(key) is not None and not isinstance(spec[key], shape):
                return bad + [f"{key} must be {'an object' if shape is dict else 'a list'}"]
        if not self.nodes:
            return bad + ["nodes is empty"]
        if len(self.nodes) > 60:
            bad.append("a workflow may have at most 60 nodes")
        bad += self._rule_problems("input", self.inputs)
        sound, node_problems = self._node_problems()
        bad += node_problems
        for role in spec.get("restore") or []:
            able = [r.name for r in roles.values() if r.can_act and r.can_read]
            if role not in able:
                bad.append(f"restore: {role!r} is not a role that can be read and set; use {', '.join(able)}")
        bad += self._edge_problems()
        try:
            links = list(arrows(self.edges))
            list(routes(self.edges))
        except Exception:
            return bad
        self.sound = sound
        for name, node in sound.items():
            bad += self._given_problems(name, node, links)
        for edge in routes(self.edges):
            if edge["when"] is not None:
                bad += self._reference_problems(f"the edge from {edge['from']}", condition(edge), edge["from"], links, after=True)
        for name, value in self.outputs.items():
            if not list(expressions_in(value)):
                bad.append(f"output {name} must be an expression such as \"{{node.output}}\"")
            for text in expressions_in(value):
                bad += self._reference_problems(f"output {name}", text, LAST, links)
        return list(dict.fromkeys(bad))

    def _node_problems(self) -> tuple[dict[str, Spec], list[str]]:
        bad, sound = [], {}
        for name, node in self.nodes.items():
            if not name_rule.match(name) or name in taken:
                bad.append(f"node name {name!r} is not allowed; use lowercase letters, digits and underscores, and none of {', '.join(sorted(taken))}")
            if not isinstance(node, dict):
                bad.append(f"node {name} must be an object")
                continue
            extra = sorted(set(node) - set(node_kinds) - {"with", "collect"} - ({SKILL} if NodeKind.AGENT in node else set()))
            if extra:
                bad.append(f"node {name} has unknown keys {', '.join(extra)}; it has one of {kind_words}, then with and collect, "
                           f"and an agent node may name a {SKILL}")
            kinds = [kind for kind in node_kinds if kind in node]
            if len(kinds) != 1:
                bad.append(f"node {name} needs exactly one of {kind_words}")
                continue
            problem = self._target_problem(kinds[0], node[kinds[0]]) or self._skill_problem(node)
            if problem:
                bad.append(f"node {name}: {problem}")
            else:
                sound[name] = node
        return sound, bad

    def _skill_problem(self, node: Spec) -> str:
        if SKILL not in node or NodeKind.AGENT not in node:
            return ""
        if node[SKILL] == node[NodeKind.AGENT]:
            return f"skill {node[SKILL]} is the node's own agent; leave skill out"
        inner = self.inner_problems(node[SKILL], True) or self.agent_of(node).problems()
        return f"skill {node[SKILL]}: {inner[0]}" if inner else ""

    def _target_problem(self, kind: NodeKind, target: Any) -> str:
        if kind in (NodeKind.ACT, NodeKind.READ):
            if target not in roles:
                return f"there is no role {target!r}.{close_to(target, roles)} Roles: {', '.join(roles)}"
            if not (roles[target].can_act if kind is NodeKind.ACT else roles[target].can_read):
                return f"the role {target} cannot be used with {kind}; use {NodeKind.READ if kind is NodeKind.ACT else NodeKind.ACT}"
        elif kind is NodeKind.STEP:
            if target not in step_module.steps:
                return f"there is no step {target!r}.{close_to(target, step_module.steps)} Steps: {', '.join(step_module.steps)}"
        elif kind is NodeKind.TOOL:
            if not self.book.tool(target):
                return f"there is no connected tool {target!r}; find its whole name, server.tool, with find_nodes"
        else:
            inner = self.inner_problems(target, kind is NodeKind.AGENT)
            return inner[0] if inner else ""
        return ""

    def _given_problems(self, name: str, node: Spec, links: list[Link]) -> list[str]:
        bad = []
        takes, _ = self.ports(node)
        given = node.get("with") or {}
        if not isinstance(given, dict):
            return [f"node {name}: with must be an object"]
        target = next(node[kind] for kind in node_kinds if kind in node)
        for key in sorted(set(given) - set(takes)):
            bad.append(f"node {name}: {target} has no input {key!r}.{close_to(key, takes)} It takes {', '.join(takes) or 'nothing'}")
        for key, rule in takes.items():
            if key not in given:
                if "default" not in rule:
                    bad.append(f"node {name}: {target} needs {key} ({rule.get('type', 'any')} {rule.get('unit', '')}: {rule.get('doc', '')})")
            elif not list(expressions_in(given[key])):
                try:
                    check_value(f"node {name} {key}", given[key], rule)
                except ValueError as problem:
                    bad.append(str(problem))
        for text in expressions_in(given):
            bad += self._reference_problems(f"node {name}", text, name, links)
        return bad

    def _edge_problems(self) -> list[str]:
        bad = []
        for edge in self.edges:
            if isinstance(edge, dict):
                extra = sorted(set(edge) - {"from", "to", "when", "otherwise", "max_visits"})
                if extra:
                    bad.append(f"edge {json.dumps(edge)} has unknown keys {', '.join(extra)}")
                if ("when" in edge) != ("otherwise" in edge):
                    bad.append(f"edge {json.dumps(edge)} needs both when and otherwise, or neither")
                if "when" in edge and not isinstance(edge["when"], str):
                    bad.append(f"edge {json.dumps(edge)}: when must be an expression")
            elif not (isinstance(edge, list) and len(edge) == 2):
                bad.append(f"edge {json.dumps(edge)} must be [from, to] or an object with from, to, when, otherwise and max_visits")
        if bad:
            return bad
        known = {FIRST, LAST, *self.nodes}
        links = list(arrows(self.edges))
        for link in links:
            for place in link:
                if place not in known:
                    bad.append(f"an edge names {place!r}, which is not a node.{close_to(place, known)}")
            if link[0] == LAST or link[1] == FIRST:
                bad.append(f"the edge from {link[0]} to {link[1]} goes the wrong way")
        if bad:
            return bad
        for name in self.nodes:
            leaving = sum(edge["from"] == name for edge in routes(self.edges))
            if leaving > 1:
                bad.append(f"node {name} has {leaving} edges leaving it; give it one edge, with when and otherwise if it must choose")
        if sum(a == FIRST for a, _ in links) != 1:
            bad.append("exactly one edge must leave start, and it can have no condition")
        ahead, back = reach(FIRST, links), reach(LAST, [(b, a) for a, b in links])
        for name in self.nodes:
            if name not in ahead:
                bad.append(f"node {name} is never reached from start")
            elif name not in back:
                bad.append(f"node {name} never gets to end")
        unlimited = []
        for edge in routes(self.edges):
            limit = edge["max_visits"]
            if limit is None:
                unlimited += arrows([{k: v for k, v in edge.items()}])
            elif isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
                bad.append(f"max_visits on the edge from {edge['from']} must be a whole number from 1 to 1000")
        for a, b in unlimited:
            if a in reach(b, unlimited):
                bad.append(f"the loop through {a} and {b} has no limit; put max_visits on its conditional edge")
                break
        return bad

    def _reference_problems(self, where: str, text: str, at: str, links: list[Link], after: bool = False) -> list[str]:
        try:
            found = references(text)
        except ValueError as problem:
            return [f"{where}: {problem}"]
        bad = []
        for name, chain, sheltered in found:
            if name == "inputs":
                if chain and chain[0] not in self.inputs:
                    bad.append(f"{where}: there is no input {chain[0]!r}.{close_to(chain[0], self.inputs)} Inputs: {', '.join(self.inputs) or 'none'}")
            elif name == "visits":
                if chain and chain[0] not in self.nodes:
                    bad.append(f"{where}: visits.{chain[0]} does not name a node")
            elif name not in self.nodes:
                bad.append(f"{where}: {name!r} in {text!r} is not a node or inputs.{close_to(name, self.nodes)}")
            else:
                if name not in getattr(self, "sound", self.nodes):
                    continue
                _, gives = self.ports(self.nodes[name])
                offered = [*gives, "used", *(["all"] if self.nodes[name].get("collect") else [])]
                if chain and chain[0] not in offered:
                    hint = " Add \"collect\": true to that node to use .all." if chain[0] == "all" else close_to(chain[0], offered)
                    bad.append(f"{where}: node {name} has no output {chain[0]!r}.{hint} It gives {', '.join(offered) or 'nothing'}")
                early = at in reach(FIRST, links, without=name) or (name == at and not after)
                if early and not sheltered:
                    bad.append(f"{where}: {name} may not have run yet; use first({'.'.join([name, *chain[:1]])}, another value)")
        return bad

    def graph(self, job: "Job | None" = None) -> CompiledStateGraph:
        graph = StateGraph(State)
        for name, node in self.nodes.items():
            graph.add_node(name, self._work(name, node, job))
        for edge in routes(self.edges):
            here = START if edge["from"] == FIRST else edge["from"]
            if edge["when"] is None and edge["max_visits"] is None:
                graph.add_edge(here, END if edge["to"] == LAST else edge["to"])
            else:
                targets = {t: END if t == LAST else t for t in (edge["to"], edge["otherwise"]) if t}
                graph.add_conditional_edges(here, self._router(edge), targets)
        return graph.compile()

    def mermaid(self) -> str:
        return self.graph().get_graph().draw_mermaid()

    def names(self, state: State) -> Names:
        visits = {**dict.fromkeys(self.nodes, 0), **(state.get("visits") or {})}
        return {"inputs": state.get("inputs") or {}, "visits": visits, **(state.get("outputs") or {})}

    def _router(self, edge: Edge) -> Callable[[State], str]:
        def route(state: State) -> str:
            return next_node(edge, self.names(state))

        route.__name__ = "choose" if edge["when"] is None else condition(edge)
        return route

    def _work(self, name: str, node: Spec, job: "Job | None") -> Callable[[State], State]:
        def work(state: State) -> State:
            return job.node(self, name, node, state)

        return work


class Job(SurveyRunner):
    """A run through LangGraph, which can also hold agents and tools of other servers."""

    def __init__(self, scope: Any, max_seconds: float, on_event: Callable[[TraceEntry], None] | None = None, model: Any = None) -> None:
        super().__init__(scope, max_seconds)
        self.on_event = on_event
        self.model = model

    def report(self, entry: TraceEntry) -> None:
        if self.on_event:
            self.on_event(entry)

    def ports(self, owner: "Workflow", node: Spec) -> tuple[Rules, Rules]:
        return owner.ports(node)

    def call(self, owner: "Workflow", name: str, node: Spec, args: Names) -> Names:
        if NodeKind.TOOL in node:
            return self.scope.use(node[NodeKind.TOOL], args, self.left())
        return super().call(owner, name, node, args)

    def nested(self, owner: "Workflow", name: str, node: Spec, args: Names) -> Names:
        return self.inside(name, owner.agent_of(node) if NodeKind.AGENT in node else owner.child(node[NodeKind.WORKFLOW]), args)

    def node(self, workflow: "Workflow", name: str, node: Spec, state: State) -> State:
        got, visit = self.run_node(workflow, name, node, workflow.names(state))
        return {"outputs": {name: got}, "visits": {name: visit}}

    def spec_of(self, one: Entry) -> Spec:
        return one.spec

    def enter(self, one: Entry, inputs: Names) -> Names:
        if isinstance(one, Agent):
            return self.within(one.spec, lambda: converse(self, one, inputs))
        return super().enter(one, inputs)

    def walk(self, workflow: "Workflow", inputs: Names) -> Names:
        state = workflow.graph(self).invoke({"inputs": inputs, "outputs": {}, "visits": {}}, {"recursion_limit": step_limit(workflow.spec)})
        names = workflow.names(state)
        return {name: fill(value, names) for name, value in workflow.outputs.items()}


def why_not(one: Entry, scope: Any, model: Any = None) -> str:

    missing = sorted(one.roles() - set(scope.available()))
    if missing:
        return f"this microscope cannot run {one.name}; it has nothing for {', '.join(missing)}"
    blind = sorted(one.roles(reading=True) & set(scope.unreadable))
    if blind:
        return f"this microscope cannot run {one.name}; it can set but not read {', '.join(blind)}"
    absent = sorted(one.outside() - set(scope.tools()))
    if absent:
        return f"{one.name} needs {', '.join(absent)}, and no connected server has it"
    if one.agents() and not model:
        return f"{one.name} uses the agents {', '.join(one.agents())}, and no model is set; give agent.model in the config"
    return ""


def run(workflow: Entry, scope: Any, inputs: Names | None = None, max_seconds: float | None = None,
        on_event: Callable[[TraceEntry], None] | None = None, run_id: str | None = None, model: Any = None) -> RunRecord:
    workflow.check()
    inputs = workflow.check_inputs(inputs)
    problem = why_not(workflow, scope, model)
    if problem:
        raise ScopeError(problem)
    scope = scope_for_workflow(scope, workflow)
    job = Job(scope, float(max_seconds or workflow.spec.get("max_seconds") or 600), on_event, model)
    return run_record(job, workflow, inputs, workflow.outside(), run_id, hash=workflow.hash())
