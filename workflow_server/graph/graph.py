"""The entries of the library, workflows and agents: how they are checked, and how a run goes.

An Entry wraps the JSON of one workflow or agent, its spec, and is a Flow that a Run can enter. problems() lists what
is wrong with it. run() starts a Job: a Run that also has tools and agents, and walks workflows through LangGraph.
"""

import ast
import hashlib
import json
import re
import uuid
from typing import TYPE_CHECKING, Any, Callable, Iterator, cast

from ..core import steps as step_module
from ..core.expressions import (
    compiled,
    expressions_in,
    is_expression,
    parse,
    references,
    source_of,
    to_python,
)
from ..core.image_nodes import ImagingScope
from ..core.particle_scope import Survey, scope_for_workflow, survey_ports
from ..core.roles import NodeKind, Rule, Rules, ScopeError, ValueType, check_args, check_value, roles, types
from ..core.runtime import END, START, Flow, Names, Node, Run, RunRecord, TraceEntry, run_record
from ..core.scope import DirectScope
from ..utils import event_log
from ..utils.event_log import Event
from .agents import converse
from .checks import close_to, edge_problems, is_number, is_whole, name_rule, rule_problems, unit_problems
from .ir import (
    Branch,
    Link,
    NodeSpec,
    Route,
    Spec,
    Switch,
    arrows,
    node_spec,
    reach,
    reachable,
    restored,
    routes,
)
from .tools import tool_inputs, tool_outputs

workflow_keys = {"name", "description", "inputs", "nodes", "edges", "outputs", "restore", "max_seconds"}
group_keys = {"inputs", "nodes", "edges", "outputs", "restore", "max_seconds"}
agent_keys = {
    "name",
    "description",
    "inputs",
    "skill",
    "tools",
    "answer",
    "model",
    "max_turns",
    "max_seconds",
}
node_kinds = tuple(NodeKind)
kind_words = ", ".join(NodeKind)
SKILL = "skill"  # an agent node may name another agent whose task it takes on
taken = {"inputs", "visits", "start", "end", "first", "pi", "true", "false", "none"}
logged = ("workflow", "backend", "bench", "status", "error", "seconds", "role_calls", "inputs", "outputs")

Remember = Callable[["Agent", str, Names], None]
Memo = dict[tuple[str, bool, tuple[str, ...]], list[str]]


class Shelf:
    """Workflows that are not in a library, by name, on top of a book that is."""

    def __init__(self, specs: dict[str, Spec] | None = None, under: "Book | None" = None) -> None:
        self.specs, self.under = specs or {}, under

    def spec(self, name: str) -> Spec | None:
        """The spec of name, from this shelf first and then from the book under it."""
        return self.specs.get(name) or (self.under.spec(name) if self.under else None)

    def tool(self, name: str) -> Spec | None:
        """The card of a connected tool, from the book under this shelf."""
        return self.under.tool(name) if self.under else None


if TYPE_CHECKING:
    from ..library.library import Library

    Book = Shelf | Library  # where an entry finds the workflows and connected tools it names


def is_agent(spec: Any) -> bool:
    """Whether spec is an agent: it has a skill or an answer, and no nodes."""
    return isinstance(spec, dict) and "nodes" not in spec and bool({SKILL, "answer"} & set(spec))


def entry(
    spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None
) -> "Entry":
    """The Agent or Workflow that spec describes."""
    return (Agent if is_agent(spec) else Workflow)(spec, book, above, memo)


class Entry(Flow):
    """One workflow or agent. above holds the names of the entries it runs inside, to stop it from running itself."""

    keys: frozenset[str] | set[str] = frozenset()
    word = ""
    parts: tuple["Entry", ...] = ()

    def __init__(
        self, spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None
    ) -> None:
        self.memo = {} if memo is None else memo
        if not isinstance(spec, dict):
            raise ValueError(
                "a workflow is an object with name, description, inputs, nodes, edges and outputs"
            )
        self.spec = json.loads(json.dumps(spec))
        self.book = book or Shelf()
        self.name = str(self.spec.get("name", ""))
        self.above = (*above, self.name)
        self.inputs = self.spec.get("inputs") or {}
        self.max_seconds = self.spec.get("max_seconds")

    def child(self, name: str, agent: bool = False) -> "Entry":
        """The workflow or agent that this entry names. It may not run itself or nest too deep."""
        if name in self.above:
            raise ValueError(f"{name} would run itself")
        if len(self.above) > 5:
            raise ValueError("workflows may be nested at most 5 deep")
        spec = self.book.spec(name)
        if spec is None:
            raise ValueError(f"there is no {'agent' if agent else 'workflow'} {name!r} in the library")
        if is_agent(spec) != agent:
            raise ValueError(
                f"{name} is {'a workflow' if agent else 'an agent'}; use it with {'workflow' if agent else 'agent'}"
            )
        return entry(spec, self.book, self.above, self.memo)

    def inner_problems(self, name: str, agent: bool = False) -> list[str]:
        """The problems of a named child entry. The memo keeps them, so each child is checked once."""
        key = (name, agent, self.above)
        if key not in self.memo:
            try:
                self.memo[key] = self.child(name, agent).problems()
            except ValueError as problem:
                self.memo[key] = [str(problem)]
        return self.memo[key]

    def children(self) -> dict[str, "Entry"]:
        """The workflows, groups and agents that this entry runs, by name."""
        return {}

    def own_roles(self, reading: bool) -> set[str]:
        """The roles this entry uses itself. With reading, only the roles it reads."""
        return set()

    def own_tools(self) -> set[str]:
        """The connected tools this entry uses itself."""
        return set()

    def leaves(self) -> set[str]:
        """The roles that a run sets and leaves changed."""
        return set()

    def _problems(self) -> list[str]:
        return []

    def tree(self) -> Iterator["Entry"]:
        """This entry and every entry inside it, as the library keeps them: an agent with a skill is the two agents."""
        if self.parts:
            for part in self.parts:
                yield from part.tree()
            return
        yield self
        for one in self.children().values():
            yield from one.tree()

    def hash(self) -> str:
        """A hash of the spec and of every workflow inside it."""
        named = {
            name: one.hash() for name, one in sorted(self.children().items()) if not isinstance(one, Group)
        }
        return hashlib.sha256(
            json.dumps({"spec": self.spec, "workflows": named}, sort_keys=True).encode()
        ).hexdigest()

    def roles(self, reading: bool = False, inputs: Names | None = None) -> set[str]:
        """The roles a run needs. A workflow given its inputs leaves out the branches they rule out."""
        return {role for one in self.tree() for role in one.own_roles(reading)}

    def defaults(self) -> Names:
        """The inputs that have a default, at that default."""
        return {name: rule["default"] for name, rule in self.inputs.items() if "default" in rule}

    def outside(self) -> set[str]:
        """The connected tools that this entry and every entry inside it use."""
        return {tool for one in self.tree() for tool in one.own_tools()}

    def agents(self) -> list[str]:
        """The names of the agents in this entry, sorted."""
        return sorted({one.name for one in self.tree() if isinstance(one, Agent)})

    def problems(self) -> list[str]:
        """What is wrong with this entry, in plain words. A spec of the wrong shape gives one problem."""
        try:
            return self._problems()
        except (TypeError, AttributeError, KeyError, IndexError) as problem:
            return [f"the {self.word} does not have the right shape: {type(problem).__name__}: {problem}"]

    def _head_problems(self) -> list[str]:
        """What is wrong with the keys, name, description and max_seconds."""
        spec = self.spec
        bad = [
            f"unknown key {key!r}; {self.word} has {', '.join(sorted(self.keys))}"
            for key in sorted(set(spec) - self.keys)
        ]
        if not name_rule.match(self.name):
            bad.append("name must be lowercase letters, digits and underscores, starting with a letter")
        elif self.name in step_module.steps:
            bad.append(f"{self.name} is already the name of a step; choose another name")
        if not str(spec.get("description", "")).strip():
            bad.append(f"description is empty; say what the {self.word} does and when to use it")
        limit = spec.get("max_seconds")
        if limit is not None and not (is_number(limit) and 0 < limit <= 86400):
            bad.append("max_seconds must be a number from 0 to 86400")
        return bad

    def _shape_problem(self, shapes: dict[str, type]) -> str:
        """The first key of the spec that is not the object or list it must be."""
        for key, shape in shapes.items():
            if self.spec.get(key) is not None and not isinstance(self.spec[key], shape):
                return f"{key} must be {'an object' if shape is dict else 'a list'}"
        return ""

    def check(self) -> "Entry":
        """This entry, or a ValueError that lists its problems."""
        bad = self.problems()
        if bad:
            raise ValueError(f"{self.word} {self.name or '?'} has {len(bad)} problem(s): " + "; ".join(bad))
        return self

    def check_inputs(self, given: Names | None) -> Names:
        """The given inputs, checked against the input rules."""
        return check_args(f"{self.word} {self.name}", given or {}, self.inputs)

    def run(self, scope: Any, inputs: Names | None = None, **options: Any) -> RunRecord:
        """Run this entry on scope. The options are those of the run function."""
        return run(self, scope, inputs, **options)


def tool_names(name: str) -> list[str]:
    """What an agent sees a role, tool or workflow as: a role that can be set and read becomes two tools."""
    safe = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    if name not in roles:
        return [safe]
    role = roles[name]
    return [
        *([f"set_{safe}" if role.can_read else safe] if role.can_act else []),
        *([f"read_{safe}"] if role.can_read else []),
    ]


class Agent(Entry):
    """A model with a skill to follow, tools to use and an answer to give."""

    word = "agent"
    keys = agent_keys

    def __init__(
        self, spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None
    ) -> None:
        super().__init__(spec, book, above, memo)
        self.answer: Rules = self.spec.get("answer") or {}
        self.outputs = tuple(self.answer)
        self.tools: list[str] = self.spec.get("tools") or []

    def walk(self, run: Run, inputs: Names) -> Names:
        return converse(cast("Job", run), self, inputs)

    def children(self) -> dict[str, Entry]:
        return {name: self.helper(name) for name in self.tools if name not in roles and "." not in name}

    def helper(self, name: str) -> Entry:
        """A workflow or agent that this agent calls as a tool, so it can hand a task to another agent."""
        return self.child(name, is_agent(self.book.spec(name)))

    def taking(self, skill: "Agent") -> "Agent":
        """This agent doing the task of skill: its model and rules, the skill's task, inputs and answer, and both sets of tools."""
        spec = {
            **self.spec,
            "description": skill.spec.get("description", ""),
            "inputs": skill.inputs,
            "answer": skill.answer,
            "tools": list(dict.fromkeys([*self.tools, *skill.tools])),
            "skill": f"{self.spec['skill']}\n\n# Skill: {skill.name}\n\n{skill.spec['skill']}",
        }
        spec.update(
            {
                key: skill.spec[key]
                for key in ("model", "max_turns", "max_seconds")
                if skill.spec.get(key) is not None
            }
        )
        joined = Agent(spec, self.book, self.above[:-1], self.memo)
        joined.parts = (self, skill)
        return joined

    def leaves(self) -> set[str]:
        """The roles that the agent can set and read, and those its helpers leave changed."""
        used = {name for name in self.own_roles(False) if roles[name].can_act and roles[name].can_read}
        return used.union(*(one.leaves() for one in self.children().values()))

    def own_roles(self, reading: bool) -> set[str]:
        return {name for name in self.tools if name in roles and not (reading and roles[name].can_act)}

    def own_tools(self) -> set[str]:
        return {name for name in self.tools if name not in roles and "." in name}

    def _problems(self) -> list[str]:
        bad = self._head_problems()
        shape = self._shape_problem({"inputs": dict, "answer": dict, "tools": list})
        if shape:
            return bad + [shape]
        if not isinstance(self.spec.get("skill"), str) or not self.spec["skill"].strip():
            bad.append("skill is empty; write in Markdown how the agent must do its task")
        elif len(self.spec["skill"]) > 20000:
            bad.append("skill may have at most 20000 characters")
        if not self.answer:
            bad.append("answer is empty; list the values the agent must give, each with a type")
        bad += rule_problems("input", self.inputs) + rule_problems("answer", self.answer)
        if any(
            isinstance(rule, dict) and rule.get("type") == ValueType.IMAGE for rule in self.answer.values()
        ):
            bad.append("an agent cannot answer with an image")
        if self.spec.get("max_turns") is not None and not is_whole(self.spec["max_turns"], 1, 100):
            bad.append("max_turns must be a whole number from 1 to 100")
        if self.spec.get("model") is not None and not isinstance(self.spec["model"], str):
            bad.append("model must be the name of a model")
        return bad + self._tool_problems()

    def _tool_problems(self) -> list[str]:
        """What is wrong with the tools, and the tool names that two tools would share."""
        bad = [f"tools: {problem}" for problem in map(self._tool_problem, self.tools) if problem]
        called = [seen for name in self.tools if isinstance(name, str) for seen in tool_names(name)]
        clashes = {name for name in called if called.count(name) > 1 or name in ("answer", "give_up")}
        for name in sorted(clashes):
            bad.append(
                f"tools: two tools would both be called {name}, or it is the name of answer or give_up; leave one out"
            )
        return bad

    def _tool_problem(self, name: Any) -> str:
        """What is wrong with one tool of the agent, or "" when it is right."""
        if not isinstance(name, str):
            return f"{name!r} is not a name"
        if name in roles:
            return ""
        if "." in name:
            return (
                ""
                if self.book.tool(name)
                else f"there is no role or connected tool {name!r}.{close_to(name, roles)}"
            )
        if name in step_module.steps:
            return f"{name} is a step, and an agent can only use roles, connected tools, workflows and agents"
        inner = self.inner_problems(name, is_agent(self.book.spec(name)))
        if not inner:
            return ""
        return inner[0] if inner[0].startswith(("there is no", f"{name} would")) else f"{name}: {inner[0]}"


class Workflow(Entry):
    """Nodes joined by routes, with inputs and outputs."""

    word = "workflow"
    keys = workflow_keys

    def __init__(
        self, spec: Spec, book: "Book | None" = None, above: tuple[str, ...] = (), memo: Memo | None = None
    ) -> None:
        super().__init__(spec, book, above, memo)
        self.nodes: dict[str, Spec] = self.spec.get("nodes") or {}
        self.outputs: Names = self.spec.get("outputs") or {}
        self.sound: dict[str, Spec] = {}

    # ---- as a flow ----

    def restores(self, inputs: Names) -> list[str]:
        return restored(self.spec, inputs)

    def walk(self, run: Run, inputs: Names) -> Names:
        from .compile import walk

        return walk(self, cast("Job", run), inputs)

    def node(self, name: str) -> Node:
        """The node name as a Run runs it, with its target found and its expressions compiled."""
        typed = node_spec(name, self.nodes[name])
        target: Any = typed.target
        if typed.kind in (NodeKind.WORKFLOW, NodeKind.AGENT, NodeKind.GROUP):
            target = self.inner(typed)
        ports = self.ports(self.nodes[name]) if typed.kind in (NodeKind.TOOL, NodeKind.AGENT) else None
        return Node(
            name,
            typed.kind,
            target,
            compiled(source_of(typed.given)),
            typed.collect,
            compiled(to_python(typed.each)) if typed.each is not None else None,
            typed.alias,
            ports,
        )

    # ---- what it holds ----

    def inner(self, typed: NodeSpec) -> Entry:
        """The workflow, agent or group that a node runs."""
        if typed.kind is NodeKind.GROUP:
            return Group(self, typed.name)
        if typed.kind is NodeKind.AGENT:
            return self.agent_of(self.nodes[typed.name])
        return self.child(typed.target)

    def children(self) -> dict[str, Entry]:
        found: dict[str, Entry] = {}
        for name, node in self.nodes.items():
            if NodeKind.WORKFLOW in node:
                found[node[NodeKind.WORKFLOW]] = self.child(node[NodeKind.WORKFLOW])
            if NodeKind.AGENT in node:
                agent = node[NodeKind.AGENT]
                found[f"{agent}+{node[SKILL]}" if SKILL in node else agent] = self.agent_of(node)
            if NodeKind.GROUP in node:
                found[f"{self.name}.{name}"] = Group(self, name)
        return found

    def agent_of(self, node: Spec) -> "Agent":
        """The agent of an agent node, given the node's skill if it names one."""
        agent = cast(Agent, self.child(node[NodeKind.AGENT], True))
        return agent.taking(cast(Agent, self.child(node[SKILL], True))) if SKILL in node else agent

    def own_roles(self, reading: bool) -> set[str]:
        kinds = (NodeKind.READ,) if reading else (NodeKind.ACT, NodeKind.READ)
        used = {node[kind] for node in self.nodes.values() for kind in kinds if kind in node}
        return used | set(self.spec.get("restore") or [])

    def roles(self, reading: bool = False, inputs: Names | None = None) -> set[str]:
        if inputs is None:
            return super().roles(reading)
        near = reachable(self.spec, inputs)
        part = Workflow(
            {
                **self.spec,
                "nodes": {n: v for n, v in self.nodes.items() if n in near},
                "restore": restored(self.spec, inputs),
            },
            self.book,
            self.above[:-1],
            self.memo,
        )
        return part.own_roles(reading) | {
            role for one in part.children().values() for role in one.roles(reading)
        }

    def leaves(self) -> set[str]:
        """The roles that the act nodes set and that restore does not put back."""
        used = {
            node[NodeKind.ACT]
            for node in self.nodes.values()
            if NodeKind.ACT in node and roles[node[NodeKind.ACT]].can_read
        }
        for one in self.children().values():
            used |= one.leaves()
        return used - set(self.spec.get("restore") or [])

    def own_tools(self) -> set[str]:
        return {node[NodeKind.TOOL] for node in self.nodes.values() if NodeKind.TOOL in node}

    def wired_defaults(self) -> dict[str, Any]:
        """Defaults for inputs that have none but go whole, as {inputs.x}, into a node input that has one."""
        found: dict[str, Any] = {}
        if not isinstance(self.nodes, dict) or not isinstance(self.inputs, dict):
            return found
        for node in self.nodes.values():
            given = node.get("with") if isinstance(node, dict) else None
            if not isinstance(given, dict):
                continue
            try:
                takes = self.ports(node)[0]
            except (KeyError, TypeError, ValueError, StopIteration):
                continue
            for key, value in given.items():
                name = value[len("{inputs.") : -1] if isinstance(value, str) else ""
                rule = self.inputs.get(name)
                if (
                    value == f"{{inputs.{name}}}"
                    and isinstance(rule, dict)
                    and "default" not in rule
                    and "default" in takes.get(key, {})
                ):
                    found.setdefault(name, takes[key]["default"])
        return found

    def ports(self, node: Spec) -> tuple[Rules, Rules]:
        """The rules of what a node takes and what it gives."""
        kind = next(kind for kind in NodeKind if kind in node)
        target = node[kind]
        known = survey_ports(kind, target, node.get("with") or {})
        if known:
            return known
        if kind is NodeKind.ACT:
            return roles[target].sets, roles[target].outputs(False)
        if kind is NodeKind.READ:
            return {}, roles[target].outputs(True)
        if kind is NodeKind.STEP:
            return step_module.steps[target].inputs, step_module.steps[target].outputs
        if kind is NodeKind.TOOL:
            return tool_inputs(self.book.tool(target)), tool_outputs
        if kind is NodeKind.AGENT:
            agent = self.agent_of(node)
            return agent.inputs, agent.answer
        inner = self.child(target) if kind is NodeKind.WORKFLOW else Group(self, self._name_of(node))
        return inner.inputs, {name: {"type": ValueType.ANY} for name in inner.outputs}

    def _name_of(self, node: Spec) -> str:
        return next(name for name, one in self.nodes.items() if one is node)

    # ---- checks ----

    def _problems(self) -> list[str]:
        bad = self._head_problems()
        shape = self._shape_problem(
            {"inputs": dict, "nodes": dict, "edges": list, "outputs": dict, "restore": list}
        )
        if shape:
            return bad + [shape]
        if not self.nodes:
            return bad + ["nodes is empty"]
        if len(self.nodes) > 60:
            bad.append("a workflow may have at most 60 nodes")
        bad += self._input_problems()
        self.sound, node_problems = self._node_problems()
        bad += node_problems + self._restore_problems() + edge_problems(self.spec)
        try:
            links = arrows(routes(self.spec))
        except Exception:
            return bad
        for name, node in self.sound.items():
            bad += self._given_problems(name, node, links)
        bad += self._condition_problems(links) + self._output_problems(links)
        return list(dict.fromkeys(bad))

    def _input_problems(self) -> list[str]:
        return rule_problems("input", self.inputs)

    def _restore_problems(self) -> list[str]:
        """The roles in restore that cannot be both read and set."""
        able = [role.name for role in roles.values() if role.can_act and role.can_read]
        return [
            f"restore: {role!r} is not a role that can be read and set; use {', '.join(able)}"
            for role in self.spec.get("restore") or []
            if role not in able
        ]

    def _condition_problems(self, links: list[Link]) -> list[str]:
        """What is wrong with the names that the edge conditions and switches read."""
        bad = []
        for one in routes(self.spec):
            if isinstance(one, (Branch, Switch)):
                where = (
                    f"the repeat of {one.source}"
                    if isinstance(one, Branch) and one.repeat
                    else f"the edge from {one.source}"
                )
                bad += self._reference_problems(where, one.label, one.source, links, after=True)
        return bad

    def _output_problems(self, links: list[Link]) -> list[str]:
        """What is wrong with the outputs of the workflow."""
        bad = []
        for name, value in self.outputs.items():
            texts = list(expressions_in(value))
            if not texts:
                bad.append(f'output {name} must be an expression such as "{{node.output}}"')
            for text in texts:
                bad += self._reference_problems(f"output {name}", text, END, links)
        return bad

    def _node_problems(self) -> tuple[dict[str, Spec], list[str]]:
        """The nodes whose target is right, and the problems of the others."""
        bad, sound = [], {}
        for name, node in self.nodes.items():
            if not name_rule.match(name) or name in taken:
                bad.append(
                    f"node name {name!r} is not allowed; use lowercase letters, digits and underscores, "
                    f"and none of {', '.join(sorted(taken))}"
                )
            if not isinstance(node, dict):
                bad.append(f"node {name} must be an object")
                continue
            allowed = {*node_kinds, "with", "collect", "map", "as", "repeat"} | (
                {SKILL} if NodeKind.AGENT in node else set()
            )
            extra = sorted(set(node) - allowed)
            if extra:
                bad.append(
                    f"node {name} has unknown keys {', '.join(extra)}; it has one of {kind_words}, "
                    f"then with, collect, map, as and repeat, and an agent node may name a {SKILL}"
                )
            kinds = [kind for kind in node_kinds if kind in node]
            if len(kinds) != 1:
                bad.append(f"node {name} needs exactly one of {kind_words}")
                continue
            problem = (
                self._target_problem(name, kinds[0], node[kinds[0]])
                or self._skill_problem(node)
                or self._map_problem(name, node)
            )
            if problem:
                bad.append(f"node {name}: {problem}")
            else:
                sound[name] = node
        return sound, bad

    def _map_problem(self, name: str, node: Spec) -> str:
        """What is wrong with the map and as of a node, or ""."""
        if "map" not in node:
            return "as names the item of a map; add map" if "as" in node else ""
        if not is_expression(node["map"]):
            return 'map must be an expression that gives a list, such as "{grid.points}"'
        alias = node.get("as", "item")
        if not isinstance(alias, str) or not name_rule.match(alias) or alias in taken or alias in self.nodes:
            return f"as must be a new name for the item, not {alias!r}"
        if node.get("collect"):
            return "a node that maps gives all already; leave out collect"
        return ""

    def _skill_problem(self, node: Spec) -> str:
        """What is wrong with the skill that an agent node names, or "" when it is right."""
        if SKILL not in node or NodeKind.AGENT not in node:
            return ""
        if node[SKILL] == node[NodeKind.AGENT]:
            return f"skill {node[SKILL]} is the node's own agent; leave skill out"
        inner = self.inner_problems(node[SKILL], True) or self.agent_of(node).problems()
        return f"skill {node[SKILL]}: {inner[0]}" if inner else ""

    def _target_problem(self, name: str, kind: NodeKind, target: Any) -> str:
        """What is wrong with the role, step, tool, agent, workflow or group that a node names."""
        if kind in (NodeKind.ACT, NodeKind.READ):
            return self._role_problem(kind, target)
        if kind is NodeKind.STEP:
            steps = step_module.steps
            return (
                ""
                if target in steps
                else f"there is no step {target!r}.{close_to(target, steps)} Steps: {', '.join(steps)}"
            )
        if kind is NodeKind.TOOL:
            if not self.book.tool(target):
                return f"there is no connected tool {target!r}; find its whole name, server.tool, with find_nodes"
            return ""
        if kind is NodeKind.GROUP:
            if not isinstance(target, dict):
                return "group must be an object with nodes, edges and outputs, like a workflow"
            inner = Group(self, name).problems()
            return f"group: {inner[0]}" if inner else ""
        inner = self.inner_problems(target, kind is NodeKind.AGENT)
        return inner[0] if inner else ""

    def _role_problem(self, kind: NodeKind, target: Any) -> str:
        """What is wrong with the role of an act or read node, or "" when it is right."""
        if target not in roles:
            return f"there is no role {target!r}.{close_to(target, roles)} Roles: {', '.join(roles)}"
        able = {NodeKind.ACT: roles[target].can_act, NodeKind.READ: roles[target].can_read}
        if not able[kind]:
            other = NodeKind.READ if kind is NodeKind.ACT else NodeKind.ACT
            return f"the role {target} cannot be used with {kind}; use {other}"
        return ""

    def _given_problems(self, name: str, node: Spec, links: list[Link]) -> list[str]:
        """What is wrong with the inputs that a node is given in with, and with the list it maps over."""
        takes, _ = self.ports(node)
        given = node.get("with") or {}
        if not isinstance(given, dict):
            return [f"node {name}: with must be an object"]
        target = next(node[kind] for kind in node_kinds if kind in node)
        shown = target if isinstance(target, str) else name
        bad = [
            f"node {name}: {shown} has no input {key!r}.{close_to(key, takes)} It takes {', '.join(takes) or 'nothing'}"
            for key in sorted(set(given) - set(takes))
        ]
        for key, rule in takes.items():
            if key not in given or (given[key] is None and "default" not in rule):
                if "default" not in rule:
                    about = f"{rule.get('type', 'any')} {rule.get('unit', '')}: {rule.get('doc', '')}"
                    bad.append(f"node {name}: {shown} needs {key} ({about})")
            else:
                bad += self._value_problems(f"node {name} {key}", given[key], rule)
        local = {node.get("as", "item")} if "map" in node else set()
        for text in expressions_in(given):
            bad += self._reference_problems(f"node {name}", text, name, links, local=local)
        if "map" in node:
            bad += self._reference_problems(f"node {name} map", node["map"][1:-1], name, links)
        return bad

    def _value_problems(self, where: str, value: Any, rule: Rule) -> list[str]:
        """What is wrong with one value in with: a fixed value, or one that holds expressions."""
        unit = rule.get("unit", "")
        if not list(expressions_in(value)):
            bad = self._unbraced_problems(where, value, unit)
            try:
                check_value(where, value, rule)
            except ValueError as problem:
                bad.append(str(problem))
            return bad
        bad = self._type_problems(where, value, rule)
        if isinstance(value, (list, dict)):
            bad += self._unbraced_problems(where, value, unit)
        if isinstance(value, list) and len(value) < rule.get("min_items", 0):
            bad.append(f"{where} holds {len(value)} items; it needs {rule['min_items']} or more")
        return bad

    def _unbraced_problems(self, where: str, value: Any, unit: str = "") -> list[str]:
        """A text that names a node's output, such as "stage.z_m + 1e-6", stays text: only braces make it a value.
        Items of a list and fields of an object are read the same way. In a list with a unit, a number written as
        text, such as "0", is text too."""
        if isinstance(value, list):
            return [
                bad
                for i, one in enumerate(value)
                for bad in self._unbraced_problems(f"{where}[{i}]", one, unit)
            ]
        if isinstance(value, dict):
            return [
                bad for key, one in value.items() for bad in self._unbraced_problems(f"{where}.{key}", one)
            ]
        if not isinstance(value, str) or is_expression(value):
            return []
        if "{" in value:
            whole = value.replace("{", "").replace("}", "")
            return [f"{where} is the text {value!r}; only a whole value in braces is computed: {{{whole}}}"]
        if unit and re.fullmatch(r"\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?\s*", value):
            return [f"{where} is the text {value!r}; write the number without quotes"]
        named = [found for found in re.findall(r"\b([a-z_][a-z0-9_]*)\.[a-z_]", value) if found in self.nodes]
        if not named and "inputs." not in value:
            return []
        return [f"{where} is the text {value!r}; to compute it, put it in braces: {{{value}}}"]

    def _type_problems(self, where: str, value: Any, rule: Rule) -> list[str]:
        """What a run would refuse: value is one whole output or input, as "{node.output}", whose type the rule does
        not take, or a unit that is not the rule's. Only the types check_value enforces are compared, and a number may
        still be a whole number."""
        source = self._source_rule(value[1:-1]) if is_expression(value) else {}
        given, wanted = source.get("type"), rule.get("type")
        known = {*types, "image"}
        if given is None or given == wanted or given not in known or wanted not in known:
            return unit_problems(where, value, source, rule)
        if {given, wanted} <= {ValueType.NUMBER, ValueType.INTEGER}:
            return unit_problems(where, value, source, rule)
        article = "an" if str(given)[0] in "aeiou" else "a"
        return [f"{where} must be {wanted}, but {value} gives {article} {given}"]

    def _source_rule(self, text: str) -> Rule:
        """The rule of the node output or workflow input that the expression text is exactly, or {}."""
        try:
            tree = parse(text)
        except ValueError:
            return {}
        if isinstance(tree, ast.Name) and tree.id in self.sound and not self.sound[tree.id].get("collect"):
            return {"type": ValueType.OBJECT}
        if not (isinstance(tree, ast.Attribute) and isinstance(tree.value, ast.Name)):
            return {}
        owner, field = tree.value.id, tree.attr
        if owner == "inputs":
            rule = self.inputs.get(field)
        elif owner in self.sound and "map" not in self.sound[owner]:
            rule = self.ports(self.sound[owner])[1].get(field)
        else:
            rule = None
        return rule if isinstance(rule, dict) else {}

    def _reference_problems(
        self,
        where: str,
        text: str,
        at: str,
        links: list[Link],
        after: bool = False,
        local: frozenset[str] | set[str] = frozenset(),
    ) -> list[str]:
        """What is wrong with the names that an expression reads.

        at is the node that solves the expression, and after says that it does so once that node has run."""
        try:
            found = references(text)
            to_python(text)
        except ValueError as problem:
            return [f"{where}: {problem}"]
        bad = []
        made = routes(self.spec)
        for name, attributes, inside_first in found:
            first = attributes[0] if attributes else None
            if name in local:
                continue
            if name == "inputs":
                if first and first not in self.inputs:
                    known = ", ".join(self.inputs) or "none"
                    bad.append(f"there is no input {first!r}.{close_to(first, self.inputs)} Inputs: {known}")
            elif name == "visits":
                if first and first not in self.nodes:
                    bad.append(f"visits.{first} does not name a node")
            elif name not in self.nodes:
                bad.append(f"{name!r} in {text!r} is not a node or inputs.{close_to(name, self.nodes)}")
            elif name in self.sound:
                bad += self._read_problems(name, first)
                early = at in reach(START, made, without=name) or (name == at and not after)
                if early and not inside_first:
                    bad.append(self._early_read(name, first, at, made))
        return [f"{where}: {problem}" for problem in bad]

    @staticmethod
    def _early_read(name: str, output: str | None, at: str, made: list[Route]) -> str:
        """The fix for a read of a node that may not have run: the order when it never runs first, else first()."""
        if at not in reach(name, made) and name in reach(at, made):
            return (
                f"{name} runs after {at}, so it has no output yet. Give the run order as edges, from start to end, "
                f'with {name} before {at}, such as ["{name}", "{at}"]. The order of nodes can be lost on the way '
                "to the server; edges keep it"
            )
        read = f"{name}.{output}" if output else name
        return f"{name} may not have run yet; use first({read}, another value)"

    def _read_problems(self, name: str, output: str | None) -> list[str]:
        """The problem when node name has no such output."""
        node = self.nodes[name]
        if "map" in node:
            offered = ["all", "count"]
        else:
            offered = [*self.ports(node)[1], "used", *(["all"] if node.get("collect") else [])]
        if not output or output in offered:
            return []
        hint = (
            ' Add "collect": true to that node to use .all.' if output == "all" else close_to(output, offered)
        )
        return [f"node {name} has no output {output!r}.{hint} It gives {', '.join(offered) or 'nothing'}"]

    def mermaid(self) -> str:
        """The workflow as a Mermaid flowchart."""
        from .mermaid import mermaid

        return mermaid(self)


class Group(Workflow):
    """The nodes of a group node: a workflow written inside another, that sees only what its with gives it."""

    word = "group"
    keys = group_keys

    def __init__(self, owner: Workflow, name: str) -> None:
        body = owner.nodes[name][NodeKind.GROUP]
        given = owner.nodes[name].get("with") or {}
        spec = (
            {"inputs": {key: {"type": ValueType.ANY} for key in given}, **body}
            if isinstance(body, dict)
            else {}
        )
        super().__init__({**spec, "name": f"{owner.name}.{name}"}, owner.book, owner.above, owner.memo)
        self.spec, self.label = spec, name

    def _head_problems(self) -> list[str]:
        bad = [
            f"unknown key {key!r}; a group has {', '.join(sorted(self.keys))}"
            for key in sorted(set(self.spec) - self.keys)
        ]
        limit = self.spec.get("max_seconds")
        if limit is not None and not (is_number(limit) and 0 < limit <= 86400):
            bad.append("max_seconds must be a number from 0 to 86400")
        return bad

    def _input_problems(self) -> list[str]:
        return (
            []
            if "inputs" not in self.spec or all(r.get("type") == ValueType.ANY for r in self.inputs.values())
            else super()._input_problems()
        )


class Job(Run):
    """A run through LangGraph, which can also hold agents, tools of other servers and survey scans."""

    def __init__(
        self,
        scope: Any,
        max_seconds: float,
        on_event: Callable[[TraceEntry], None] | None = None,
        model: Any = None,
        remember: Remember | None = None,
        run_id: str = "",
    ) -> None:
        super().__init__(scope, max_seconds, (Survey(),))
        self.on_event, self.model, self.remember, self.run_id = on_event, model, remember, run_id
        self.ordered: dict[tuple, Any] = {}

    def report(self, entry: TraceEntry) -> None:
        """Write a trace entry to the event log and send it to on_event."""
        event_log.write(Event.NODE, **{key: value for key, value in entry.items() if key != "gave"})
        if self.on_event:
            self.on_event(entry)

    def call(self, node: Node, args: Names) -> Names:
        """Run one node. A tool node calls its connected server."""
        if node.kind is NodeKind.TOOL:
            return self.scope.use(node.target, args, self.left())
        return super().call(node, args)


def why_not(one: Entry, scope: Any, model: Any = None, inputs: Names | None = None) -> str:
    """Why this scope cannot run an entry with these inputs (by default, its defaults), or "" when it can."""
    inputs = one.defaults() if inputs is None else inputs
    missing = sorted(one.roles(inputs=inputs) - set(scope.available()))
    if missing:
        return f"this microscope cannot run {one.name}; it has nothing for {', '.join(missing)}"
    blind = sorted(one.roles(reading=True, inputs=inputs) & set(scope.unreadable))
    if blind:
        return f"this microscope cannot run {one.name}; it can set but not read {', '.join(blind)}"
    absent = sorted(one.outside() - set(scope.tools()))
    if absent:
        return f"{one.name} needs {', '.join(absent)}, and no connected server has it"
    if one.agents() and not model:
        return f"{one.name} uses the agents {', '.join(one.agents())}, and no model is set; give agent.model in the config"
    return ""


def run(
    workflow: Entry,
    scope: Any,
    inputs: Names | None = None,
    max_seconds: float | None = None,
    on_event: Callable[[TraceEntry], None] | None = None,
    run_id: str | None = None,
    model: Any = None,
    remember: Remember | None = None,
) -> RunRecord:
    """Run workflow on scope. remember, when given, hears how each agent in it ended."""
    workflow.check()
    inputs = workflow.check_inputs(inputs)
    problem = why_not(workflow, scope, model, inputs)
    if problem:
        raise ScopeError(problem)
    run_id = run_id or uuid.uuid4().hex[:12]
    scope = scope_for_workflow(scope, workflow)
    if type(scope) is DirectScope and any(one.name == "find_particles" for one in workflow.tree()):
        imaging = ImagingScope(scope.m)
        imaging.stop_flag, imaging.lock, imaging.calls = scope.stop_flag, scope.lock, scope.calls
        imaging.address = scope.address
        scope = imaging
    job = Job(scope, float(max_seconds or workflow.max_seconds or 600), on_event, model, remember, run_id)
    with event_log.during(run_id=run_id) as used:
        record = run_record(job, workflow, inputs, workflow.outside(), run_id, hash=workflow.hash())
        event_log.write(Event.RUN, **{key: record[key] for key in logged}, address=scope.address, **used)
    return record
