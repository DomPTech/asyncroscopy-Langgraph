"""Workflows as plain Python: the code generator and the tree shaker behind the exported skills.

generate() writes one function per workflow and group. Its control flow is written out: straight runs of nodes are
straight lines of code, forks are their branches one after the other, and only a workflow that loops or chooses gets a
`while here != END` loop over its blocks. Nodes run through the same core.runtime.Run as on the server, and every
expression is the same Python that the server compiles (core.expressions.to_python), so both run alike.

shake() copies from the core modules only the definitions that the generated code needs, and what those need in turn.
"""

import ast
import hashlib
import json
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from pprint import pformat
from typing import Any

from ..core.expressions import evaluate, source_of, to_python
from ..core.roles import NodeKind
from ..core.runtime import END, START
from ..graph.graph import Agent, Entry, Workflow
from ..graph.ir import Branch, Fork, Go, Join, Program, Route, Switch, arrows, program, reach, restored

CORE = Path(__file__).parents[1] / "core"


def identifier(name: str) -> str:
    """The Python name of the function of a workflow or group."""
    return "wf_" + name.replace(".", "__")


class Probe(dict):
    """Inputs that note whether an expression looked at them."""

    looked = False

    def __contains__(self, key: object) -> bool:
        Probe.looked = True
        return False


def input_free(one: Route) -> bool:
    """Whether a route goes the same way whatever the inputs."""
    if not isinstance(one, (Branch, Switch)):
        return True
    Probe.looked = False
    try:
        evaluate(one.label, {"inputs": Probe()})
    except Exception:
        pass
    return not Probe.looked


def place(name: str) -> str:
    """A node name as source; the end is END."""
    return "END" if name == END else repr(name)


def literal(value: Any) -> str:
    """value as Python source, laid out to be read."""
    return pformat(json.loads(json.dumps(value)), width=100, sort_dicts=False)


def flows_in(workflow: Entry) -> list[Workflow]:
    """The workflow and every workflow and group it runs, once each, callees first. Agents and tools cannot be exported."""
    found: dict[str, Workflow] = {}

    def visit(one: Entry) -> None:
        if isinstance(one, Agent):
            raise ValueError(f"{workflow.name} uses the agent {one.name}; a skill file runs without a model")
        if one.own_tools():
            raise ValueError(
                f"{workflow.name} uses the tools {', '.join(sorted(one.own_tools()))}; a skill file can only use AutoScript"
            )
        for inner in one.children().values():
            visit(inner)
        found.setdefault(one.name, one)  # type: ignore[arg-type]

    visit(workflow)
    return list(found.values())


@dataclass
class Writer:
    """Writes the function of one workflow."""

    workflow: Workflow
    lines: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.program: Program = program({**self.workflow.spec, "name": self.workflow.name})
        self.links = arrows(self.program.routes)

    def node(self, name: str) -> str:
        """The Node of a node, as source."""
        typed = self.program.nodes[name]
        target = repr(str(typed.target))
        if typed.kind is NodeKind.GROUP:
            target = identifier(f"{self.workflow.name}.{name}")
        elif typed.kind is NodeKind.WORKFLOW:
            target = identifier(typed.target)
        parts = [repr(name), f"NodeKind.{typed.kind.name}", target]
        if typed.given:
            parts.append(f"lambda n: {source_of(typed.given)}")
        if typed.collect:
            parts.append("collect=True")
        if typed.each is not None:
            parts.append(f"each=lambda n: {to_python(typed.each)}")
            if typed.alias != "item":
                parts.append(f"alias={typed.alias!r}")
        return f"Node({', '.join(parts)})"

    def incoming(self, name: str) -> list[str]:
        return [a for a, b in self.links if b == name]

    def chain(self, first: str, pad: str, jumps: list[str]) -> None:
        """The code of the block that starts at first: nodes until the run must choose where to go."""
        here = first
        while True:
            self.lines.append(f"{pad}rt.run(n, {self.node(here)})")
            one = self.program.leaving(here)
            if isinstance(one, Fork):
                for branch in one.to:
                    self.lines.append(f"{pad}rt.run(n, {self.node(branch)})")
                join = self.program.leaving(one.to[0])
                assert isinstance(join, Join)
                after = join.to
                if after != END and set(self.incoming(after)) <= set(one.to):
                    here = after
                    continue
                self.lines.append(f"{pad}here = {place(after)}")
                jumps.append(after)
                return
            if isinstance(one, Go) and one.limit is None:
                if one.to != END and self.incoming(one.to) == [here]:
                    here = one.to
                    continue
                self.lines.append(f"{pad}here = {place(one.to)}")
                jumps.append(one.to)
                return
            self.lines.append(f"{pad}here = {self.choice(one)}")
            jumps += list(one.targets)
            return

    def choice(self, one: Route) -> str:
        """The source of where a choosing route leads."""
        source = one.sources[0]
        if isinstance(one, Branch):
            picked = f"{place(one.to)} if {to_python(one.when, True)} else {place(one.otherwise)}"
        elif isinstance(one, Switch):
            picked = f"choose({to_python(one.on)}, {one.cases!r}, {one.default!r})"
        else:
            picked = place(one.targets[0])
        return f"rt.go(n, {picked}, {source!r}, {one.limit})" if one.limit else picked

    def restore(self) -> list[str]:
        """The roles to put back. They may not depend on the inputs: every way the inputs could choose must agree."""
        spec, made = self.workflow.spec, self.program.routes
        open_ = [i for i, one in enumerate(made) if not input_free(one)]
        if len(open_) > 6:
            raise ValueError(f"{self.workflow.name}: too many routes depend on the inputs to export")
        found = set()
        for choice in product(*(made[i].targets for i in open_)):
            forced = list(made)
            for i, to in zip(open_, choice):
                forced[i] = Go(made[i].sources[0], to)
            near = reach(START, forced) - {START, END}
            found.add(tuple(restored({**spec, "nodes": spec["nodes"]}, {}, near)))
        if len(found) != 1:
            raise ValueError(
                f"{self.workflow.name}: which settings to put back depends on the inputs, which a skill file cannot do"
            )
        return list(found.pop())

    def write(self) -> str:
        spec, name = self.workflow.spec, self.workflow.name
        outputs = tuple(self.workflow.outputs)
        head = [
            f"@flow({name!r}, {literal(self.workflow.inputs)}, {outputs!r}"
            + (f", restore={self.restore()!r}" if spec.get("restore") else "")
            + (f", max_seconds={spec['max_seconds']!r}" if spec.get("max_seconds") else "")
            + ")",
            f"def {identifier(name)}(rt: Run, inputs: Names) -> Names:",
            f"    {(spec.get('description') or name)!r}",
            f"    n = rt.names(inputs, {tuple(self.workflow.nodes)!r})",
        ]
        start = self.program.leaving(START)
        assert isinstance(start, Go)
        blocks: dict[str, list[str]] = {}
        todo, order = [start.to], []
        while todo:
            first = todo.pop(0)
            if first in blocks or first == END:
                continue
            self.lines, jumps = [], []
            self.chain(first, "", jumps)
            blocks[first], order = self.lines, [*order, first]
            todo += jumps
        if len(order) == 1 and blocks[order[0]][-1] == "here = END":
            body = ["    " + line for line in blocks[order[0]][:-1]]
        else:
            body = [f"    here = {start.to!r}", "    while here != END:"]
            for i, first in enumerate(order):
                body.append(f"        {'if' if i == 0 else 'elif'} here == {first!r}:")
                body += ["            " + line for line in blocks[first]]
        result = (
            "{"
            + ", ".join(f"{key!r}: {source_of(value)}" for key, value in self.workflow.outputs.items())
            + "}"
        )
        return "\n".join([*head, *body, f"    return {result}"])


def generate(workflow: Entry) -> tuple[str, list[str]]:
    """The source of every flow of workflow, callees first, and their names."""
    flows = flows_in(workflow)
    return "\n\n\n".join(Writer(one).write() for one in flows), [one.name for one in flows]


# ---- the tree shaker ----


@dataclass
class Unit:
    """A top-level statement of a core module, or one method of a class in it: what it binds, reads and names."""

    text: str
    binds: set[str]
    reads: set[str]
    attributes: set[str] = field(default_factory=set)
    imports: str = ""
    side_effect: bool = False
    lines: tuple[int, int] = (0, 0)
    methods: list["Unit"] = field(default_factory=list)


def names_in(node: ast.AST) -> tuple[set[str], set[str]]:
    """The names a piece of code reads, and the attributes and texts it names, which may call a method."""
    found = list(ast.walk(node))
    read = {one.id for one in found if isinstance(one, ast.Name) and isinstance(one.ctx, ast.Load)}
    named = {one.attr for one in found if isinstance(one, ast.Attribute)}
    named |= {one.value for one in found if isinstance(one, ast.Constant) and isinstance(one.value, str)}
    return read, named


def span(node: ast.stmt) -> tuple[int, int]:
    """The lines of a statement, with its decorators."""
    return min(
        [node.lineno, *(one.lineno for one in getattr(node, "decorator_list", []))]
    ), node.end_lineno or 0


def statements(module: str) -> tuple[list[Unit], dict[str, str], str, list[str]]:
    """The statements of a core module, the names it takes from its siblings, its hash and its lines."""
    text = (CORE / f"{module}.py").read_text(encoding="utf-8")
    tree, lines = ast.parse(text), text.splitlines()
    found, siblings = [], {}
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ImportFrom) and node.level:
            siblings.update({alias.name: node.module for alias in node.names})
            continue
        if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            binds = {(alias.asname or alias.name).split(".")[0] for alias in node.names}
            found.append(Unit("", binds, set(), imports=ast.unparse(node)))
            continue
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            binds = {node.name}
        else:
            targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
            binds = {
                one.id
                for target in targets
                if target
                for one in ast.walk(target)
                if isinstance(one, ast.Name)
            }
        methods = []
        shell: list[ast.AST] = [node]
        if isinstance(node, ast.ClassDef):
            for part in node.body:
                if isinstance(part, ast.FunctionDef) and not part.name.startswith("__"):
                    read, named = names_in(part)
                    methods.append(Unit("", {part.name}, read, named, lines=span(part)))
            dropped = {
                id(one)
                for one in node.body
                if isinstance(one, ast.FunctionDef) and not one.name.startswith("__")
            }
            shell = [*node.bases, *node.decorator_list, *(one for one in node.body if id(one) not in dropped)]
        read, named = set(), set()
        for part in shell:
            got = names_in(part)
            read, named = read | got[0], named | got[1]
        first, last = span(node)
        found.append(
            Unit(
                "\n".join(lines[first - 1 : last]),
                binds,
                read - binds,
                named,
                side_effect=not binds,
                lines=(first, last),
                methods=methods,
            )  # fmt: skip
        )
    return found, siblings, hashlib.sha256(text.encode()).hexdigest(), lines


def trimmed(unit: Unit, lines: list[str], kept: set[str]) -> str:
    """The source of a class without the methods that nothing calls."""
    drop = {n for one in unit.methods if not one.binds & kept for n in range(one.lines[0], one.lines[1] + 1)}
    if not drop:
        return unit.text
    out: list[str] = []
    for number in range(unit.lines[0], unit.lines[1] + 1):
        if number in drop or (not lines[number - 1].strip() and out and not out[-1].strip()):
            continue
        out.append(lines[number - 1])
    return "\n".join(out).rstrip()


def shake(
    modules: tuple[str, ...], seeds: set[str], named: set[str]
) -> tuple[list[str], list[str], dict[str, str]]:
    """The import lines and the code from modules that seeds need, and the hash of each module used.

    seeds are the names that the generated code reads, and named the attributes and texts it names. A class keeps only
    the methods that some kept code may call by name."""
    parsed = {module: statements(module) for module in modules}

    def resolve(module: str, name: str) -> tuple[str, int] | None:
        found, siblings, _, _ = parsed[module]
        for index, one in enumerate(found):
            if name in one.binds:
                return module, index
        if name in siblings and siblings[name] in parsed:
            return resolve(siblings[name], name)
        return None

    keep: set[tuple[str, int]] = set()
    methods: set[tuple[str, int, str]] = set()
    todo = [
        where for name in seeds if (where := next(filter(None, (resolve(m, name) for m in modules)), None))
    ]
    attributes = set(named)
    changed = True
    while changed:
        changed = False
        while todo:
            where = todo.pop()
            if where in keep:
                continue
            keep.add(where)
            changed = True
            module, index = where
            unit = parsed[module][0][index]
            attributes |= unit.attributes
            todo += [found for name in unit.reads if (found := resolve(module, name))]
        for module, index in list(keep):
            for method in parsed[module][0][index].methods:
                name = next(iter(method.binds))
                if name in attributes and (module, index, name) not in methods:
                    methods.add((module, index, name))
                    attributes |= method.attributes
                    todo += [found for read in method.reads if (found := resolve(module, read))]
                    changed = True
        for module, (found, _, _, _) in parsed.items():
            for i, one in enumerate(found):
                if (
                    one.side_effect
                    and (module, i) not in keep
                    and any(resolve(module, n) in keep for n in one.reads)
                ):
                    todo.append((module, i))
                    changed = True
    imports, code, hashes = [], [], {}
    defined: dict[str, str] = {}
    for module, (found, _, digest, lines) in parsed.items():
        taken = [(i, one) for i, one in enumerate(found) if (module, i) in keep]
        texts = [
            trimmed(one, lines, {name for m, j, name in methods if (m, j) == (module, i)})
            for i, one in taken
            if one.text
        ]
        for _, one in taken:
            for name in one.binds if one.text else ():
                if defined.setdefault(name, module) != module:
                    raise ValueError(f"{module}.py and {defined[name]}.py both define {name}")
        if not texts:
            continue
        hashes[f"workflow_server/{module}.py"] = digest
        imports += [one.imports for _, one in taken if one.imports and one.imports not in imports]
        code.append(f"# ---- from workflow_server/{module}.py ----\n\n" + "\n\n\n".join(texts))
    return imports, code, hashes


def reads(text: str) -> set[str]:
    """Every name that some code reads."""
    return {one.id for one in ast.walk(ast.parse(text)) if isinstance(one, ast.Name)}


def named(text: str) -> set[str]:
    """Every attribute and text that some code names."""
    return names_in(ast.parse(text))[1]


def step_seeds(workflows: list[Workflow]) -> set[str]:
    """The functions of the steps that the workflows use: they are only named by text."""
    from ..core.steps import steps

    return {
        steps[node["step"]].work.__name__
        for one in workflows
        for node in one.nodes.values()
        if "step" in node
    }
