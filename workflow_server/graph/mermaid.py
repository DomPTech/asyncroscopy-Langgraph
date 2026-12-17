"""A workflow as a Mermaid flowchart, drawn from left to right.

Each kind of node has its own shape, conditions are written on their edges, forks and joins show as such, a mapped node
says what it maps over, and a group is drawn inside its own box.
"""

from typing import TYPE_CHECKING

from ..core.roles import NodeKind
from ..core.runtime import END, START
from .ir import Branch, Fork, Go, Join, Switch, node_spec, routes

if TYPE_CHECKING:
    from .graph import Workflow

shapes = {
    NodeKind.ACT: ('["', '"]'),
    NodeKind.READ: ('[/"', '"/]'),
    NodeKind.STEP: ('("', '")'),
    NodeKind.TOOL: ('[\\"', '"\\]'),
    NodeKind.AGENT: ('{{"', '"}}'),
    NodeKind.WORKFLOW: ('[["', '"]]'),
}


def quoted(text: str) -> str:
    return str(text).replace('"', "#quot;")


def mermaid(workflow: "Workflow") -> str:
    """The flowchart of workflow."""
    return "\n".join(["flowchart LR", *lines(workflow, "", "    ")])


def lines(workflow: "Workflow", prefix: str, pad: str) -> list[str]:
    """The lines of one workflow; prefix keeps the ids of a group apart from the ids around it."""
    out: list[str] = []
    ident = lambda name: f"{prefix}{name}" if name not in (START, END) else f"{prefix}{name}_"  # noqa: E731
    out += [f'{pad}{ident(START)}(["start"])', f'{pad}{ident(END)}(["end"])']
    for name, raw in workflow.nodes.items():
        typed = node_spec(name, raw)
        about = f"{typed.kind} {typed.target}" if isinstance(typed.target, str) else str(typed.kind)
        if typed.each is not None:
            about += f"<br/>for each {typed.alias} in {typed.each}"
        if typed.kind is NodeKind.GROUP:
            from .graph import Group

            out.append(f'{pad}subgraph {ident(name)} ["{quoted(name)}"]')
            out += lines(Group(workflow, name), f"{ident(name)}__", pad + "    ")
            out.append(f"{pad}end")
            continue
        left, right = shapes[typed.kind]
        out.append(f"{pad}{ident(name)}{left}{quoted(name)}<br/><small>{quoted(about)}</small>{right}")
    for one in routes(workflow.spec):
        if isinstance(one, Go):
            limit = f"|max {one.limit}|" if one.limit else ""
            out.append(f"{pad}{ident(one.source)} -->{limit} {ident(one.to)}")
        elif isinstance(one, Branch):
            out.append(f'{pad}{ident(one.source)} -->|"{quoted(one.when)}"| {ident(one.to)}')
            out.append(f'{pad}{ident(one.source)} -.->|"otherwise"| {ident(one.otherwise)}')
        elif isinstance(one, Switch):
            for case, to in one.cases.items():
                out.append(f'{pad}{ident(one.source)} -->|"{quoted(one.on)} = {quoted(case)}"| {ident(to)}')
            if one.default:
                out.append(f'{pad}{ident(one.source)} -.->|"otherwise"| {ident(one.default)}')
        elif isinstance(one, Fork):
            out.append(f"{pad}{ident(one.source)} ==> {' & '.join(map(ident, one.to))}")
        elif isinstance(one, Join):
            out.append(f"{pad}{' & '.join(map(ident, one.sources))} ==> {ident(one.to)}")
    return out
