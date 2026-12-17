"""Checks on the parts of a workflow that need no library: its input rules and its edges.

Each check returns problems in plain words, which a model can read and fix.
"""

import difflib
import json
import re
from typing import Any, Iterable, Iterator

from ..core.roles import Rule, Rules, ValueType, check_value, types
from ..core.walk_workflow import END, START, Edge, Spec
from ..core.walk_workflow import edge_routes as routes

Link = tuple[str, str]

name_rule = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
input_types = (*types, ValueType.IMAGE)
edge_keys = {"from", "to", "when", "otherwise", "max_visits"}


def close_to(word: Any, options: Iterable[Any]) -> str:
    """A hint that names up to three options that look like word, or ""."""
    near = difflib.get_close_matches(str(word), [str(o) for o in options], 3, 0.5)
    return f" Did you mean {' or '.join(near)}?" if near else ""


def is_number(value: Any) -> bool:
    """Whether value is an int or a float, and not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_whole(value: Any, low: int, high: int) -> bool:
    """Whether value is an int from low to high, and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def unit_problems(where: str, value: str, given: Rule, wanted: Rule) -> list[str]:
    """The problem when a whole output has a unit that the input does not take.

    An example is metres into beam.place x, which runs from 0 to 1. An output without a unit can be anything,
    so only an output with a unit is compared."""
    has, needs = given.get("unit") or "", wanted.get("unit") or ""
    share = wanted.get("max") is not None and wanted["max"] <= 1 and (wanted.get("min") or 0) >= 0
    if not has or has == needs or not (needs or share):
        return []
    return [
        f"{where} is in {needs or 'shares from 0 to 1'}, but {value} is in {has}; wire an output in {needs or 'shares'}"
    ]


def rule_problems(what: str, rules: Rules) -> list[str]:
    """What is wrong with the rules for the inputs of a workflow, or the answer of an agent."""
    bad = []
    for name, rule in rules.items():
        if not name_rule.match(name):
            bad.append(f"{what} name {name!r} must be lowercase letters, digits and underscores")
        bad += one_rule_problems(f"{what} {name}", rule)
    return bad


def one_rule_problems(label: str, rule: Rule) -> list[str]:
    """What is wrong with one rule: its type, min, max, choices and default."""
    if not isinstance(rule, dict) or rule.get("type") not in input_types:
        return [f"{label} needs a type: {', '.join(input_types)}"]
    low, high = rule.get("min"), rule.get("max")
    if any(end is not None and not is_number(end) for end in (low, high)):
        return [f"{label}: min and max must be numbers"]
    bad = []
    if low is not None and high is not None and low > high:
        bad.append(f"{label}: min is above max")
    if rule.get("choices") is not None and not isinstance(rule["choices"], list):
        return bad + [f"{label}: choices must be a list"]
    if rule.get("default") is not None:
        try:
            check_value(f"{label} default", rule["default"], rule)
        except ValueError as problem:
            bad.append(str(problem))
    return bad


def arrows(edges: list) -> Iterator[Link]:
    """Every arrow that the edges draw. An edge with a condition draws two."""
    for edge in routes(edges):
        yield edge["from"], edge["to"]
        if edge["when"] is not None:
            yield edge["from"], edge["otherwise"]


def reach(begin: str, links: list[Link], without: str | None = None) -> set[str]:
    """The nodes that can be reached from begin along links, without going through one of them."""
    seen, todo = set(), [begin]
    while todo:
        here = todo.pop()
        if here in seen or here == without:
            continue
        seen.add(here)
        todo += [b for a, b in links if a == here]
    return seen


def edge_problems(edges: list, nodes: dict[str, Spec]) -> list[str]:
    """What is wrong with the edges.

    Each stage needs the stage before it to be right, so the first stage that fails ends the check."""
    bad = [problem for edge in edges for problem in shape_problems(edge)]
    if bad:
        return bad
    links = list(arrows(edges))
    bad = place_problems(links, nodes)
    if bad:
        return bad
    return leaving_problems(edges, links, nodes) + reach_problems(links, nodes) + loop_problems(edges)


def shape_problems(edge: Any) -> list[str]:
    """What is wrong with the shape of one edge: a pair, or an object with known keys."""
    shown = json.dumps(edge)
    if not isinstance(edge, dict):
        if isinstance(edge, list) and len(edge) == 2:
            return []
        return [f"edge {shown} must be [from, to] or an object with from, to, when, otherwise and max_visits"]
    bad = []
    extra = sorted(set(edge) - edge_keys)
    if extra:
        bad.append(f"edge {shown} has unknown keys {', '.join(extra)}")
    if ("when" in edge) != ("otherwise" in edge):
        bad.append(f"edge {shown} needs both when and otherwise, or neither")
    if "when" in edge and not isinstance(edge["when"], str):
        bad.append(f"edge {shown}: when must be an expression")
    return bad


def place_problems(links: list[Link], nodes: dict[str, Spec]) -> list[str]:
    """The arrows that name an unknown node, or that go into start or out of end."""
    bad, known = [], {START, END, *nodes}
    for begin, end in links:
        for place in (begin, end):
            if place not in known:
                bad.append(f"an edge names {place!r}, which is not a node.{close_to(place, known)}")
        if begin == END or end == START:
            bad.append(f"the edge from {begin} to {end} goes the wrong way")
    return bad


def leaving_problems(edges: list, links: list[Link], nodes: dict[str, Spec]) -> list[str]:
    """The nodes with more than one edge out, and a start without exactly one edge out."""
    bad = []
    for name in nodes:
        leaving = sum(edge["from"] == name for edge in routes(edges))
        if leaving > 1:
            bad.append(
                f"node {name} has {leaving} edges leaving it; "
                "give it one edge, with when and otherwise if it must choose"
            )
    if sum(begin == START for begin, _ in links) != 1:
        bad.append("exactly one edge must leave start, and it can have no condition")
    return bad


def reach_problems(links: list[Link], nodes: dict[str, Spec]) -> list[str]:
    """The nodes that start cannot reach, and the nodes that cannot get to end."""
    bad = []
    from_start = reach(START, links)
    to_end = reach(END, [(end, begin) for begin, end in links])
    for name in nodes:
        if name not in from_start:
            bad.append(
                f"node {name} is never reached from start; add an edge to it, "
                f'or remove it with a patch that has "{name}": null in nodes'
            )
        elif name not in to_end:
            bad.append(f"node {name} never gets to end")
    return bad


def loop_problems(edges: list) -> list[str]:
    """Every loop must go through an edge with max_visits, so that each run ends."""
    bad, unlimited = [], []
    for edge in routes(edges):
        if edge["max_visits"] is None:
            unlimited += edge_links(edge)
        elif not is_whole(edge["max_visits"], 1, 1000):
            bad.append(f"max_visits on the edge from {edge['from']} must be a whole number from 1 to 1000")
    for begin, end in unlimited:
        if begin in reach(end, unlimited):
            bad.append(
                f"the loop through {begin} and {end} has no limit; put max_visits on its conditional edge"
            )
            break
    return bad


def edge_links(edge: Edge) -> list[Link]:
    """The arrows of one edge: to, and otherwise when the edge has a condition."""
    return [
        (edge["from"], edge[key]) for key in ("to", "otherwise") if key == "to" or edge["when"] is not None
    ]
