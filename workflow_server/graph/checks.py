"""Checks on the parts of a workflow that need no library: its input rules and its routes.

Each check returns problems in plain words, which a model can read and fix.
"""

import difflib
import json
import re
from typing import Any, Iterable

from ..core.roles import Rule, Rules, ValueType, check_value, types
from ..core.runtime import END, START
from .ir import Fork, Go, Join, Route, Spec, arrows, reach, route, routes

name_rule = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
input_types = (*types, ValueType.IMAGE)
edge_keys = {"from", "to", "when", "otherwise", "max_visits", "switch", "cases", "default"}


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


def edge_problems(spec: Spec) -> list[str]:
    """What is wrong with the edges. Each stage needs the stage before it to be right, so the first that fails ends it."""
    edges = spec.get("edges") or []
    nodes = spec.get("nodes") or {}
    bad = [problem for edge in edges for problem in shape_problems(edge)]
    if bad:
        return bad
    made = routes(spec)
    bad = place_problems(arrows(made), nodes)
    if bad:
        return bad
    return (
        leaving_problems(made, nodes)
        + fork_problems(made, nodes)
        + reach_problems(made, nodes)
        + loop_problems(made)
        + repeat_problems(spec, edges)
    )


def shape_problems(edge: Any) -> list[str]:
    """What is wrong with the shape of one edge: a pair, or an object with known keys."""
    shown = json.dumps(edge)
    if not isinstance(edge, dict):
        if isinstance(edge, list) and len(edge) == 2 and all(isinstance(one, str) for one in edge):
            return []
        return [f"edge {shown} must be [from, to] or an object with from, to, when, otherwise and max_visits"]
    bad = (
        [f"edge {shown} has unknown keys {', '.join(sorted(set(edge) - edge_keys))}"]
        if set(edge) - edge_keys
        else []
    )
    begin, to = edge.get("from"), edge.get("to")
    if "switch" in edge:
        cases = edge.get("cases")
        if not isinstance(edge["switch"], str) or not isinstance(begin, str):
            bad.append(f"edge {shown}: a switch leaves one node and its switch is an expression")
        if not isinstance(cases, dict) or not cases or not all(isinstance(v, str) for v in cases.values()):
            bad.append(f'edge {shown}: cases must map each value to a node, such as {{"high": "b"}}')
        if {"to", "when", "otherwise"} & set(edge):
            bad.append(f"edge {shown}: a switch has cases and default instead of to, when and otherwise")
        return bad
    if {"cases", "default"} & set(edge):
        bad.append(f"edge {shown}: cases and default belong to a switch")
    if isinstance(begin, list) or isinstance(to, list):
        if not ((many(begin) and isinstance(to, str)) or (isinstance(begin, str) and many(to))):
            bad.append(
                f"edge {shown}: a fork goes from one node to a list of nodes, a join from a list to one node"
            )
        if {"when", "otherwise", "max_visits"} & set(edge):
            bad.append(f"edge {shown}: a fork or a join cannot have when, otherwise or max_visits")
        return bad
    if not isinstance(begin, str) or not isinstance(to, str):
        bad.append(f"edge {shown} needs from and to")
    if ("when" in edge) != ("otherwise" in edge):
        bad.append(f"edge {shown} needs both when and otherwise, or neither")
    if "when" in edge and not isinstance(edge["when"], str):
        bad.append(f"edge {shown}: when must be an expression")
    return bad


def many(value: Any) -> bool:
    """Whether value is a list of two or more names."""
    return isinstance(value, list) and len(value) >= 2 and all(isinstance(v, str) for v in value)


def place_problems(links: list[tuple[str, str]], nodes: dict[str, Spec]) -> list[str]:
    """The arrows that name an unknown node, or that go into start or out of end."""
    bad, known = [], {START, END, *nodes}
    for begin, end in links:
        for place in (begin, end):
            if place not in known:
                bad.append(f"an edge names {place!r}, which is not a node.{close_to(place, known)}")
        if begin == END or end == START:
            bad.append(f"the edge from {begin} to {end} goes the wrong way")
    return bad


def leaving_problems(made: list[Route], nodes: dict[str, Spec]) -> list[str]:
    """The nodes with more than one edge out, and a start without exactly one plain edge out."""
    bad = []
    for name in nodes:
        leaving = sum(name in one.sources for one in made)
        if leaving > 1:
            bad.append(
                f"node {name} has {leaving} edges leaving it; give it one edge: with when and otherwise or a "
                "switch if it must choose, or a list in to if the next nodes all run"
            )
    if sum(one.sources == (START,) for one in made) != 1 or any(
        START in one.sources and len(one.targets) != 1 for one in made
    ):
        bad.append("exactly one edge must leave start, and it can have no condition")
    return bad


def fork_problems(made: list[Route], nodes: dict[str, Spec]) -> list[str]:
    """A fork's branches are single nodes that all go to one join, which lists exactly them."""
    bad = []
    joins = {frozenset(one.sources): one for one in made if isinstance(one, Join)}
    forks = {frozenset(one.targets) for one in made if isinstance(one, Fork)}
    for one in made:
        if isinstance(one, Fork):
            if frozenset(one.targets) not in joins:
                bad.append(
                    f'the fork from {one.source} needs a join: {{"from": {json.dumps(list(one.targets))}, "to": ...}}'
                )
            for target in one.targets:
                entering = [link for link in arrows(made) if link[1] == target]
                if len(entering) != 1:
                    bad.append(f"node {target} is a branch of a fork, so only the fork may lead to it")
                if (nodes.get(target) or {}).get("map") is not None:
                    bad.append(f"node {target} is a branch of a fork and cannot map; put it in a group")
        if isinstance(one, Join) and frozenset(one.sources) not in forks:
            bad.append(f"the join into {one.to} must list exactly the nodes of one fork")
    return bad


def reach_problems(made: list[Route], nodes: dict[str, Spec]) -> list[str]:
    """The nodes that start cannot reach, and the nodes that cannot get to end."""
    bad = []
    from_start = reach(START, made)
    to_end = reach(END, [route([b, a]) for a, b in arrows(made)])
    for name in nodes:
        if name not in from_start:
            bad.append(
                f"node {name} is never reached from start; add an edge to it, "
                f'or remove it with a patch that has "{name}": null in nodes'
            )
        elif name not in to_end:
            bad.append(f"node {name} never gets to end")
    return bad


def loop_problems(made: list[Route]) -> list[str]:
    """Every loop must go through an edge with max_visits, so that each run ends."""
    bad, unlimited = [], []
    for one in made:
        if one.limit is None:
            unlimited += one.links()
        elif not is_whole(one.limit, 1, 1000):
            bad.append(f"max_visits on the edge from {one.sources[0]} must be a whole number from 1 to 1000")
    for begin, end in unlimited:
        if begin in reach(end, [route([a, b]) for a, b in unlimited]):
            bad.append(
                f"the loop through {begin} and {end} has no limit; put max_visits on its conditional edge"
            )
            break
    return bad


def repeat_problems(spec: Spec, edges: list) -> list[str]:
    """A repeating node leaves by one plain edge or by the listed order, which its repeat turns into a loop."""
    bad = []
    for name, node in (spec.get("nodes") or {}).items():
        repeat = node.get("repeat") if isinstance(node, dict) else None
        if repeat is None:
            continue
        if (
            not isinstance(repeat, dict)
            or not isinstance(repeat.get("until"), str)
            or set(repeat) != {"until", "max"}
        ):
            bad.append(f'node {name}: repeat must be {{"until": "an expression", "max": a whole number}}')
        elif not is_whole(repeat["max"], 1, 1000):
            bad.append(f"node {name}: repeat max must be a whole number from 1 to 1000")
        leaving = [one for one in map(route, edges) if name in one.sources]
        if any(not isinstance(one, Go) or one.limit is not None for one in leaving):
            bad.append(f"node {name} repeats, so the only edge leaving it can be a plain [from, to]")
    return bad
