"""The cards that find_nodes shows: one for each workflow, agent, role, step and tool, with its inputs and outputs."""

import json
from functools import cache
from typing import Any

from ..core.roles import Role, Rule, Rules, TextEnum, ValueType, roles
from ..core.steps import steps
from ..graph.graph import entry, is_agent
from ..graph.tools import Card, tool_inputs
from .library import Author, Library, Row
from .search import Item

Reply = dict[str, Any]
Here = dict[str, Any] | None


class FoundKind(TextEnum):
    """The kinds of item that find_nodes finds."""

    WORKFLOW = "workflow"
    AGENT = "agent"
    ROLE = "role"
    STEP = "step"
    TOOL = "tool"


def say(problem: BaseException) -> str:
    """The message of an error, or its type name when it has none."""
    return str(problem.args[0]) if problem.args else type(problem).__name__


def describe(rule: Rule) -> str:
    """A rule in one line: type, unit, range, default and what it is for."""
    text = " ".join(part for part in (rule.get("type", ValueType.ANY), rule.get("unit", "")) if part)
    if rule.get("min") is not None or rule.get("max") is not None:
        text += f", {rule.get('min', '')} to {rule.get('max', '')}"
    if rule.get("choices"):
        text += f", one of {', '.join(map(str, rule['choices']))}"
    if "default" in rule:
        text += ", optional" if rule["default"] in (None, "") else f", default {rule['default']}"
    return text + (f": {rule['doc']}" if rule.get("doc") else "")


def ports(rules: Rules) -> dict[str, str]:
    """Each rule in one line, by name."""
    return {name: describe(rule) for name, rule in rules.items()}


@cache
def wired() -> frozenset[str]:
    """The names of what acts and steps give.

    An input with one of these names takes the output of another node. So a card asks for it even when it has
    a default, as line_counts does for offset_ev."""
    acts = {name for role in roles.values() if role.can_act for name in role.outputs(False)}
    return frozenset(acts | {name for step in steps.values() for name in step.outputs})


def node_to_copy(kind: str, name: str, takes: Rules, short: bool) -> Reply:
    """The node an author copies into a workflow, with the values it must be given.

    With short, each value shows as <type unit>. Without it, each value shows its whole rule. The other values
    have defaults and are left out."""
    must = {key: rule for key, rule in takes.items() if "default" not in rule or key in wired()}
    shown = {
        key: "<" + " ".join(filter(None, (rule.get("type"), rule.get("unit")))) + ">"
        if short
        else describe(rule)
        for key, rule in must.items()
    }
    return {kind: name, "with": shown} if shown else {kind: name}


def optional(takes: Rules, short: bool) -> list[str] | dict[str, str]:
    """The inputs that have a default and are not left out of the node: names when short, else rules."""
    left = {key: describe(rule) for key, rule in takes.items() if "default" in rule and key not in wired()}
    return list(left) if short else left


def gives(rules: Rules, short: bool) -> list[str] | dict[str, str]:
    """The outputs: names when short, else rules."""
    return list(rules) if short else ports(rules)


def role_card(role: Role, short: bool = False) -> Reply:
    """The card of a role: its act node, its read node, or both."""
    card: Reply = {"role": role.name, "does": role.doc}
    if role.can_act:
        card["node"] = node_to_copy("act", role.name, role.sets, short)
        card["optional"] = optional(role.sets, short)
        card["gives"] = gives(role.outputs(False), short)
    if role.can_read:
        card["read_node"] = {"read": role.name}
        card["read_gives"] = gives(role.outputs(True), short)
    return filled(card)


def filled(card: Reply) -> Reply:
    """The card without its empty fields."""
    return {key: value for key, value in card.items() if value not in ([], {})}


def step_card(name: str, short: bool = False) -> Reply:
    """The card of a step."""
    step = steps[name]
    return filled(
        {
            "step": name,
            "does": step.doc,
            "node": node_to_copy("step", name, step.inputs, short),
            "optional": optional(step.inputs, short),
            "gives": gives(step.outputs, short),
        }
    )


def tool_card(card: Card, connected: set[str] | None, short: bool = False) -> Reply:
    """The card of a connected tool, and whether its server is connected now."""
    takes = tool_inputs(card)
    shown = {
        "tool": card["name"],
        "does": card["description"][:600],
        "node": node_to_copy("tool", card["name"], takes, short),
        "optional": optional(takes, short),
        "gives": gives(
            {
                "value": {"doc": "what the tool returns"},
                "images": {"doc": "the pictures it returns, drawn for the eye"},
            },
            short,
        ),
    }
    if card["role"]:
        shown["same_as_role"] = card["role"]
    if connected is not None and card["name"] not in connected:
        shown["can_run"] = False
        shown["note"] = f"the server {card['server']} is not connected now"
    return filled(shown)


def tests(library: Library, name: str) -> str:
    """How the runs of the newest version went, in one line."""
    record = library.record(name)
    if not record["runs"]:
        return "this version has not run yet"
    took = f", about {record['mean_seconds']} s" if record["mean_seconds"] is not None else ""
    return (
        "; ".join(
            f"{one['finished']} of {one['runs']} runs finished on {bench}"
            + (f", {one['checked']} checked by a person" if one["checked"] else "")
            for bench, one in sorted(record["benches"].items())
        )
        + took
    )


def proven(library: Library, name: str) -> str:
    """How a workflow was proven, or that it is a draft that no judge has passed."""
    proof = library.proof(name)
    if not proof:
        return "no: a draft, not yet passed cleanly on every seed of a task"
    return (
        f"as the skill for {proof['task']}: {proof['found']}"
        if proof["via"] == name
        else f"inside {proof['via']}, proven for {proof['task']}"
    )


endings = ("answered", "failed", "gave_up", "stopped")


def history(found: dict[str, Any]) -> str:
    """The timeline of a .md skill in one line: how its latest runs ended, and the last failure."""
    ended = [
        (next((part for part in line[2:].split(" | ") if part in endings), ""), line)
        for line in found["timeline"]
    ]
    if not ended:
        return "no runs yet"
    answered = sum(status == "answered" for status, _ in ended)
    text = f"answered {answered} of the latest {len(ended)} runs ({found['runs']} in all)"
    failed = [line for status, line in ended if status not in ("answered", "")]
    return text + (f"; last failure: {failed[-1][2:300]}" if failed else "")


def needed_servers(needs: set[str], outside: set[str]) -> list[str]:
    """The servers a workflow needs connected: "microscope" for its roles, and the server of each tool node."""
    return sorted({tool.split(".", 1)[0] for tool in outside} | ({"microscope"} if needs else set()))


def tested(library: Library, name: str) -> str:
    """In one line: how this version was proven, and how its runs went on each twin or microscope."""
    proof = proven(library, name) if library.proof(name) else ""
    ran = tests(library, name)
    if not proof:
        return f"a draft: {ran}"
    return proof if ran.startswith("this version has not run") else f"{proof}; {ran}"


def entry_card(library: Library, row: Row, here: Here) -> Reply:
    """The short card of a workflow or agent that find_nodes gives.

    It says what the entry does, the names it takes and gives, whether it can run here and how it was tested.
    view_workflow gives the units, defaults and nodes."""
    spec = row["spec"]
    card = {
        "name": row["name"],
        "summary": spec["description"],
        "inputs": list(spec.get("inputs") or {}),
        "outputs": spec.get("answer") or list(spec.get("outputs") or {}),
        "can_run": None,
    }
    if row["author"] != Author.SHIPPED:
        card["written_by"] = row["author"]
    try:
        one = entry(spec, library)
        needs, outside, agents = one.roles(), one.outside(), one.agents()
        card["tested"] = tested(library, row["name"])
    except (KeyError, ValueError) as problem:
        card.update(can_run=False, tested=say(problem))
        return card
    card["servers"] = needed_servers(needs, outside)
    if agents:
        card["agents"] = agents
    if here:
        card.update(can_run_here(needs, outside, agents, here))
    found = library.history(row["name"])
    if found:
        card["history"] = history(found)
    return card


def can_run_here(needs: set[str], outside: set[str], agents: list[str], here: dict[str, Any]) -> Reply:
    """Whether the connected servers have what a workflow needs, and what is missing."""
    missing = sorted(needs - set(here["roles"])) + sorted(outside - set(here["tools"]))
    found = {"can_run": not missing and (not agents or here["model"])}
    if missing:
        found["missing_roles"] = missing
    if agents and not here["model"]:
        found["missing_model"] = "no agent model is set in the config"
    if "acquire.scan" in needs and here.get("scan_size"):
        size = here["scan_size"]
        found["scans_at"] = f"{size} x {size} px on this microscope, whatever size is given"
    return found


def show_item(library: Library, item: Item, here: Here, short: bool = False) -> Reply:
    """The card of one found item.

    With short, a role, step or tool card gives the names of what it takes and gives, and the type and unit of
    what its node must be given. The rules come when the author asks for the node by its exact name."""
    if item["kind"] in (FoundKind.WORKFLOW, FoundKind.AGENT):
        return entry_card(library, item["row"], here)
    if item["kind"] == FoundKind.ROLE:
        return {
            **role_card(roles[item["name"]], short),
            **({"can_run": item["name"] in here["roles"]} if here else {}),
        }
    if item["kind"] == FoundKind.STEP:
        return step_card(item["name"], short)
    return tool_card(item["card"], here["tools"] if here else None, short)


def items(library: Library) -> list[Item]:
    """Everything that find_nodes searches. about and body are the text that is searched."""
    return [
        *(workflow_item(row, library.history(row["name"])) for row in library.all()),
        *(port_item(FoundKind.ROLE, name, role.doc, role.sets, role.gives) for name, role in roles.items()),
        *(
            port_item(FoundKind.STEP, name, step.doc, step.inputs, step.outputs)
            for name, step in steps.items()
        ),
        *(tool_item(name, card) for name, card in library.tools().items()),
    ]


def workflow_item(row: Row, found: dict[str, Any] | None = None) -> Item:
    """A workflow or agent to search. A .md skill is also found by the words of its latest runs."""
    spec, agent = row["spec"], is_agent(row["spec"])
    body = spec.get("skill", "") + "\n" + row["guide"] if agent else row["guide"]
    if found:
        body += "\n" + "\n".join(found["timeline"])
    return {
        "kind": FoundKind.AGENT if agent else FoundKind.WORKFLOW,
        "name": row["name"],
        "about": spec["description"],
        "body": body,
        "row": row,
    }


def port_item(kind: FoundKind, name: str, doc: str, takes: Rules, gives: Rules) -> Item:
    """A role or step to search, by its doc and its inputs and outputs."""
    return {"kind": kind, "name": name, "about": doc, "body": json.dumps({**ports(takes), **ports(gives)})}


def tool_item(name: str, card: Card) -> Item:
    """A connected tool to search, by its description, its role and its input names."""
    return {
        "kind": FoundKind.TOOL,
        "name": name,
        "about": card["description"][:1500],
        "body": f"{card['role']} {' '.join(card['inputs'].get('properties') or {})}",
        "card": card,
    }
