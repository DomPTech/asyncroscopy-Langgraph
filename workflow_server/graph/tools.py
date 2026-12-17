"""The cards of the tools that connected MCP servers offer, with their inputs as our rules."""

from fnmatch import fnmatchcase
from typing import Any, Iterable

from ..core.roles import Rule, Rules, ValueType

kinds = {
    "string": ValueType.STRING,
    "integer": ValueType.INTEGER,
    "number": ValueType.NUMBER,
    "boolean": ValueType.BOOLEAN,
    "array": ValueType.LIST,
    "object": ValueType.OBJECT,
}
hidden = {"endpoint_info", "take_turn", "give_turn"}
tool_outputs: Rules = {
    "value": {
        "type": ValueType.ANY,
        "unit": "",
        "doc": "what the tool returned; use .value.name for one field of an object",
    },
    "images": {
        "type": ValueType.LIST,
        "unit": "",
        "doc": "the pictures the tool returned, in display colours and not raw counts",
    },
}
Card = dict[str, Any]


def rule(schema: dict[str, Any], needed: bool) -> Rule:
    """The JSON schema of one tool input as our rule. An input that is not needed gets a default of None."""
    options = [one for one in schema.get("anyOf") or [] if one.get("type") != "null"]
    shape = {**schema, **options[0]} if len(options) == 1 else schema
    made = {
        "type": kinds.get(shape.get("type"), ValueType.ANY)
        if isinstance(shape.get("type"), str)
        else ValueType.ANY,
        "unit": "",
        "doc": str(schema.get("description", ""))[:300],
    }
    for ours, theirs in (("min", "minimum"), ("max", "maximum"), ("choices", "enum")):
        if shape.get(theirs) is not None:
            made[ours] = shape[theirs]
    if not needed:
        made["default"] = None
        if schema.get("default") is not None:
            made["doc"] = f"{made['doc']} Usually {schema['default']}.".strip()
    return made


def tool_inputs(card: Card) -> Rules:
    """The inputs of a tool card as our rules."""
    schema = card["inputs"]
    needed = set(schema.get("required") or [])
    return {
        name: rule(one if isinstance(one, dict) else {}, name in needed)
        for name, one in (schema.get("properties") or {}).items()
    }


def cards(
    server: str, offered: dict[str, Any], declared: dict[str, str] | None = None, exclude: Iterable[str] = ()
) -> dict[str, Card]:
    """The cards of the tools that a server offers, by server.tool. Hidden and excluded tools are left out."""
    return {
        f"{server}.{name}": {
            "name": f"{server}.{name}",
            "server": server,
            "tool": name,
            "description": (tool.description or "").strip(),
            "inputs": tool.input_schema or {},
            "role": (declared or {}).get(name, ""),
        }
        for name, tool in offered.items()
        if name not in hidden and not any(fnmatchcase(name, pattern) for pattern in exclude)
    }
