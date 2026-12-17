"""Read the spec of a workflow as a language model sends it, and repair the usual slips in its JSON."""

import json
import re
from typing import Any

from ..core.expressions import is_expression, parse
from ..core.walk_workflow import Spec

structured = ("inputs", "nodes", "edges", "outputs", "restore", "answer", "tools")


def expression_end(text: str, start: int) -> int:
    """The index after the } that closes the { at start, or -1 when the braces hold an object rather than one expression."""
    depth, quote, i = 0, "", start
    while i < len(text):
        c = text[i]
        if quote:
            if c == "\\":
                i += 1
            elif c == quote:
                quote = ""
        elif c in "\"'":
            quote = c
        elif c in "{[(":
            depth += 1
        elif c in "}])":
            depth -= 1
            if depth == 0:
                return i + 1
        elif c == ":" and depth == 1:
            return -1
        i += 1
    return -1


def quote_expressions(text: str) -> str:
    """Put quotes round expressions written bare in JSON text, as in [{shot.x_m}, 0]; the format wants "{shot.x_m}"."""
    out, i, inside = [], 0, False
    while i < len(text):
        c = text[i]
        if inside:
            out.append(c)
            if c == "\\":
                out.append(text[i + 1 : i + 2])
                i += 1
            elif c == '"':
                inside = False
        elif c == '"':
            inside = True
            out.append(c)
        elif c == "{" and text[i + 1 :].lstrip()[:1] not in ('"', "}", ""):
            end = expression_end(text, i)
            if end != -1:
                out.append(json.dumps(text[i:end]))
                i = end
                continue
            out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out)


def unpack(value: Any, name: str) -> Any:
    """A value that should be an object or list. A model may send it as JSON text, in a code fence or with bare expressions."""
    if not isinstance(value, str):
        return value
    text = re.sub(r"^```\w*\s*|\s*```$", "", value.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        return json.loads(quote_expressions(text))
    except json.JSONDecodeError as problem:
        near = text[max(0, problem.pos - 30) : problem.pos + 30]
        raise ValueError(
            f"{name} is text that is not valid JSON: {problem.msg} at character {problem.pos}, near {near!r}. Send {name} as one JSON object, with double quotes"
        ) from problem


def brace_check(node: Any) -> Any:
    """A check's ok must be an expression in braces. Put the braces round a bare expression; refuse other text."""
    if not isinstance(node, dict) or node.get("step") != "check" or not isinstance(node.get("with"), dict):
        return node
    ok = node["with"].get("ok")
    if not isinstance(ok, str) or is_expression(ok.strip()):
        return node
    try:
        parse(ok)
    except ValueError as problem:
        raise ValueError(
            f'check ok is the text {ok[:80]!r}, which is not an expression: {problem}. Write it in braces, such as "{{x < 1}}"'
        ) from problem
    return {**node, "with": {**node["with"], "ok": "{" + ok.strip() + "}"}}


def lower_ends(edge: Any) -> Any:
    """An edge with START and END in lowercase, as the format wants."""

    def place(value: Any) -> Any:
        """value in lowercase when it is START or END."""
        return value.lower() if value in ("START", "END") else value

    if isinstance(edge, list):
        return [place(value) for value in edge]
    if isinstance(edge, dict):
        return {
            key: place(value) if key in ("from", "to", "otherwise") else value for key, value in edge.items()
        }
    return edge


dollar = re.compile(r"^\$\{([^{}]+)\}$|^\$([A-Za-z_][\w.\[\]]*)$")


def plain_braces(value: Any) -> Any:
    """The value with "${a.b}" and "$a.b" written as "{a.b}", the template habits of other languages."""
    if isinstance(value, str):
        found = dollar.match(value.strip())
        return "{" + (found.group(1) or found.group(2)) + "}" if found else value
    if isinstance(value, list):
        return [plain_braces(item) for item in value]
    if isinstance(value, dict):
        return {key: plain_braces(item) for key, item in value.items()}
    return value


def read_spec(spec: Any, name: str) -> Spec:
    """The spec as a model sent it, with the slips repaired that have only one meaning. Other slips raise ValueError."""
    spec = unpack(spec, "spec")
    if spec is None:
        spec = {}
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be an object, not {type(spec).__name__}")
    spec = {key: unpack(value, key) if key in structured else value for key, value in spec.items()}
    if isinstance(spec.get("edges"), list):
        spec["edges"] = [lower_ends(edge) for edge in spec["edges"]]
    if isinstance(spec.get("nodes"), dict):
        spec["nodes"] = {
            key: brace_check(
                {**node, "with": plain_braces(node["with"])}
                if isinstance(node, dict) and "with" in node
                else node
            )
            for key, node in spec["nodes"].items()
        }
    if isinstance(spec.get("outputs"), dict):
        spec["outputs"] = plain_braces(spec["outputs"])
    if name and spec.get("name", name) != name:
        raise ValueError(f"name is {name!r} but spec.name is {spec['name']!r}; use the same name in both")
    return spec
