"""The expressions in a workflow, such as "{shot.image}" or "{focus.defocus_m * 2}".

An expression is checked once and translated to a Python expression over `n`, the names a node can read, which calls
the small helpers below for every step that needs a check (a missing output, a huge power, text arithmetic). The server
compiles that Python; an exported skill file contains it as source. Both therefore run the same code.
"""

import ast
import builtins
import math
from functools import lru_cache
from typing import Any, Callable, Iterator

Names = dict[str, Any]

functions = ("abs", "min", "max", "len", "round", "sum", "int", "float", "str")
math_functions = ("sqrt", "sin", "cos", "log", "hypot", "radians", "degrees", "isfinite")
constants = {"pi": math.pi, "true": True, "false": False, "none": None}
plain_operators = (ast.Add, ast.Sub, ast.Div, ast.FloorDiv)
signs = (ast.USub, ast.UAdd, ast.Not)
comparisons = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq, ast.In, ast.NotIn, ast.Is, ast.IsNot)


class NotReady(KeyError):
    """The expression needs the output of a node that has not run yet."""

    def __str__(self) -> str:
        return self.args[0]


# ---- the helpers that translated expressions call; exported skills copy the ones they use ----


def ref(n: Names, name: str) -> Any:
    """The outputs of the node name, an input set, the visits, or a constant such as pi."""
    if name in n:
        return n[name]
    if name.lower() in constants:
        return constants[name.lower()]
    raise NotReady(f"{name} has no output yet")


def at(value: Any, key: Any, label: str) -> Any:
    """value[key] for a node's outputs. The key "all" is only there after a second visit, so it can be not ready.
    On a list of outputs, such as node.all, a key gives that key of every item."""
    if isinstance(value, dict) and key in value:
        return value[key]
    if isinstance(value, list) and value and all(isinstance(one, dict) and key in one for one in value):
        return [one[key] for one in value]
    if value is not None and not isinstance(value, dict):
        raise ValueError(f"{label}: {type(value).__name__} has no {key!r}")
    if isinstance(value, dict) and key != "all":
        raise ValueError(f"{label}: there is no {key!r}; there is {', '.join(map(str, value)) or 'nothing'}")
    raise NotReady(f"{label} is not there yet")


def look(n: Names, path: str) -> Any:
    """A dotted read such as shot.image or inputs.size."""
    parts = path.split(".")
    value = ref(n, parts[0])
    for end in range(1, len(parts)):
        value = at(value, parts[end], ".".join(parts[: end + 1]))
    return value


def item(value: Any, key: Any, label: str, written: bool) -> Any:
    """One item of a list, an array or a dict. A missing item, or a computed negative index, is not ready yet."""
    if hasattr(value, "ndim") and not isinstance(key, int):
        raise ValueError(f"{label}: an array takes one whole number as index")
    if isinstance(value, dict):
        return at(value, key, label)
    if isinstance(key, int) and key < 0 and not written:
        raise NotReady(f"{label} is not there yet: the index came out as {key}")
    try:
        return value[key]
    except IndexError as problem:
        raise NotReady(f"{label} is not there yet") from problem
    except TypeError as problem:
        raise ValueError(f"{label}: {problem}") from problem


def mul(a: Any, b: Any) -> Any:
    """a * b for numbers only."""
    if isinstance(a, (str, list, tuple)) or isinstance(b, (str, list, tuple)):
        raise ValueError("an expression can only multiply numbers")
    return a * b


def mod(a: Any, b: Any) -> Any:
    """a % b, which may not format text."""
    if isinstance(a, str):
        raise ValueError("an expression cannot format text")
    return a % b


def power(a: float, b: float) -> float:
    """a to the power b, refused when the result could be huge."""
    if abs(b) > 16 or abs(a) > 1e100:
        raise ValueError("the power in this expression is too large")
    return a**b


def first(*options: Callable[[], Any], said: str) -> Any:
    """The first option that is ready."""
    for option in options:
        try:
            return option()
        except NotReady:
            continue
    raise NotReady(f"{said}: none of these is there yet")


helpers: dict[str, Any] = {
    **{name: globals()[name] for name in ("ref", "at", "look", "item", "mul", "mod", "power", "first")},
    **{name: getattr(builtins, name) for name in (*functions, "bool")},
    "math": math,
}


# ---- reading and translating ----


def is_expression(value: Any) -> bool:
    """Whether value is text in braces, such as "{shot.image}"."""
    return isinstance(value, str) and len(value) > 2 and value.startswith("{") and value.endswith("}")


def parse(text: str) -> ast.expr:
    """The syntax tree of the text of an expression."""
    if len(text) > 1000:
        raise ValueError("an expression may have at most 1000 characters")
    try:
        return ast.parse(text.strip(), mode="eval").body
    except SyntaxError as problem:
        raise ValueError(f"cannot read the expression {text!r}: {problem.msg}") from problem


def refuse(node: ast.AST) -> ValueError:
    """The error for a part of an expression that is not allowed."""
    return ValueError(f"an expression cannot use {ast.unparse(node)!r}")


def call(name: str, *args: ast.expr, **keywords: ast.expr) -> ast.Call:
    """The syntax of a call to a helper."""
    return ast.Call(ast.Name(name, ast.Load()), list(args), [ast.keyword(k, v) for k, v in keywords.items()])


def text(value: Any) -> ast.Constant:
    return ast.Constant(value)


def dotted(node: ast.AST) -> str | None:
    """ "a.b.c" for a chain of names and attributes, else None."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = dotted(node.value)
        return f"{head}.{node.attr}" if head else None
    return None


def translate(node: ast.AST, test: bool = False) -> ast.expr:
    """The Python syntax that computes node, over the names n, with the checks of the helpers.

    In a test, where only the truth of the value counts, a comparison needs no bool() around it."""
    match node:
        case ast.Constant(value=value) if value is None or isinstance(value, (int, float, str)):
            return ast.Constant(value)
        case ast.Name(id=name):
            return call("ref", ast.Name("n", ast.Load()), text(name))
        case ast.Attribute(value=inner, attr=attr):
            path = dotted(node)
            if path:
                return call("look", ast.Name("n", ast.Load()), text(path))
            return call("at", translate(inner), text(attr), text(ast.unparse(node)))
        case ast.Subscript(value=inner, slice=ast.Slice(lower=low, upper=high, step=step)):
            if step is not None:
                raise ValueError(f"{ast.unparse(node)}: a slice cannot have a step")
            ends = [translate(end) if end is not None else ast.Constant(None) for end in (low, high)]
            return ast.Subscript(translate(inner), ast.Slice(*ends), ast.Load())
        case ast.Subscript(value=inner, slice=key):
            written = isinstance(key.operand if isinstance(key, ast.UnaryOp) else key, ast.Constant)
            return call("item", translate(inner), translate(key), text(ast.unparse(node)), text(written))
        case ast.BinOp(left=left, op=op, right=right):
            helper = {ast.Pow: "power", ast.Mult: "mul", ast.Mod: "mod"}.get(type(op))
            if helper:
                return call(helper, translate(left), translate(right))
            if not isinstance(op, plain_operators):
                raise refuse(node)
            return ast.BinOp(translate(left), op, translate(right))
        case ast.UnaryOp(op=op, operand=operand) if isinstance(op, signs):
            return ast.UnaryOp(op, translate(operand, isinstance(op, ast.Not)))
        case ast.BoolOp(op=op, values=values):
            return ast.BoolOp(op, [translate(one, test) for one in values])
        case ast.Compare(left=left, ops=ops, comparators=rest) if all(
            isinstance(o, comparisons) for o in ops
        ):
            compared = ast.Compare(translate(left), ops, [translate(one) for one in rest])
            return compared if test else call("bool", compared)
        case ast.IfExp(test=condition, body=body, orelse=orelse):
            return ast.IfExp(translate(condition, True), translate(body), translate(orelse))
        case ast.List(elts=parts) | ast.Tuple(elts=parts):
            return ast.List([translate(one) for one in parts], ast.Load())
        case ast.Dict(keys=keys, values=values) if has_text_keys(node):
            return ast.Dict([ast.Constant(k.value) for k in keys], [translate(v) for v in values])
        case ast.Call(func=ast.Name(id="first"), args=args, keywords=[]):
            thunks = [ast.Lambda(no_arguments(), translate(one)) for one in args]
            return call("first", *thunks, said=text(ast.unparse(node)))
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
            if name not in functions and name not in math_functions:
                raise ValueError(
                    f"an expression cannot call {name}; it can call first, {', '.join((*functions, *math_functions))}"
                )
            func: ast.expr = ast.Name(name, ast.Load())
            if name in math_functions:
                func = ast.Attribute(ast.Name("math", ast.Load()), name, ast.Load())
            return ast.Call(func, [translate(one) for one in args], [])
    raise refuse(node)


def no_arguments() -> ast.arguments:
    return ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[])


@lru_cache(maxsize=4096)
def to_python(text_: str, test: bool = False) -> str:
    """The Python source of an expression, without braces, over the names n. A test is used only for its truth."""
    return ast.unparse(translate(parse(text_), test))


def source_of(value: Any) -> str:
    """Python source that builds value with every expression in it, at any depth, computed."""
    if is_expression(value):
        return to_python(value[1:-1])
    if isinstance(value, dict):
        return "{" + ", ".join(f"{str(k)!r}: {source_of(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(source_of(v) for v in value) + "]"
    if isinstance(value, float) and not math.isfinite(value):
        return f"float({str(value)!r})"
    return repr(value)


@lru_cache(maxsize=4096)
def compiled(source: str) -> Callable[[Names], Any]:
    """The function of n that source, made by to_python or source_of, computes."""
    return eval(compile(f"lambda n: {source}", "<expression>", "eval"), {"__builtins__": {}, **helpers})


def evaluate(text_: str, names: Names) -> Any:
    """The value of the text of an expression, without its braces."""
    return compiled(to_python(text_))(names)


def fill(value: Any, names: Names) -> Any:
    """value with every expression in it, at any depth, replaced by its result."""
    return compiled(source_of(value))(names)


# ---- what an expression reads, for the checks ----

allowed = (
    ast.Constant, ast.Name, ast.Attribute, ast.Subscript, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
    ast.IfExp, ast.List, ast.Tuple, ast.Dict, ast.Call, ast.Slice,
    ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context,
)  # fmt: skip


def has_text_keys(node: ast.Dict) -> bool:
    """Whether every key of a written dict is text."""
    return all(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in node.keys)


def called_name(node: ast.Call) -> str:
    """The name of the function that a call calls."""
    return node.func.id if isinstance(node.func, ast.Name) else ast.unparse(node.func)


def check_allowed(node: ast.AST) -> None:
    """Refuse a part of an expression that translate would refuse."""
    if not isinstance(node, allowed) or (isinstance(node, ast.Dict) and not has_text_keys(node)):
        raise ValueError(
            f"an expression cannot use {ast.unparse(node)!r}; it can use names, numbers, text, lists, "
            "dicts with text keys, arithmetic, comparisons, and, or, not, x if c else y, and calls"
        )
    if isinstance(node, ast.Call):
        if node.keywords:
            raise ValueError(f"an expression cannot name arguments: {ast.unparse(node)!r}")
        name = called_name(node)
        if name != "first" and name not in functions and name not in math_functions:
            raise ValueError(
                f"an expression cannot call {name}; it can call first, {', '.join((*functions, *math_functions))}"
            )


def references(text_: str) -> list[tuple[str, list[str], bool]]:
    """What an expression reads, found without solving it, to check a workflow before it runs.

    Each entry is a name, the attributes read from it, and whether it is inside first(), where it may be not ready.
    An expression with something that is not allowed raises ValueError."""
    found: list[tuple[str, list[str], bool]] = []

    def walk(node: ast.AST, inside_first: bool) -> None:
        check_allowed(node)
        if isinstance(node, ast.Call):
            for part in node.args:
                walk(part, inside_first or called_name(node) == "first")
            return
        attributes = []
        while isinstance(node, ast.Attribute):
            attributes.insert(0, node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            if node.id.lower() not in constants or attributes:
                found.append((node.id, attributes, inside_first))
        elif attributes:
            walk(node, inside_first)
        else:
            for part in ast.iter_child_nodes(node):
                walk(part, inside_first)

    walk(parse(text_), False)
    return found


def expressions_in(value: Any) -> Iterator[str]:
    """Every expression in value, at any depth, without its braces."""
    if is_expression(value):
        yield value[1:-1]
    elif isinstance(value, dict):
        for part in value.values():
            yield from expressions_in(part)
    elif isinstance(value, (list, tuple)):
        for part in value:
            yield from expressions_in(part)
