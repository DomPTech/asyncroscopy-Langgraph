import ast
import math
import operator
from typing import Any, Iterator

Names = dict[str, Any]

functions = {"abs": abs, "min": min, "max": max, "len": len, "round": round, "sum": sum, "int": int, "float": float,
             "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "log": math.log, "hypot": math.hypot, "radians": math.radians,
             "degrees": math.degrees, "isfinite": math.isfinite}
constants = {"pi": math.pi, "true": True, "false": False, "none": None}
operators = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos,
             ast.Not: operator.not_, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
             ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
             ast.Is: operator.is_, ast.IsNot: operator.is_not}


class NotReady(KeyError):
    def __str__(self) -> str:
        return self.args[0]


def power(a: float, b: float) -> float:
    if abs(b) > 16 or abs(a) > 1e100:
        raise ValueError("the power in this expression is too large")
    return a ** b


def is_expression(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 2 and value.startswith("{") and value.endswith("}")


def parse(text: str) -> ast.expr:
    if len(text) > 1000:
        raise ValueError("an expression may have at most 1000 characters")
    try:
        return ast.parse(text.strip(), mode="eval").body
    except SyntaxError as problem:
        raise ValueError(f"cannot read the expression {text!r}: {problem.msg}") from problem


def lookup(value: Any, key: Any, label: str) -> Any:
    if isinstance(value, dict) and key in value:
        return value[key]
    if value is not None and not isinstance(value, dict):
        raise ValueError(f"{label}: {type(value).__name__} has no {key!r}")
    if isinstance(value, dict) and key != "all":
        raise ValueError(f"{label}: there is no {key!r}; there is {', '.join(map(str, value)) or 'nothing'}")
    raise NotReady(f"{label} is not there yet")


def solve(node: ast.AST, names: Names) -> Any:
    if isinstance(node, ast.Constant):
        if node.value is None or isinstance(node.value, (int, float, str)):
            return node.value
    elif isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        if node.id.lower() in constants:
            return constants[node.id.lower()]
        raise NotReady(f"{node.id} has no output yet")
    elif isinstance(node, ast.Attribute):
        return lookup(solve(node.value, names), node.attr, ast.unparse(node))
    elif isinstance(node, ast.Subscript):
        value = solve(node.value, names)
        if isinstance(node.slice, ast.Slice):
            if node.slice.step is not None:
                raise ValueError(f"{ast.unparse(node)}: a slice cannot have a step")
            ends = [None if part is None else solve(part, names) for part in (node.slice.lower, node.slice.upper)]
            return value[ends[0]:ends[1]]
        key = solve(node.slice, names)
        if hasattr(value, "ndim") and not isinstance(key, int):
            raise ValueError(f"{ast.unparse(node)}: an array takes one whole number as index")
        written = isinstance(node.slice, ast.Constant) or (isinstance(node.slice, ast.UnaryOp) and isinstance(node.slice.operand, ast.Constant))
        if isinstance(key, int) and key < 0 and not written and not isinstance(value, dict):
            raise NotReady(f"{ast.unparse(node)} is not there yet: the index came out as {key}")
        if isinstance(value, dict):
            return lookup(value, key, ast.unparse(node))
        try:
            return value[key]
        except IndexError as problem:
            raise NotReady(f"{ast.unparse(node)} is not there yet") from problem
        except TypeError as problem:
            raise ValueError(f"{ast.unparse(node)}: {problem}") from problem
    elif isinstance(node, ast.BinOp):
        left, right = solve(node.left, names), solve(node.right, names)
        if isinstance(node.op, ast.Pow):
            return power(left, right)
        if type(node.op) in operators:
            if isinstance(node.op, ast.Mult) and (isinstance(left, (str, list, tuple)) or isinstance(right, (str, list, tuple))):
                raise ValueError("an expression can only multiply numbers")
            if isinstance(node.op, ast.Mod) and isinstance(left, str):
                raise ValueError("an expression cannot format text")
            return operators[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in operators:
        return operators[type(node.op)](solve(node.operand, names))
    elif isinstance(node, ast.BoolOp):
        value = None
        for part in node.values:
            value = solve(part, names)
            if bool(value) != isinstance(node.op, ast.And):
                return value
        return value
    elif isinstance(node, ast.Compare):
        left = solve(node.left, names)
        for op, part in zip(node.ops, node.comparators):
            right = solve(part, names)
            if not operators[type(op)](left, right):
                return False
            left = right
        return True
    elif isinstance(node, ast.IfExp):
        return solve(node.body if solve(node.test, names) else node.orelse, names)
    elif isinstance(node, (ast.List, ast.Tuple)):
        return [solve(part, names) for part in node.elts]
    elif isinstance(node, ast.Dict) and all(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in node.keys):
        return {key.value: solve(part, names) for key, part in zip(node.keys, node.values)}  # type: ignore[union-attr]
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id == "first":
            for part in node.args:
                try:
                    return solve(part, names)
                except NotReady:
                    continue
            raise NotReady(f"{ast.unparse(node)}: none of these is there yet")
        if node.func.id in functions:
            return functions[node.func.id](*[solve(part, names) for part in node.args])
        raise ValueError(f"an expression cannot call {node.func.id}; it can call first, {', '.join(functions)}")
    raise ValueError(f"an expression cannot use {ast.unparse(node)!r}")


def evaluate(text: str, names: Names) -> Any:
    return solve(parse(text), names)


def fill(value: Any, names: Names) -> Any:
    if is_expression(value):
        return evaluate(value[1:-1], names)
    if isinstance(value, dict):
        return {k: fill(v, names) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [fill(v, names) for v in value]
    return value


allowed = (ast.Constant, ast.Name, ast.Attribute, ast.Subscript, ast.Slice, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare,
           ast.IfExp, ast.List, ast.Tuple, ast.Dict, ast.Call, ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context)


def references(text: str) -> list[tuple[str, list[str], bool]]:
    found: list[tuple[str, list[str], bool]] = []

    def walk(node: ast.AST, sheltered: bool) -> None:
        if not isinstance(node, allowed) or isinstance(node, ast.Dict) and not all(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in node.keys):
            raise ValueError(f"an expression cannot use {ast.unparse(node)!r}; it can use names, numbers, text, lists, "
                             "dicts with text keys, arithmetic, comparisons, and, or, not, x if c else y, and calls")
        if isinstance(node, ast.Call):
            if node.keywords:
                raise ValueError(f"an expression cannot name arguments: {ast.unparse(node)!r}")
            called = node.func.id if isinstance(node.func, ast.Name) else ast.unparse(node.func)
            if called != "first" and called not in functions:
                raise ValueError(f"an expression cannot call {called}; it can call first, {', '.join(functions)}")
            for part in node.args:
                walk(part, sheltered or called == "first")
            return
        chain = []
        here = node
        while isinstance(here, ast.Attribute):
            chain.insert(0, here.attr)
            here = here.value
        if isinstance(here, ast.Name):
            if here.id.lower() not in constants or chain:
                found.append((here.id, chain, sheltered))
            return
        for part in ast.iter_child_nodes(here if chain else node):
            walk(part, sheltered)

    walk(parse(text), False)
    return found


def expressions_in(value: Any) -> Iterator[str]:
    if is_expression(value):
        yield value[1:-1]
    elif isinstance(value, dict):
        for part in value.values():
            yield from expressions_in(part)
    elif isinstance(value, (list, tuple)):
        for part in value:
            yield from expressions_in(part)
