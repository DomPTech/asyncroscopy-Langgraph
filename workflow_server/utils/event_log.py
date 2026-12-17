"""The log: one JSON line for each model call, tool call, node and run, in one file a day.

Nothing is written before start, so code that only imports the package leaves no files.
Images are never written, and long values are cut.
"""

import json
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Iterator, Mapping

from ..core.roles import TextEnum
from ..core.scope import plain
from .json_lines import append, read

Facts = dict[str, Any]
longest_value = 2000


class Event(TextEnum):
    """What a log line is about."""

    MODEL = "model"
    TOOL = "tool"
    NODE = "node"
    RUN = "run"
    CONVERSATION = "conversation"


folder: Path | None = None
context: ContextVar[Mapping[str, Any]] = ContextVar("context", default=MappingProxyType({}))
usages: ContextVar[tuple[Facts, ...]] = ContextVar("usages", default=())


def start(path: str | Path) -> None:
    """Write the log into the folder path from now on."""
    global folder
    folder = Path(path).resolve()


def stop() -> None:
    """Stop writing the log."""
    global folder
    folder = None


def write(event: Event, **facts: Any) -> None:
    """Write one line. A failed write never fails the work it describes."""
    if not folder:
        return
    line = {"time": round(time.time(), 3), "event": event, **context.get()}
    line.update({key: shorten(value) for key, value in facts.items()})
    try:
        append(folder / f"{time.strftime('%Y-%m-%d')}.jsonl", line)
    except OSError as problem:
        print(f"the log in {folder} was not written: {problem}", file=sys.stderr)


def shorten(value: Any) -> Any:
    """value as plain data, cut when its JSON is longer than longest_value."""
    value = plain(value)
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return value if len(text) <= longest_value else f"{text[:longest_value]} [cut, {len(text)} characters]"


@contextmanager
def timed(event: Event, **facts: Any) -> Iterator[Facts]:
    """Write a line when the block ends, with its seconds, its error, and what the block adds to the facts."""
    begin = time.perf_counter()
    try:
        yield facts
    except BaseException as problem:
        facts["error"] = str(problem) or type(problem).__name__
        raise
    finally:
        write(event, seconds=round(time.perf_counter() - begin, 3), **facts)


@contextmanager
def during(**facts: Any) -> Iterator[Facts]:
    """Put facts, such as the id of a run, into every line of the block. Gives the count of what its models used."""
    usage = {"model_calls": 0, "tokens_read": 0, "tokens_written": 0}
    inside, counting = context.set({**context.get(), **facts}), usages.set((*usages.get(), usage))
    try:
        yield usage
    finally:
        context.reset(inside)
        usages.reset(counting)


def count(tokens_read: int, tokens_written: int) -> None:
    """Add one model call to every block of during that we are in."""
    for usage in usages.get():
        usage["model_calls"] += 1
        usage["tokens_read"] += tokens_read
        usage["tokens_written"] += tokens_written


def lines(path: str | Path, days: int = 1) -> list[Facts]:
    """The lines of the latest days that have a log."""
    return [line for file in sorted(Path(path).glob("*.jsonl"))[-days:] for line in read(file)]


def summary(found: Iterable[Facts]) -> Facts:
    """What the models used, and how often each tool and workflow was called and failed."""
    models: dict[str, Facts] = {}
    tools: dict[str, Facts] = {}
    runs: dict[str, Facts] = {}
    for line in found:
        if line["event"] == Event.MODEL:
            add(models, line["model"], line, "tokens_read", "tokens_written")
        elif line["event"] == Event.TOOL:
            add(tools, line["tool"], line)
        elif line["event"] == Event.RUN:
            add(runs, line["workflow"], line, "role_calls")
    return {"models": models, "tools": tools, "runs": runs}


def add(table: dict[str, Facts], name: str, line: Facts, *numbers: str) -> None:
    """Add one line to the row of name in table: a call, an error, its seconds and its numbers."""
    row = table.setdefault(name, {"calls": 0, "errors": 0, "seconds": 0.0, **dict.fromkeys(numbers, 0)})
    row["calls"] += 1
    row["errors"] += bool(line.get("error"))
    row["seconds"] = round(row["seconds"] + (line.get("seconds") or 0), 1)
    for number in numbers:
        row[number] += line.get(number) or 0
