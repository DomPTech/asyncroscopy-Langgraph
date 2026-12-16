"""A model that writes and runs workflows through the workflow server's own MCP tools, the same tools Claude Code or Angstrom use."""
import asyncio
import json
import time
from typing import Any, TypedDict

from fastmcp import Client, FastMCP

from .agents import Message, Model
from .roles import ScopeError

rules = ("You work with a microscope workflow library through tools. A workflow is a graph that runs without you. "
         "Use the tools for every fact; never guess a name. When a tool reports problems, fix them and try again. "
         "A tool returning ok or done only confirms execution. Never infer scientific accuracy or benchmark success from it. "
         "Report observations, changes and errors. Only the external scorer can verify the benchmark.")
broken = ("Your last tool call was not valid JSON, so it never reached the tool. Write it again with less in one call: "
          "create the workflow with its first few nodes and edges, then add the rest with draft_workflow action patch.")


class ToolCall(TypedDict):
    turn: int
    tool: str
    arguments: dict[str, Any]
    reply: str


class Conversation(TypedDict):
    model: str
    task: str
    seconds: float
    calls: list[ToolCall]
    report: str
    stopped: str 
    messages: list[Message]
    usage: dict[str, int]


def tool_schema(tool: Any) -> dict[str, Any]:
    return {"type": "function", "function": {"name": tool.name, "description": tool.description or "", "parameters": tool.input_schema}}


def reply_text(result: Any) -> str:
    return "\n".join(part.text for part in result.content if getattr(part, "text", None)) or "(empty)"


class Author:
    """Give a model a task in plain words and the server's tools, and let it search, draft, run and repair until it reports.

    server is the workflow server itself (a FastMCP object, in this process) or its address. turns caps the model calls.
    The conversation's stopped says why it ended; on "step limit" the report is the model's last words, not a finished report.
    Override show to log elsewhere."""

    def __init__(self, model: Model, server: FastMCP | str, turns: int = 30, reply_limit: int = 12000, refusals: int = 3, *, draft_only: bool = False) -> None:
        if turns < 1:
            raise ValueError("turns must be at least 1")
        self.draft_only = draft_only
        self.model, self.server, self.turns, self.reply_limit, self.refusals = model, server, turns, reply_limit, refusals

    def show(self, line: str) -> None:
        print(line, flush=True)

    async def write(self, task: str) -> Conversation:
        name, started = self.model.settings.model, time.time()
        before = dict(getattr(self.model, "usage", {}))
        prompt = rules
        if self.draft_only:
            prompt += (" Draft and save the requested graph only. The notebook runs it later. "
                       "Describe your hypothesis and the measurements that would falsify it. "
                       "Do not declare a fix, claim a pass or use simulator truth in the graph.")
        messages: list[Message] = [{"role": "system", "content": prompt}, {"role": "user", "content": task}]
        calls: list[ToolCall] = []
        refused, report, stopped = 0, "", "step limit"
        async with Client(self.server) as client:
            tools = [tool_schema(tool) for tool in await client.list_tools()]
            if self.draft_only:
                tools = [t for t in tools if t["function"]["name"] in {"find_nodes", "view_workflow", "draft_workflow"}]
            allowed = {t["function"]["name"] for t in tools}
            for turn in range(1, self.turns + 1):
                try:
                    text, asked = await asyncio.to_thread(self.model.chat, name, messages, tools, self.model.settings.timeout_s)
                except ScopeError as problem:
                    refused += 1
                    self.show(f"[{turn}] the model refused: {str(problem)[:300]}")
                    if refused >= self.refusals:
                        stopped = "refused"
                        break
                    messages.append({"role": "user", "content": broken})
                    continue
                messages.append({"role": "assistant", "content": text, "calls": asked})
                if text:
                    report = text
                    if not self.draft_only:
                        self.show(f"[{turn}] {text}")
                if not asked:
                    stopped = "answered"
                    break
                for call in asked:
                    args: dict[str, Any] = {}
                    try:
                        args = json.loads(call["args"] or "{}") if isinstance(call["args"], str) else call["args"] or {}
                        if self.draft_only and call["name"] not in allowed:
                            raise ValueError("Only draft tools are available. The notebook runs the candidate.")
                        reply = reply_text(await client.call_tool(call["name"], args, raise_on_error=False))
                    except json.JSONDecodeError:
                        reply = broken
                    except Exception as problem:  # noqa: BLE001 - return a failed MCP call to the author
                        reply = f"the call failed: {problem}"
                    if self.draft_only:
                        self.show(f"[{turn}] {call['name']}")
                    else:
                        self.show(f"[{turn}] {call['name']} {json.dumps(args)[:300]}\n    -> {reply[:300]}")
                    calls.append({"turn": turn, "tool": call["name"], "arguments": args, "reply": reply})
                    messages.append({"role": "tool", "tool": call["name"], "id": call["id"], "content": reply[:self.reply_limit]})
        if stopped == "step limit":
            self.show(f"step limit: the model was still calling tools after {self.turns} turns")
        usage = {key: self.model.usage[key] - before[key] for key in before}  # empty for a model that does not count
        return {"model": name, "task": task, "seconds": round(time.time() - started, 1), "calls": calls, "report": report, "stopped": stopped, "messages": messages, "usage": usage}
