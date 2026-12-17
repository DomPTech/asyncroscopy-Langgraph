"""A model that writes and runs workflows through the workflow server's own MCP tools, the same tools Claude Code or Angstrom use."""

import asyncio
import json
import time
import uuid
from typing import Any, TypedDict

import httpx2
from fastmcp import Client, FastMCP

from ..core.roles import ScopeError
from ..graph.agents import Call, Message, Model, NotJson, arguments
from ..library import units
from ..utils import event_log
from ..utils.event_log import Event

rules = (
    "You work with a microscope workflow library through tools. A workflow is a graph that runs without you. "
    "Use the tools for every fact; never guess a name. When a tool reports problems, fix them and try again. "
    "First call find_nodes with the task in plain words, and again for each part of it; use a workflow that already does the task. "
    "Before your first draft_workflow, read view_workflow with name write_a_workflow. "
    "Leave restore out unless the user asks for settings to come back; never restore the setting the task asks to change, "
    "for example stage.move when the task sets the stage height. "
    "A tool returning ok or done only confirms execution; never infer scientific accuracy or benchmark success from it. "
    "A run that is done only ran without an error; it has not met the user's goal until its outputs show it. "
    "Before you report, find the success criterion in the request and compare each output with it, in the same unit: "
    "outputs are in metres, radians and seconds, and 1e-6 m is 1 micrometre, 1e-9 m is 1 nanometre. "
    "If an output misses the criterion, the task is not done: fix the workflow and run it again. "
    "Finish with a short plain report of what you made, what the run returned, and whether it meets the criterion, with the numbers. "
    "Only the external scorer can verify a benchmark."
)
draft_rules = (
    " Draft and save the requested graph only. The notebook runs it later. "
    "If a workflow in the library already does the task, the draft runs it as a workflow node. "
    "Describe your hypothesis and the measurements that would falsify it. "
    "Do not declare a fix, claim a pass or use simulator truth in the graph."
)
draft_tools = {"find_nodes", "view_workflow", "draft_workflow"}
broken = (
    "Your last tool call was not valid JSON, so it never reached the tool. Write it again with less in one call: "
    "create the workflow with its first few nodes and edges, then add the rest with draft_workflow action patch."
)


class ToolCall(TypedDict):
    """One tool call the model made, and the server's reply."""

    turn: int
    tool: str
    arguments: dict[str, Any]
    reply: str


class Conversation(TypedDict):
    """A whole conversation: the task, the calls, the model's report and why it stopped."""

    model: str
    task: str
    seconds: float
    calls: list[ToolCall]
    report: str
    stopped: str
    messages: list[Message]
    usage: dict[str, int]


def tool_schema(tool: Any, objects_as_text: bool = False) -> dict[str, Any]:
    """The tool for the model. With objects_as_text each object is asked for as JSON text, which the server reads too.

    Ollama's parser for Gemma 4 (0.40.21) damages a correct call that holds more than about 45 strings, and then refuses it.
    A workflow sent as JSON text is one string."""
    parameters = tool.input_schema
    if objects_as_text:
        parameters = {
            **parameters,
            "properties": {
                key: {"type": "string", "description": "one JSON object, written as JSON text"}
                if rule.get("type") == "object"
                else rule
                for key, rule in parameters.get("properties", {}).items()
            },
        }
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description or "", "parameters": parameters},
    }


def in_metres(task: str) -> str:
    """The lengths of the request in metres, as a line after it: small models write 2 micrometres as 0.002."""
    found = [f"{task[one.start : one.end]} = {one.metres:g} m" for one in units.lengths(task)]
    return f"\n\nThe lengths above in metres: {'; '.join(found)}." if found else ""


def reply_text(result: Any) -> str:
    """The text parts of a tool result, joined."""
    return "\n".join(part.text for part in result.content if getattr(part, "text", None)) or "(empty)"


class Author:
    """Give a model a task in plain words and the server's tools, and let it search, draft, run and repair until it reports.

    server is a FastMCP object in this process or an address. With draft_only the model may only search, read
    and save drafts; the caller runs and scores what it saved."""

    def __init__(
        self,
        model: Model,
        server: FastMCP | str,
        turns: int = 30,
        reply_limit: int = 12000,
        refusals: int = 3,
        *,
        draft_only: bool = False,
    ) -> None:
        """Raises ValueError when turns is less than 1."""
        if turns < 1:
            raise ValueError("turns must be at least 1")
        self.model, self.server, self.turns, self.draft_only = model, server, turns, draft_only
        self.reply_limit = reply_limit
        self.refusals = refusals

    def show(self, line: str) -> None:
        """Print one line of progress. Override it to send progress elsewhere."""
        print(line, flush=True)

    async def write(self, task: str) -> Conversation:
        """Give the model the task, and let it call the server's tools until it stops calling them."""
        with (
            event_log.during(conversation=uuid.uuid4().hex[:12]) as used,
            event_log.timed(Event.CONVERSATION, model=self.model.settings.model, task=task) as facts,
        ):
            done = await self.talk(task)
            facts.update(used, tool_calls=len(done["calls"]), report=done["report"])
            return {**done, "usage": used}

    def first_messages(self, task: str) -> list[Message]:
        """The rules and the task, which start the conversation."""
        prompt = rules + (draft_rules if self.draft_only else "")
        return [
            {"role": "system", "content": prompt},
            {"role": "user", "content": task + in_metres(task)},
        ]

    async def offered_tools(self, client: Client) -> list[dict[str, Any]]:
        """The server's tools as the model sees them. With draft_only, only the draft tools."""
        as_text = getattr(self.model, "native", False)
        tools = [tool_schema(tool, as_text) for tool in await client.list_tools()]
        if self.draft_only:
            tools = [tool for tool in tools if tool["function"]["name"] in draft_tools]
        return tools

    async def answer(
        self, client: Client, turn: int, asked: list[Call], messages: list[Message], calls: list[ToolCall]
    ) -> None:
        """Make the calls the model asked for, and add each reply to the conversation."""
        for call in asked:
            done = await self.do(client, turn, call)
            calls.append(done)
            said = done["reply"][: self.reply_limit]
            messages.append({"role": "tool", "tool": call["name"], "id": call["id"], "content": said})

    async def talk(self, task: str) -> Conversation:
        """Run the conversation until the model answers without a tool call, refuses too often or runs out of turns."""
        name, started = self.model.settings.model, time.time()
        messages = self.first_messages(task)
        calls: list[ToolCall] = []
        refused, report, stopped = 0, "", "step limit"
        async with Client(self.server) as client:
            tools = await self.offered_tools(client)
            for turn in range(1, self.turns + 1):
                try:
                    text, asked = await asyncio.to_thread(
                        self.model.chat, name, messages, tools, self.model.settings.timeout_s
                    )
                except ScopeError as problem:
                    refused += 1
                    self.show(f"[{turn}] the model refused: {str(problem)[:300]}")
                    if refused >= self.refusals:
                        stopped = "refused"
                        break
                    retry = (
                        "Use draft_workflow action stage for small fragments, then save."
                        if "token limit" in str(problem) and "action stage" in task
                        else broken
                    )
                    messages.append({"role": "user", "content": retry})
                    continue
                except httpx2.HTTPError as problem:
                    why = str(problem) or type(problem).__name__
                    report = f"the model {name} could not be reached: {why}"
                    self.show(f"[{turn}] {report}")
                    stopped = "unreachable"
                    break
                messages.append({"role": "assistant", "content": text, "calls": asked})
                if text:
                    report = text
                    if not self.draft_only:
                        self.show(f"[{turn}] {text}")
                if not asked:
                    stopped = "answered"
                    break
                await self.answer(client, turn, asked, messages, calls)
        if stopped == "step limit":
            self.show(f"step limit: the model was still calling tools after {self.turns} turns")
        seconds = round(time.time() - started, 1)
        return {
            "model": name,
            "task": task,
            "seconds": seconds,
            "calls": calls,
            "report": report,
            "stopped": stopped,
            "messages": messages,
        }

    async def do(self, client: Client, turn: int, call: Call) -> ToolCall:
        """Make one tool call for the model. A failure becomes the reply, so the model can try again."""
        args: dict[str, Any] = {}
        try:
            args = arguments(call)
            if self.draft_only and call["name"] not in draft_tools:
                raise ValueError("Only draft tools are available. The notebook runs the candidate.")
            reply = reply_text(await client.call_tool(call["name"], args, raise_on_error=False))
        except NotJson:
            reply = broken
        except Exception as problem:  # noqa: BLE001 - return a failed MCP call to the author
            reply = f"the call failed: {problem}"
        if self.draft_only:
            self.show(f"[{turn}] {call['name']}")
        else:
            self.show(f"[{turn}] {call['name']} {json.dumps(args)[:300]}\n    -> {reply[:300]}")
        return {"turn": turn, "tool": call["name"], "arguments": args, "reply": reply}
