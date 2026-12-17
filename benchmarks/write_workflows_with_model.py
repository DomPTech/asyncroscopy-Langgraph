"""Let a model write and run workflows through the workflow server, then run each saved workflow again without the model."""

import argparse
import asyncio
import json
from pathlib import Path

from fastmcp import Client

from workflow_server.authoring.model_writes_workflows import Author, reply_text
from workflow_server.graph.agents import Model
from workflow_server.settings import AgentSettings
from workflow_server.utils import event_log


async def again(options, calls):
    saved = [call["arguments"].get("name") for call in calls if call["tool"] == "run_workflow"]
    if not saved:
        return {"ok": False, "error": "the model ran no workflow"}
    inputs = next(
        call["arguments"].get("inputs") for call in reversed(calls) if call["tool"] == "run_workflow"
    )
    async with Client(options.server) as client:
        shown = json.loads(
            reply_text(
                await client.call_tool(
                    "find_nodes", {"query": saved[-1], "kind": "workflow"}, raise_on_error=False
                )
            )
        )
        card = next((one for one in shown.get("workflows", []) if one["name"] == saved[-1]), {})
        made = any(
            call["tool"] == "draft_workflow" and saved[-1] in json.dumps(call["arguments"]) for call in calls
        )
        runs = []
        for _ in range(options.repeat):
            got = json.loads(
                reply_text(
                    await client.call_tool(
                        "run_workflow",
                        {"name": saved[-1], **({"inputs": inputs} if inputs else {})},
                        raise_on_error=False,
                    )
                )
            )
            while got.get("state") == "running":
                got = json.loads(
                    reply_text(
                        await client.call_tool(
                            "workflow_status", {"run_id": got["run_id"], "wait_s": 60}, raise_on_error=False
                        )
                    )
                )
            runs.append(got)
        return {
            "name": saved[-1],
            "written_by_the_model": made,
            "deterministic": card.get("deterministic"),
            "ok": all(run.get("state") == "done" for run in runs),
            "runs": runs,
        }


def author(options) -> Author:
    """The model and server named on the command line: Ollama by default, or any OpenAI-compatible /v1 API with --key-env."""
    model = Model(
        AgentSettings(
            url=options.url,
            model=options.model,
            key_env=options.key_env,
            context=options.context,
            timeout_s=900,
        )
    )
    return Author(model, options.server, options.turns, options.reply_limit)


def main():
    parser = argparse.ArgumentParser(
        description="Let a model write and run a workflow through the workflow server."
    )
    parser.add_argument("task", nargs="?", help="one request in plain words")
    parser.add_argument("--requests", help="JSON file of name to request, instead of one task")
    parser.add_argument("--only", nargs="*", help="names to take from the file")
    parser.add_argument(
        "--repeat", type=int, default=2, help="how often to run the saved workflow again without the model"
    )
    parser.add_argument("--server", default="http://127.0.0.1:8006/mcp")
    parser.add_argument("--model", default="gemma4:31b")
    parser.add_argument(
        "--url", default="http://127.0.0.1:11434", help="Ollama, or an OpenAI-compatible API ending in /v1"
    )
    parser.add_argument("--key-env", default="", help="environment variable that holds the API key")
    parser.add_argument("--turns", type=int, default=30)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--reply-limit", type=int, default=12000)
    parser.add_argument("--out", help="file for the conversations and the repeated runs")
    parser.add_argument("--log", default="outputs/logs", help="folder for the log of the model's calls")
    options = parser.parse_args()
    if bool(options.task) == bool(options.requests):
        parser.error("give one task, or --requests FILE")
    given = (
        json.loads(Path(options.requests).read_text(encoding="utf-8"))
        if options.requests
        else {"task": options.task}
    )
    event_log.start(options.log)
    results = {}
    for name in options.only or given:
        print(f"=== {name}", flush=True)
        result = asyncio.run(author(options).write(given[name]))
        result["again"] = asyncio.run(again(options, result["calls"]))
        results[name] = result
        shown = {key: value for key, value in result["again"].items() if key != "runs"}
        print(
            f"=== {name}: {len(result['calls'])} tool calls in {result['seconds']} s, run again without the model: {shown}",
            flush=True,
        )
        if options.out:
            Path(options.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
