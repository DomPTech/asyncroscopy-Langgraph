import argparse
import json
import signal
import sys
from dataclasses import replace
from pathlib import Path
from types import FrameType
from typing import Any, Sequence

from . import authoring, server
from .agents import Model
from .challenge import Task
from .export import export
from .graph import run
from .library import Author, Library
from .scope import Backend, plain
from .search import Finder
from .servers import Connected
from .settings import Settings, default_port, read_settings, server_settings
from .standalone import RunStatus, TraceEntry

hermes_head = """---
name: microscope-skills
description: Use for microscope tasks. Find, run and write workflows.
version: 1.0.0
metadata:
  hermes:
    tags: [microscope, tem, stem, automation, mcp]
---

# Microscope workflows

A library of tested microscope workflows, reached through the MCP server workflow_server. The tools act on a real or simulated microscope.

## When to Use

Use this for any task on the microscope: images, focus, alignment, maps, spectra. Do not write Python for the microscope.

## Set up

The person starts the server with `python -m workflow_server --config FILE serve`, and adds it to the Hermes config.yaml:

```yaml
mcp_servers:
  workflow_server:
    url: "{url}"
    timeout: 150
```

Hermes puts mcp__workflow_server__ in front of each tool name, for example mcp__workflow_server__find_nodes. If these tools are missing, tell the person. Do not work around it.

## Procedure

1. find_nodes with the task finds the workflows that fit and whether this microscope can run them.
2. view_workflow with the name gives the guide and the inputs.
3. run_workflow with name and inputs starts it. If state is running, call workflow_status with the run_id until it ends.
4. stop_workflow ends a run. list_runs shows the earlier ones.
5. If no workflow fits, write one with find_nodes and draft_workflow, as the manual below says. Save it there, not with skill_manage: a microscope workflow must run without a language model.

{policy}

The manual below is also in view_workflow with name write_a_workflow.

"""


def write_hermes(folder: str | Path, url: str) -> Path:
    target = Path(folder) / "microscope-skills" / "SKILL.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    head = hermes_head.replace("{url}", url).replace("{policy}", server.policy)
    target.write_text(head + authoring.manual.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    return target


def key_values(pairs: list[str]) -> dict[str, Any]:
    given = {}
    for pair in pairs:
        key, equals, value = pair.partition("=")
        if not equals:
            raise ValueError(f"--input needs key=value, not {pair!r}")
        try:
            given[key] = json.loads(value)
        except json.JSONDecodeError:
            given[key] = value
    return given


def show(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def chosen(args: argparse.Namespace) -> Settings:
    settings = read_settings(args.config) if args.config else Settings()
    if getattr(args, "backend", ""):
        key = "autoscript" if args.backend == Backend.DIRECT else "url"
        settings = replace(settings, servers=(server_settings("microscope", {key: args.address}),), microscope="microscope", app="")
    if getattr(args, "model", ""):
        settings = replace(settings, agent=replace(settings.agent, model=args.model))
    return settings


def run_workflow(library: Library, args: argparse.Namespace, settings: Settings) -> int:
    workflow = library.workflow(args.name)
    given = workflow.check().check_inputs(key_values(args.input))
    scope = Connected(settings, library)
    if scope.problem:
        print(scope.problem, file=sys.stderr)

    def stop(*_: int | FrameType | None) -> None:
        print("stopping before the next microscope call", file=sys.stderr)
        scope.stop_flag.set()

    def follow(entry: TraceEntry) -> None:
        print(f"{entry['node']} {entry['visit']}  {entry['seconds']} s  {entry.get('error', '')}".rstrip(), file=sys.stderr)

    before = signal.signal(signal.SIGINT, stop)
    try:
        record = run(workflow, scope, given, on_event=None if args.json else follow, model=Model(settings.agent) if settings.agent.model else None)
    finally:
        signal.signal(signal.SIGINT, before)
        scope.close()
    library.save_run(record)
    authoring.learn(library, record)
    if args.json:
        show(plain(record, None))
    else:
        print(f"{record['workflow']} {record['status']} in {record['seconds']} s, run {record['run_id']}")
        show(plain(record["outputs"]))
        if record["error"]:
            print(record["error"], file=sys.stderr)
    return 0 if record["status"] == RunStatus.DONE else 1


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="workflow_server", description="Microscope workflows that run without a language model.")
    parser.add_argument("--config", help="YAML file that names the servers, the agent model and the library file")
    parser.add_argument("--db", help="library file; the default is WORKFLOW_SERVER_DB or ~/.workflow_server/workflows.db")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list all workflows and agents")
    finding = commands.add_parser("find", help="search workflows, agents, roles, steps and the tools of servers that were connected before")
    finding.add_argument("query", nargs="*")
    finding.add_argument("--kind", default="", choices=["", *authoring.FoundKind])
    viewing = commands.add_parser("view", help="show one workflow")
    viewing.add_argument("name")
    viewing.add_argument("--part", default="", help="guide, spec, mermaid, lessons, runs, versions or a node name")
    running = commands.add_parser("run", help="run one workflow; the exit code is 0 only when it finishes")
    running.add_argument("name")
    running.add_argument("--input", action="append", default=[], metavar="KEY=VALUE", help="one input, with the value in JSON")
    running.add_argument("--json", action="store_true", help="print the whole record")
    creating = commands.add_parser("create", help="save a workflow from a JSON file, with the guide from a .md file of the same name")
    creating.add_argument("file")
    serving = commands.add_parser("serve", help="start the MCP server for agents", description=server.policy)
    for command in (running, serving):
        command.add_argument("--backend", choices=list(Backend), default="", help="use one server in place of the ones in the config")
        command.add_argument("--address", default="", help="HOST:PORT for direct, a URL for mcp")
        command.add_argument("--model", default="", help="the model for agent nodes")
    serving.add_argument("--port", type=port_number, default=0)
    exporting = commands.add_parser("export", help="write standalone skill files for challenge 3.13, one per task")
    exporting.add_argument("dir", nargs="?", default="skills")
    exporting.add_argument("--task", action="append", choices=list(Task), help=f"only these tasks; the default is all {len(Task)}")
    teaching = commands.add_parser("hermes", help="write a Hermes skill folder that teaches Hermes these tools")
    teaching.add_argument("dir")
    teaching.add_argument("--url", default=f"http://127.0.0.1:{default_port}/mcp")
    args = parser.parse_args(argv)
    if bool(getattr(args, "backend", "")) != bool(getattr(args, "address", "")):
        parser.error("--backend and --address go together")
    if args.command == "run" and not (args.backend or args.config):
        parser.error("run needs --config FILE before it, or --backend and --address after it")
    return args


def act(args: argparse.Namespace) -> int:
    if args.command == "hermes":
        print(write_hermes(args.dir, args.url))
        return 0
    settings = chosen(args)
    library = Library(args.db or settings.database or None)
    try:
        if args.command == "run":
            return run_workflow(library, args, settings)
        if args.command == "export":
            for report in export(args.dir, [Task(task) for task in args.task or Task], library):
                print(f"{Path(args.dir) / report.task}.py  workflow {report.workflow} {report.workflow_hash[:12]}  file {report.export_hash[:12]}")
            return 0
        if args.command == "serve":
            server.serve(library, replace(settings, http_port=args.port or settings.http_port))
            return 0
        if args.command == "list":
            for row in library.all():
                print(f"{row['name']}  {row['spec']['description']}  [{authoring.tests(library, row['name'])}]")
            return 0
        if args.command == "find":
            reply = authoring.find(library, Finder(library, settings.search), " ".join(args.query), args.kind)
        elif args.command == "create":
            file = Path(args.file)
            guide = file.with_suffix(".md")
            reply = authoring.manage(library, authoring.Action.CREATE, "", file.read_text(encoding="utf-8"), guide.read_text(encoding="utf-8") if guide.exists() else None,
                                     author=Author.PERSON)
        else:
            reply = authoring.view(library, args.name, args.part)
    finally:
        library.close()
    show(reply)
    return 0 if reply["ok"] else 1


def port_number(text: str) -> int:
    value = int(text)
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError("a port is a number from 1 to 65535")
    return value


def main(argv: Sequence[str] | None = None) -> int:

    try:
        return act(parse(argv))
    except (KeyError, OSError, RuntimeError, ValueError) as problem:
        print(authoring.say(problem) if isinstance(problem, KeyError) else problem, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
