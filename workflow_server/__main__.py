"""The command line: python -m workflow_server. Each command is a function that takes a Desk and returns the exit code."""

import argparse
import json
import os
import signal
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import FrameType
from typing import Any, Callable, Sequence

from . import server
from .authoring import authoring
from .authoring.notebook import NotebookJudge
from .authoring.proving import prove, ship
from .core.runtime import RunStatus, TraceEntry
from .core.scope import Backend, plain
from .export import run_receipts
from .export.challenge import Task
from .export.export import export, score, skill_path
from .graph.agents import Model
from .graph.graph import run
from .library.library import Author, Drafts, Library
from .library.node_cards import FoundKind, say, tests
from .library.search import Finder
from .microscopes import device_matrix
from .microscopes.servers import Connected
from .settings import Settings, read_settings, server_settings
from .utils import event_log


def key_values(pairs: list[str]) -> dict[str, Any]:
    """The --input values as a dict. Each value is read as JSON, or kept as text when it is not JSON."""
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
    """Print value as indented JSON."""
    print(json.dumps(value, indent=2, ensure_ascii=False))


def chosen(args: argparse.Namespace) -> Settings:
    """The settings from --config, changed by --backend, --address, --bench and --model."""
    settings = read_settings(args.config) if args.config else Settings()
    if getattr(args, "backend", ""):
        key = "autoscript" if args.backend == Backend.DIRECT else "url"
        given = {key: args.address, **({"bench": args.bench} if getattr(args, "bench", "") else {})}
        settings = replace(
            settings, servers=(server_settings("microscope", given),), microscope="microscope", app=""
        )
    if getattr(args, "model", ""):
        settings = replace(settings, agent=replace(settings.agent, model=args.model))
    return settings


@dataclass(frozen=True)
class Desk:
    """What every command gets."""

    args: argparse.Namespace
    settings: Settings
    library: Library
    drafts: Drafts


def show_reply(reply: authoring.Reply) -> int:
    """Print a reply. The exit code is 0 when it is ok."""
    show(reply)
    return 0 if reply["ok"] else 1


def lacks_challenges(desk: Desk) -> bool:
    """Say so when the command has no folder of the organisers' scorer."""
    if not desk.args.challenges:
        print(
            f"{desk.args.command} needs --challenges or MLM3_CHALLENGES: the folder of the MLM3_Challenges repository",
            file=sys.stderr,
        )
    return not desk.args.challenges


def port_number(text: str) -> int:
    """A port number from 1 to 65535, for argparse."""
    value = int(text)
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError("a port is a number from 1 to 65535")
    return value


Option = tuple[tuple[str, ...], dict[str, Any]]
Do = Callable[[Desk], int]
commands: dict[str, tuple[Do, tuple[Option, ...], dict[str, Any]]] = {}


def option(*names: str, **how: Any) -> Option:
    """The names and keywords of one add_argument call."""
    return names, how


def command(name: str, help: str, *options: Option, **more: Any) -> Callable[[Do], Do]:
    """Make the function a command of the command line, with its help and options."""

    def add(do: Do) -> Do:
        commands[name] = do, options, {"help": help, **more}
        return do

    return add


server_options = (
    option(
        "--backend",
        choices=list(Backend),
        default="",
        help="use one server in place of the ones in the config",
    ),
    option("--address", default="", help="HOST:PORT for direct, a URL for mcp"),
    option("--bench", default="", help="with --backend: which twin or microscope it is, such as spectra-300"),
    option("--model", default="", help="the model for agent nodes"),
)
scorer_options = (
    option(
        "--challenges",
        default=os.environ.get("MLM3_CHALLENGES", ""),
        help="the MLM3_Challenges folder, or MLM3_CHALLENGES",
    ),
    option(
        "--seeds", type=int, nargs="+", default=[1, 2, 3], help="development seeds only; 101-105 are refused"
    ),
    option("--port", type=port_number, default=7524, help="the port of the TEM twin the scorer uses"),
)


@command("list", "list the proven workflows and agents in the library")
def list_workflows(desk: Desk) -> int:
    for row in desk.library.all():
        print(f"{row['name']}  {row['spec']['description']}  [{tests(desk.library, row['name'])}]")
    return 0


@command(
    "find",
    "search workflows, agents, roles, steps and the tools of servers connected before",
    option("query", nargs="*"),
    option("--kind", default="", choices=["", *FoundKind]),
)
def find_nodes(desk: Desk) -> int:
    finder = Finder(desk.library, desk.settings.search)
    return show_reply(authoring.find(desk.library, finder, " ".join(desk.args.query), desk.args.kind))


@command(
    "log",
    "add up the log: tokens by model, and calls and errors by tool and workflow",
    option("--days", type=int, default=1, help="how many of the latest days with a log"),
)
def show_log(desk: Desk) -> int:
    folder = server.log_folder(desk.library, desk.settings)
    show({"folder": str(folder), **event_log.summary(event_log.lines(folder, desk.args.days))})
    return 0


@command(
    "view",
    "show one workflow",
    option("name"),
    option("--part", default="", help="guide, spec, mermaid, lessons, runs, versions or a node name"),
)
def view_workflow(desk: Desk) -> int:
    return show_reply(authoring.view(desk.library, desk.args.name, desk.args.part))


@command(
    "run",
    "run one workflow, proven or shipped; the exit code is 0 only when it finishes",
    option("name"),
    option(
        "--input", action="append", default=[], metavar="KEY=VALUE", help="one input, with the value in JSON"
    ),
    option("--json", action="store_true", help="print the whole record"),
    *server_options,
)
def run_workflow(desk: Desk) -> int:
    """Ctrl+C stops the run before its next microscope call."""
    args, settings, library = desk.args, desk.settings, desk.drafts
    workflow = library.workflow(args.name)
    given = workflow.check().check_inputs(key_values(args.input))
    scope = Connected(settings, library)
    if scope.problem:
        print(scope.problem, file=sys.stderr)

    def stop(*_: int | FrameType | None) -> None:
        """Ask the run to stop."""
        print("stopping before the next microscope call", file=sys.stderr)
        scope.stop_flag.set()

    def follow(entry: TraceEntry) -> None:
        """Print one step of the run."""
        print(
            f"{entry['node']} {entry['visit']}  {entry['seconds']} s  {entry.get('error', '')}".rstrip(),
            file=sys.stderr,
        )

    before = signal.signal(signal.SIGINT, stop)
    try:
        record = run(
            workflow,
            scope,
            given,
            on_event=None if args.json else follow,
            model=Model(settings.agent) if settings.agent.model else None,
        )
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


@command(
    "serve",
    "start the MCP server for agents",
    option("--port", type=port_number, default=0),
    *server_options,
    description=server.policy,
)
def serve_agents(desk: Desk) -> int:
    port = desk.args.port or desk.settings.http_port
    server.serve(Drafts.beside(desk.library, shipped=True), replace(desk.settings, http_port=port))
    return 0


def scorer_judge(challenges: str, port: int, seeds: list[int], bench: str = "edmore-twin") -> NotebookJudge:
    """The organisers' scorer as the judge, as the notebooks use it."""
    sys.path.insert(0, str(Path(challenges).resolve()))
    from mlm3 import skills

    return NotebookJudge(skills, port, tuple(seeds), bench)


@command(
    "prove",
    "score a workflow on a task with the organisers' scorer; a clean pass on every seed admits it to the library",
    option("task", choices=list(Task)),
    option("--workflow", default="", help="one that is proven or shipped; the default is the task's own"),
    option("--file", default="", help="a JSON file, with the guide from a .md file of the same name"),
    option("--ship", action="store_true", help="for a shipped workflow, write the proof into proofs.json"),
    option("--bench", default="edmore-twin", help="the name of the twin at --port, kept with the proof"),
    *scorer_options,
)
def prove_workflow(desk: Desk) -> int:
    args, drafts = desk.args, desk.drafts
    if lacks_challenges(desk):
        return 2
    name = args.workflow or str(args.task)
    if args.file:
        file = Path(args.file)
        guide = file.with_suffix(".md")
        spec = json.loads(file.read_text(encoding="utf-8"))
        name = spec["name"]
        if drafts.latest(name):
            drafts.delete(name)
        drafts.create(spec, guide.read_text(encoding="utf-8") if guide.exists() else "", Author.PERSON)
    outcome = prove(
        Task(args.task), drafts, name, scorer_judge(args.challenges, args.port, args.seeds, args.bench)
    )
    proven = outcome.verdict.proven and not outcome.refused
    print(f"{name}: {outcome.verdict.summary()}")
    for error in outcome.verdict.errors():
        print(f"  error: {error}")
    if proven:
        print(
            f"proven; the library now has new versions of: {', '.join(outcome.admitted) or 'nothing, it had them'}"
        )
    if outcome.refused:
        print(f"not admitted: {outcome.refused}")
    if outcome.demoted:
        print(f"no longer proven, so the library stopped serving: {', '.join(outcome.demoted)}")
    if args.ship and proven:
        print(
            "proof written to proofs.json"
            if ship(Task(args.task), drafts, name, outcome)
            else "not shipped: it differs from the workflows in the repository"
        )
    return 0 if proven else 1


@command(
    "check",
    "record that you checked a finished run and its result is right, such as one on a real microscope",
    option("run_id"),
    option("--by", required=True, help="your name"),
    option("--note", default="", help="what you checked, such as the elements seen"),
)
def check_run(desk: Desk) -> int:
    show(desk.library.check_run(desk.args.run_id, desk.args.by, desk.args.note))
    return 0


@command(
    "export",
    "write standalone skill files for challenge 3.13, one per task",
    option("dir", nargs="?", default="skills"),
    option(
        "--task",
        action="append",
        choices=list(Task),
        help=f"only these tasks; the default is all {len(Task)}",
    ),
)
def export_skills(desk: Desk) -> int:
    tasks = [Task(task) for task in desk.args.task or Task]
    for report in export(desk.args.dir, tasks, desk.drafts):
        file = skill_path(desk.args.dir, report.task)
        print(
            f"{file}  workflow {report.workflow} {report.workflow_hash[:12]}  file {report.export_hash[:12]}"
        )
    return 0


@command(
    "receipt",
    "score one task's exported skill with the organisers' scorer and write a checked receipt",
    option("task", choices=list(Task)),
    option("dir", help="new folder for the receipt"),
    option("--workflow", default="", help="the one to export; the default is the task's own"),
    *scorer_options,
)
def write_receipt(desk: Desk) -> int:
    args, library = desk.args, desk.drafts
    if lacks_challenges(desk):
        return 2
    workflow = args.workflow or str(args.task)
    scored = score(Task(args.task), library, workflow, args.challenges, args.port, args.seeds)
    if "runs" not in scored:
        print("\n".join(scored.get("problems") or ["the scorer returned no runs"]), file=sys.stderr)
        return 1
    folder = run_receipts.write(
        args.dir,
        args.task,
        scored,
        scored["file"],
        workflow,
        scored["export_hash"],
        args.seeds,
        args.challenges,
        f"127.0.0.1:{args.port}",
    )
    problems = run_receipts.verify(folder)
    print((folder / "README.md").read_text(encoding="utf-8"))
    print("\n".join(problems) or f"{folder} checks out")
    return 1 if problems else 0


@command(
    "verify-receipt",
    "check a receipt against its own files; the exit code is 0 only when it checks out",
    option("dir"),
)
def verify_receipt(desk: Desk) -> int:
    problems = run_receipts.verify(desk.args.dir)
    print("\n".join(problems) or f"{desk.args.dir} checks out")
    return 1 if problems else 0


@command(
    "devices",
    "connect to the microscope of each config and show which workflows each can run, and their last runs",
    option("configs", nargs="+", help="one config file per microscope"),
    option("--out", default="outputs/devices", help="folder for devices.md and devices.json"),
)
def device_table(desk: Desk) -> int:
    surveys = [device_matrix.survey(config) for config in desk.args.configs]
    out, made = Path(desk.args.out), device_matrix.table(surveys)
    out.mkdir(parents=True, exist_ok=True)
    (out / "devices.md").write_text(made, encoding="utf-8")
    (out / "devices.json").write_text(
        json.dumps(device_matrix.as_json(surveys), indent=1, default=str) + "\n", encoding="utf-8"
    )
    print(made)
    return 0


def add_commands(parser: argparse.ArgumentParser) -> None:
    """The commands and their options. do names the function in this file that runs a command."""
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, (do, options, more) in commands.items():
        made = subparsers.add_parser(name, **more)
        made.set_defaults(do=do)
        for names, how in options:
            made.add_argument(*names, **how)


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Read the command line. Options that do not go together end the program with a message."""
    parser = argparse.ArgumentParser(
        prog="workflow_server", description="Microscope workflows that run without a language model."
    )
    parser.add_argument(
        "--config", help="YAML file that names the servers, the agent model and the library file"
    )
    parser.add_argument(
        "--db", help="library file; the default is WORKFLOW_SERVER_DB or ~/.workflow_server/workflows.db"
    )
    add_commands(parser)
    args = parser.parse_args(argv)
    if bool(getattr(args, "backend", "")) != bool(getattr(args, "address", "")):
        parser.error("--backend and --address go together")
    if args.command == "run" and not (args.backend or args.config):
        parser.error("run needs --config FILE before it, or --backend and --address after it")
    return args


def act(args: argparse.Namespace) -> int:
    """Run a command, and return its exit code."""
    settings = chosen(args)
    library = Library(args.db or settings.database or None)
    drafts = Drafts(library, shipped=True)
    server.start_log(library, settings)
    try:
        return args.do(Desk(args, settings, library, drafts))
    finally:
        drafts.close()
        library.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line, and return the exit code. Errors are printed, not raised."""
    try:
        return act(parse(argv))
    except (KeyError, OSError, RuntimeError, ValueError) as problem:
        print(say(problem) if isinstance(problem, KeyError) else problem, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
