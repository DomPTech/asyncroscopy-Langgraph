import argparse
import json
import sys
import types
import warnings
from pathlib import Path

from workflow_server.core.scope import DirectScope
from workflow_server.export.challenge import TASKS, Task
from workflow_server.library.library import Drafts, Library


def as_bench_workflow(library: Library, task: Task, name: str) -> types.ModuleType:
    """A skill module that runs the library workflow name through LangGraph, for scoring before export."""
    workflow, boundary = library.workflow(name), TASKS[task]

    def run(microscope, **params):
        record = workflow.run(DirectScope(microscope), boundary.inputs(params))
        library.save_run(record)
        if record["status"] != "done":
            raise RuntimeError(record["error"])
        return boundary.result(record["outputs"])

    module = types.ModuleType(task)
    module.SKILL, module.run = {"name": task, "task": task}, run
    return module


def main():
    parser = argparse.ArgumentParser(
        description="Score library workflows with the organisers' scorer for challenge 3.13."
    )
    parser.add_argument("challenges", help="folder of the MLM3_Challenges repository, with EDMORE beside it")
    parser.add_argument("--db", help="library database")
    parser.add_argument("--port", type=int, default=7524)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--first-seed", type=int, default=1)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument(
        "--workflow", action="append", default=[], help="TASK=NAME to score another workflow on a task"
    )
    parser.add_argument("--out", help="file for the full result")
    options = parser.parse_args()
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    sys.path.insert(0, options.challenges)
    from mlm3 import skills as bench

    tasks = options.tasks or bench.TASKS
    library = Drafts.beside(Library(options.db))  # the drafts that serve kept, over the proven library
    names = {**{task: task for task in tasks}, **dict(pair.split("=", 1) for pair in options.workflow)}
    modules = {
        task: as_bench_workflow(library, Task(task), names[task])
        for task in tasks
        if library.latest(names[task])
    }
    bench.load_skills = lambda folder: modules
    result = bench.evaluate(
        None, range(options.first_seed, options.first_seed + options.seeds), tasks, options.port
    )
    for task in tasks:
        got = result["tasks"][task]
        print(
            f"{task:20} score {got['score']:.3f}  success {got.get('success_rate', 0):.2f}  {got.get('mean_seconds', 0):.1f} s"
        )
    print(f"mean over all five tasks {result['score']:.3f}")
    if options.out:
        Path(options.out).write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
