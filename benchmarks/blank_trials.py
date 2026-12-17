"""Blank-library trials: a model writes a task's workflow from nothing, and the organisers' scorer judges it.

Each trial starts a new empty library, with no shipped workflows and no proofs. The model gets the plain request and
no hints. It drafts, the scorer runs the draft on development seeds 1-3, and the model repairs it from the scorer's
results, up to --rounds drafts in all. Nobody edits a draft. One JSON line per trial goes to OUT.

    python benchmarks/blank_trials.py tem_autofocus OUT.jsonl --trials 10 --port 7824 --rounds 2
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from workflow_server import Drafts, Library, Model, from_raw
from workflow_server.authoring.model_writes_workflows import Author
from workflow_server.authoring.notebook import NotebookJudge
from workflow_server.authoring.proving import improve, prove
from workflow_server.export.challenge import Task
from workflow_server.server import make_server

TAIL = " It must run without a language model. Save the workflow using draft_workflow."
REQUESTS = {
    "tem_autofocus": "Make a workflow named agent_tem_autofocus that brings the objective lens to focus. The start is between 0.5 and 3 micrometres out of focus, either way, at about 200000x, on gold particles on holey carbon. Success is a true defocus within 50 nm of zero, so measure focus from images; a readback of the focus setting is not a measurement. It takes no inputs. It must put back any magnification, beam or tilt setting it changes, except the focus.",
    "eucentric_height": "Make a workflow named agent_eucentric_height that sets the stage height Z to the eucentric height. The start is wrong by up to about 80 micrometres either way. Success is a height error below 0.5 micrometres, so measure the height from images. It takes no inputs. It must put back every setting it changes except stage Z.",
    "center_c2_aperture": "Make a workflow named agent_center_c2_aperture that centres the C2 condenser aperture, so that the beam stays in the same place when it is spread and converged with the C2 lens. Measure the beam from images. It takes no inputs. It must put back the C2 lens setting and any other setting it changes, except the aperture position.",
    "find_particles": "Make a workflow named agent_find_particles that finds all particles within 3 micrometres of the present stage position whose equivalent diameter and aspect ratio (long axis over short axis) lie in given ranges. Its inputs must be named smallest_m and largest_m (diameter range in metres) and aspect_low and aspect_high. Its outputs must include found, a list of objects that each have stage_x_m and stage_y_m (coordinates in metres in the initial stage readback frame), and count. Particles are scored as found when they are within half a diameter plus 5 nm of the true place.",
    "raster_count": "Make a workflow named agent_raster_count that counts the particles in a rectangle of the specimen about 2 by 2 micrometres, by covering it with overlapping images, placing the images by what they share, and counting each particle once. Its inputs must be named x_m and y_m (centre of the rectangle in stage coordinates, metres), width_m and height_m. Its outputs must include count. The count must be within 15 percent of the truth.",
}
MODELS = {
    "gpt-4.1-mini": {
        "url": "https://api.openai.com/v1",
        "model": "gpt-4.1-mini",
        "key_env": "OPENAI_API_KEY",
    },
    "gemma4:31b": {"url": "http://127.0.0.1:11434", "model": "gemma4:31b"},
}
REPAIR = (
    "Review {name}. Explain the likely measurement error and save one revised candidate under the same name. "
    "Do not fit constants to the seeds. Development observations:\n"
)


def passed(outcome: Any) -> bool:
    return bool(outcome and outcome.verdict.proven and not outcome.refused)


async def trial(task: str, options: argparse.Namespace, number: int, folder: Path) -> dict[str, Any]:
    name = "agent_" + task
    library = Library(folder / f"{task}_{number}.db", seed=options.library)
    drafts = Drafts(library)
    servers = {"twin": {"autoscript": f"127.0.0.1:{options.port}"}}
    settings = from_raw({"microscope": "twin", "servers": servers, "agent": MODELS[options.model]})
    server = make_server(drafts, settings)
    author = Author(Model(settings.agent), server, draft_only=True)
    from mlm3 import skills

    judge = NotebookJudge(skills, options.port, (1, 2, 3))
    request = REQUESTS[task] + TAIL
    started, rounds = time.time(), []
    try:
        for repair in range(options.rounds):
            prompt = request
            if repair:
                seen = judge.trials[-1].reasons() if judge.trials else ["no score: nothing was saved"]
                parts = (
                    request,
                    improve(Task(task), drafts, name),
                    REPAIR.format(name=name) + "\n".join(seen),
                )
                prompt = "\n\n".join(part for part in parts if part)
            talk = await author.write(prompt)
            spec = drafts.spec(name)
            scored = time.time()
            outcome = prove(Task(task), drafts, name, judge) if spec else None
            rounds.append(
                {
                    "round": repair + 1,
                    "stopped": talk["stopped"],
                    "usage": talk["usage"],
                    "scorer_seconds": round(time.time() - scored, 1),
                    "saved": bool(spec),
                    "proven": passed(outcome),
                    "reasons": judge.trials[-1].reasons() if spec and judge.trials else [],
                    "spec": spec,
                }
            )
            if passed(outcome):
                break
    finally:
        server.runner.close()
        drafts.close()
        library.close()
    return {
        "task": task,
        "trial": number,
        "model": options.model,
        "seconds": round(time.time() - started, 1),
        "proven": bool(rounds and rounds[-1]["proven"]),
        "rounds": rounds,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task", choices=list(REQUESTS))
    parser.add_argument("out", type=Path)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--port", type=int, default=7824, help="a fresh twin that no other client drives")
    parser.add_argument("--rounds", type=int, default=2, help="drafts per trial, the first one included")
    parser.add_argument("--model", default="gpt-4.1-mini", choices=list(MODELS))
    parser.add_argument(
        "--library", action="store_true", help="start from the shipped library, not an empty one"
    )
    parser.add_argument("--challenges", default=os.environ.get("MLM3_CHALLENGES", ""))
    options = parser.parse_args()
    if not options.challenges:
        parser.error("--challenges or MLM3_CHALLENGES: the folder of the MLM3_Challenges repository")
    sys.path.insert(0, str(Path(options.challenges).resolve()))
    folder = Path(tempfile.mkdtemp(prefix=f"blank_{options.task}_"))
    for number in range(1, options.trials + 1):
        try:
            result = await trial(options.task, options, number, folder)
        except Exception as problem:
            result = {"task": options.task, "trial": number, "proven": False, "crash": repr(problem)}
        with options.out.open("a", encoding="utf-8") as file:
            file.write(json.dumps(result, default=str) + "\n")
        print(
            options.task,
            number,
            "proven" if result["proven"] else "failed",
            result.get("seconds"),
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
