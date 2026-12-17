"""Prove a workflow on a task, and admit it to the library only when every seed passes without a skill error.

A judge runs a workflow as a task's skill on some seeds and says what it found. The judge here is the organisers'
scorer on EDMORE's twin. A judge for another twin or microscope, such as an asyncroscopy twin, needs only the same call."""

import json
from dataclasses import asdict, dataclass, field
from typing import Protocol

from ..export.challenge import Task
from ..library.library import Drafts, Library, Verdict, shipped_proofs, shipped_specs, tried


class Judge(Protocol):
    """Anything that scores a workflow as a task's skill and returns a Verdict."""

    bench: str  # the name of the twin or microscope, kept with each proof

    def __call__(self, task: Task, library: Library, name: str) -> Verdict:
        """Run workflow name from library as the skill for task on the judge's seeds."""
        ...


limits = {
    Task.TEM_AUTOFOCUS: ("defocus_nm", 50),
    Task.EUCENTRIC_HEIGHT: ("end_um", 0.5),
    Task.CENTER_C2_APERTURE: ("end", 0.01),
    Task.FIND_PARTICLES: ("f1", 0.4),
    Task.RASTER_COUNT: ("relative_error", 0.15),
}


def miss(task: Task, run: dict) -> float | None:
    """How far a scored run ended from the goal, as a multiple of the limit: 1 or less passes."""
    key, limit = limits[Task(task)]
    if run.get(key) is None:
        return None
    return round(abs(1 - run[key] if key == "f1" else run[key]) / limit, 3)


@dataclass
class Outcome:
    """What prove did: the verdict, and how the library changed."""

    verdict: Verdict
    admitted: list[str] = field(default_factory=list)  # names that got a new proven version
    demoted: list[str] = field(default_factory=list)  # names the library no longer serves
    refused: str = ""  # why a proven workflow could not be admitted


def prove(task: Task, drafts: Drafts, name: str, judge: Judge) -> Outcome:
    """Judge workflow name from drafts. A clean pass admits it to the library under drafts; anything else is kept as a try.

    When name is a proven workflow and not a draft, a failure takes its proof away."""
    verdict = judge(task, drafts, name)
    library = drafts.library
    if verdict.proven:
        try:
            return Outcome(verdict, admitted=library.admit(drafts, name, verdict))
        except ValueError as problem:
            library.add_trial(drafts, name, verdict)
            return Outcome(verdict, refused=str(problem))
    library.add_trial(drafts, name, verdict)
    demoted = library.demote(name) if not drafts.own(name) and library.latest(name) else []
    return Outcome(verdict, demoted=demoted)


def ship(task: Task, drafts: Drafts, name: str, outcome: Outcome) -> bool:
    """Write the proof of a shipped workflow into proofs.json, so each new library admits it. Only a proven workflow whose
    every member is as it is in the repository can be shipped."""
    specs = shipped_specs()
    members = list(drafts.workflow(name).tree())
    if not outcome.verdict.proven or any(
        specs.get(one.name, (None,))[0] != one.spec for one in members if drafts.latest(one.name)
    ):
        return False
    proofs = json.loads(shipped_proofs.read_text(encoding="utf-8")) if shipped_proofs.exists() else {}
    proofs[str(task)] = {
        "workflow": name,
        "hash": drafts.workflow(name).hash(),
        "verdict": asdict(outcome.verdict),
    }
    shipped_proofs.write_text(
        json.dumps(proofs, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return True


def improve(task: Task, drafts: Drafts, name: str) -> str:
    """Put the best failed try at task back as draft name, and say to a model how far it got and what made it worse.

    Returns "" when there is no earlier try. Tries last in the library, so a later session goes on from the best one."""
    tries = drafts.library.tries(str(task), name)
    for best in sorted(range(len(tries)), key=lambda i: (tries[i][1].rank(), i), reverse=True):
        try:
            drafts.go_back(tries[best][0])
            break
        except (KeyError, ValueError):
            continue
    else:
        return ""
    spec, verdict = tries[best]
    parts = [
        f"Your best draft so far is saved as {name}. Improve it; do not start again. View it, work out from the results below why it misses, "
        f"and patch it under the same name. Keep the nodes that work. If its method cannot reach the limit, replace only the nodes of that method.\n"
        f"Its results:\n{verdict.details()}"
    ]
    kept = set(tried(spec, 10**6).splitlines())
    for other, found in [one for i, one in enumerate(tries) if i != best and one[0] != spec][-3:]:
        changed = [line for line in tried(other, 10**6).splitlines() if line not in kept]
        parts.append(
            "Another version did no better. Its nodes that differ:\n"
            + ("\n".join(changed)[:1500] or "(only edges, inputs or outputs)")
            + f"\nIts results:\n{found.details()}"
        )
    return "\n\n".join(parts)
