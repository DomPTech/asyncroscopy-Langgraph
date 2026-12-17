"""Receipts for scored challenge runs: a folder with the scorer's raw output, the skill that ran, its provenance,
a README made only from those JSON files, and an RO-Crate with the SHA-256 of every file.

verify recomputes all of it, so a receipt edited by hand fails its check.
"""

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from .challenge import Task

SCORER_KEYS = ("score", "success_rate", "mean_seconds", "runs")
FILES = ("scorer_output.json", "skill.py", "provenance.json", "README.md")
CRATE = "ro-crate-metadata.json"
Receipt = dict[str, Any]


def sha256_of(path: Path) -> str:
    """The SHA-256 of a file, in hex."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commit_of(folder: Path) -> dict[str, Any]:
    """The git commit of a folder, and whether it had changes that are not committed."""

    def git(*args: str) -> str:
        """The output of one git command in folder."""
        return subprocess.run(
            ["git", "-C", str(folder), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_changes": None}


def dumped(value: Any) -> str:
    """value as sorted, indented JSON with a newline at the end."""
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def readme(scored: Receipt, provenance: Receipt) -> str:
    """The README, made only from the scorer output and the provenance."""
    runs = scored["runs"]
    details = sorted({key for run in runs for key in run} - {"seed", "ok", "seconds", "error"})
    lines = [
        f"# {provenance['task']}: score {scored['score']:.4f}",
        "",
        f"Scored by the organisers' scorer (`mlm3.skills.evaluate`) on seeds {', '.join(map(str, provenance['seeds']))}.",
        f"{sum(run['ok'] for run in runs)} of {len(runs)} seeds passed. Mean time {scored['mean_seconds']:.1f} s. "
        f"Score = success rate / (1 + mean seconds / 300).",
        "",
        "| Seed | Passed | Seconds | Skill error | " + " | ".join(details) + " |",
        "|---|---|---|---|" + "---|" * len(details),
    ]
    for run in runs:
        values = [
            f"{run[key]:.4g}" if isinstance(run.get(key), float) else str(run.get(key, "")) for key in details
        ]
        lines.append(
            f"| {run['seed']} | {'yes' if run['ok'] else 'no'} | {run['seconds']} | {run['error'] or ''} | "
            + " | ".join(values)
            + " |"
        )
    lines += [
        "",
        "## Where this came from",
        "",
        f"- Workflow `{provenance['workflow']}`, exported as `skill.py` with SHA-256 `{provenance['export_hash']}`.",
        f"- This repository at commit `{provenance['workflow_server']['commit']}`"
        + (
            " with changes that were not committed."
            if provenance["workflow_server"]["uncommitted_changes"]
            else "."
        ),
        f"- MLM3_Challenges at commit `{provenance['challenges']['commit']}`.",
        f"- Instrument: AutoScript at `{provenance['autoscript']}`. Python {provenance['python']}. Scored at {provenance['scored_at']}.",
        "",
        "Every file is listed with its SHA-256 in `ro-crate-metadata.json`. Check this folder with "
        "`python -m workflow_server verify-receipt <folder>`.",
        "",
    ]
    return "\n".join(lines)


def crate(folder: Path, provenance: Receipt) -> Receipt:
    """A Workflow Run RO-Crate: the run is a CreateAction whose instrument is the skill and whose result is the scorer output."""
    files = [
        {
            "@id": name,
            "@type": "File",
            "sha256": sha256_of(folder / name),
            "contentSize": (folder / name).stat().st_size,
        }
        for name in FILES
    ]
    return {
        "@context": "https://w3id.org/ro/crate/1.1/context",
        "@graph": [
            {
                "@id": CRATE,
                "@type": "CreativeWork",
                "about": {"@id": "./"},
                "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
            },
            {
                "@id": "./",
                "@type": "Dataset",
                "name": f"{provenance['task']} scored on seeds {provenance['seeds']}",
                "datePublished": provenance["scored_at"],
                "hasPart": [{"@id": name} for name in FILES],
                "mentions": {"@id": "#run"},
            },
            {
                "@id": "#run",
                "@type": "CreateAction",
                "name": f"Score {provenance['task']}",
                "endTime": provenance["scored_at"],
                "instrument": {"@id": "skill.py"},
                "object": [{"@id": "provenance.json"}],
                "result": [{"@id": "scorer_output.json"}],
            },
            *files,
        ],
    }


def write(
    folder: str | Path,
    task: Task | str,
    scored: Receipt,
    skill_file: str | Path,
    workflow: str,
    export_hash: str,
    seeds: list[int],
    challenges: str | Path,
    autoscript: str,
) -> Path:
    """Write a receipt from what the scorer returned for one task. Only the scorer's own keys are kept."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    raw = {key: scored[key] for key in SCORER_KEYS}
    provenance = {
        "task": str(Task(task)),
        "seeds": list(seeds),
        "workflow": workflow,
        "export_hash": export_hash,
        "autoscript": autoscript,
        "workflow_server": commit_of(Path(__file__).resolve().parents[2]),
        "challenges": commit_of(Path(challenges)),
        "python": platform.python_version(),
        "scored_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (folder / "scorer_output.json").write_text(dumped(raw), encoding="utf-8")
    (folder / "skill.py").write_bytes(Path(skill_file).read_bytes())
    (folder / "provenance.json").write_text(dumped(provenance), encoding="utf-8")
    (folder / "README.md").write_text(readme(raw, provenance), encoding="utf-8")
    (folder / CRATE).write_text(dumped(crate(folder, provenance)), encoding="utf-8")
    return folder


def verify(folder: str | Path) -> list[str]:
    """Every way the receipt differs from what its own files say. An empty list means the receipt checks out."""
    folder, problems = Path(folder), []
    missing = [name for name in (*FILES, CRATE) if not (folder / name).is_file()]
    if missing:
        return [f"missing {', '.join(missing)}"]
    listed = {
        part["@id"]: part
        for part in json.loads((folder / CRATE).read_text(encoding="utf-8"))["@graph"]
        if part.get("@type") == "File"
    }
    for name in FILES:
        if name not in listed:
            problems.append(f"{name} is not listed in {CRATE}")
        elif listed[name]["sha256"] != sha256_of(folder / name):
            problems.append(f"{name} changed after the receipt was written")
    scored = json.loads((folder / "scorer_output.json").read_text(encoding="utf-8"))
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    if sha256_of(folder / "skill.py") != provenance["export_hash"]:
        problems.append("skill.py is not the exported skill named by export_hash")
    runs = scored["runs"]
    if [run["seed"] for run in runs] != provenance["seeds"]:
        problems.append("the runs are not the seeds in provenance.json")
    if any(seed >= 101 for seed in provenance["seeds"]):
        problems.append("holdout seeds 101-105 must not be scored here")
    rate = sum(bool(run["ok"]) for run in runs) / len(runs)
    mean = sum(run["seconds"] for run in runs) / len(runs)
    for key, value in (("success_rate", rate), ("mean_seconds", mean), ("score", rate / (1 + mean / 300.0))):
        if abs(scored[key] - value) > 1e-9:
            problems.append(f"{key} is {scored[key]}, but the runs give {value}")
    if (folder / "README.md").read_text(encoding="utf-8") != readme(scored, provenance):
        problems.append("README.md is not what scorer_output.json and provenance.json give")
    return problems
