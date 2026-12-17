"""Devlog of the factory.

For each development run and task: the number of iterations and LLM calls, the tokens, the twin time, and which
attempts failed and why, with a summary table per task (iterations, LLM calls, twin time, final success rate).

A run of the factory gets its own folder, `<log dir>/<run id>/` (by default `benchmarks/logs/factory/<run id>/`):
- run.json: the setup of the run: the model (name, URL, API or local), the scorer, the seeds and the budget.
- events.jsonl: one line per stage as it happens, so a run that stops half way still leaves its log.
- <task>.json: the whole campaign of one task, as the factory recorded it.
- <task>.md: one row per attempt, with why each one failed.
- SUMMARY.md: one row per task.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[1]))
from workflow_server.authoring.proving import limits  # noqa: E402

Record = dict[str, Any]


class DevelopmentLog:
    """The log of one run of the factory, in its own folder."""

    def __init__(self, folder: str | Path, setup: Record, run_id: str = "") -> None:
        """Make the run's folder in folder, named run_id or the time, and write the setup to the run JSON file"""
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.folder = Path(folder) / self.run_id
        self.folder.mkdir(parents=True, exist_ok=True)
        self.setup = {"run_id": self.run_id, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **setup}
        write_json(self.folder / "run.json", self.setup)

    def event(self, task: str, stage: str, **facts: Any) -> None:
        """Add one line for a stage of a task. A failed write never stops the factory."""
        line = {"time": round(time.time(), 3), "task": str(task), "stage": stage, **facts}
        try:
            with (self.folder / "events.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(line, default=str) + "\n")
        except OSError as problem:
            print(f"the development log in {self.folder} was not written: {problem}", file=sys.stderr)

    def campaign(self, record: Record) -> None:
        """Keep the record of one task's campaign, and write its page and the summary again."""
        task = str(record["task"])
        write_json(self.folder / f"{task}.json", record)
        (self.folder / f"{task}.md").write_text(task_page(record, self.setup), encoding="utf-8")
        records = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(self.folder.glob("*.json"))
            if path.name != "run.json"
        ]
        (self.folder / "SUMMARY.md").write_text(summary_page(records, self.setup), encoding="utf-8")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")


def measured(task: str, case: Record) -> str:
    """What the scorer measured on one seed, against the task's limit."""
    try:
        key, limit = limits[task]
    except (KeyError, ValueError):
        return ""
    try:
        result = json.loads(case.get("result") or "{}")
    except (TypeError, ValueError):
        return ""
    if result.get(key) is None:
        return ""
    value = result[key]
    shown = f"{value:.4g}" if isinstance(value, (int, float)) else str(value)
    sign = ">=" if key == "f1" else "<="
    return f"{key} {shown} (needs {sign} {1 - limit if key == 'f1' else limit:g})"


def why_failed(task: str, entry: Record) -> str:
    if entry.get("validation_problems"):
        return "invalid: " + "; ".join(str(p) for p in entry["validation_problems"])[:400]
    if entry.get("infrastructure_error"):
        return "infrastructure: " + str(entry["infrastructure_error"])[:400]
    cases = entry.get("development") or []
    if not cases:
        return "not scored"
    reasons = []
    for case in cases:
        if case.get("passed"):
            continue
        said = case.get("error") or measured(task, case) or "failed the check"
        reasons.append(f"seed {case.get('seed')}: {str(said)[:160]}")
    return "; ".join(reasons)


def passed(cases: list[Record] | None) -> str:
    """Seeds passed like "3/5" or a dash when nothing was scored"""
    if not cases:
        return "–"
    return f"{sum(bool(c.get('passed')) for c in cases)}/{len(cases)}"


def number(value: Any) -> str:
    """A value for a table: integers with thousands separators, floats short, a dash when missing."""
    if value is None or value == "":
        return "–"
    return (
        f"{value:,}" if isinstance(value, int) else f"{value:g}" if isinstance(value, float) else str(value)
    )


def cell(text: str) -> str:
    """Text that fits in one Markdown table cell: pipes escaped, newlines removed."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def totals(record: Record) -> Record:
    """The totals of a campaign: the recorded ones, or added up from its attempts for older records."""
    history = record.get("history") or []
    found = dict(record.get("totals") or {})
    found.setdefault("candidates", len(history))
    for key in ("model_calls", "tokens_read", "tokens_written", "tool_calls"):
        found.setdefault(key, sum(h.get(key) or 0 for h in history))
    found.setdefault("author_seconds", round(sum(h.get("seconds") or 0 for h in history), 1))
    found.setdefault(
        "twin_seconds",
        round(
            sum(h.get("twin_seconds") or 0 for h in history) + (record.get("holdout_twin_seconds") or 0), 1
        ),
    )
    return found


def final_rate(record: Record) -> str:
    """The success rate of the candidate the campaign ended with: on the holdout if it got there, else its best development."""
    if record.get("holdout"):
        return f"{passed(record['holdout'])} holdout"
    scored = [h for h in record.get("history") or [] if h.get("development")]
    if not scored:
        return "0 (none scored)"
    best = max(scored, key=lambda h: sum(bool(c.get("passed")) for c in h["development"]))
    return f"{passed(best['development'])} development (best: {best.get('name', '?')})"


def task_page(record: Record, setup: Record) -> str:
    """MD page of one task holding totals, one row per attempt, the holdout and the model's reports"""
    task = str(record["task"])
    found = totals(record)
    history = record.get("history") or []
    lines = [
        f"# {task}: development log",
        "",
        f"Run `{setup.get('run_id', '')}`, model {model_line(setup)}.",
        "",
        f"- Status: **{record.get('status', '')}**",
        f"- Iterations (candidates): {found['candidates']}",
        f"- LLM calls: {number(found['model_calls'])}; tokens read {number(found['tokens_read'])}, written {number(found['tokens_written'])}",
        f"- Twin time: {number(found['twin_seconds'])} s; model time: {number(found['author_seconds'])} s",
        f"- Final success rate: {final_rate(record)}",
    ]
    if record.get("frozen"):
        lines.append(f"- Frozen file: `{record['frozen']}`")
    if record.get("problems") and record.get("status") == "infrastructure_error":
        lines.append(f"- Stopped by: {cell('; '.join(map(str, record['problems'])))}")
    lines += [
        "",
        "| # | Candidate | LLM calls | Tokens read | Tokens written | Tool calls | Model s | Twin s | Development | Why it failed |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in history:
        ok = entry.get("development") and all(c.get("passed") for c in entry["development"])
        lines.append(
            "| "
            + " | ".join(
                [
                    number(entry.get("attempt")),
                    f"`{entry.get('name', '')}`",
                    number(entry.get("model_calls")),
                    number(entry.get("tokens_read")),
                    number(entry.get("tokens_written")),
                    number(entry.get("tool_calls")),
                    number(entry.get("seconds")),
                    number(entry.get("twin_seconds")),
                    passed(entry.get("development")),
                    "passed every seed" if ok else cell(why_failed(task, entry)),
                ]
            )
            + " |"
        )
    if record.get("holdout"):
        lines += [
            "",
            "## Holdout, scored once on the frozen file",
            "",
            "| Seed | Passed | Seconds | Measured | Error |",
            "|---|---|---|---|---|",
        ]
        for case in record["holdout"]:
            lines.append(
                f"| {case.get('seed')} | {'yes' if case.get('passed') else 'no'} | {number(case.get('seconds'))} | "
                f"{cell(measured(task, case))} | {cell(case.get('error') or '')} |"
            )
    lines += ["", "## What the model reported for each attempt", ""]
    for entry in history:
        lines.append(f"- **{entry.get('name', '')}**: {cell(entry.get('summary') or '–')}")
    return "\n".join(lines) + "\n"


def summary_page(records: list[Record], setup: Record) -> str:
    """The Markdown summary of a run: one row per task, the table the challenge asks for."""
    lines = [
        "# Factory development log: summary",
        "",
        f"Run `{setup.get('run_id', '')}`, started {setup.get('started', '')}, model {model_line(setup)}.",
        f"Development seeds {setup.get('development_seeds', '–')}, holdout seeds {setup.get('holdout_seeds', '–')}, "
        f"at most {setup.get('attempts', '–')} candidates per task.",
        "",
        "| Task | Status | Iterations | LLM calls | Tokens read | Tokens written | Twin time (s) | Model time (s) | Final success rate |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for record in sorted(records, key=lambda r: str(r.get("task"))):
        found = totals(record)
        lines.append(
            f"| {record.get('task')} | {record.get('status', '')} | {found['candidates']} | {number(found['model_calls'])} | "
            f"{number(found['tokens_read'])} | {number(found['tokens_written'])} | {number(found['twin_seconds'])} | "
            f"{number(found['author_seconds'])} | {final_rate(record)} |"
        )
    lines += [
        "",
        "Each task's page (`<task>.md`) lists every attempt and why it failed. The JSON files hold the full records.",
    ]
    return "\n".join(lines) + "\n"


def model_line(setup: Record) -> str:
    """The model info, for exmaple `gemma4:31b` (Ollama, local, http://127.0.0.1:11434)"""
    model = setup.get("model") or "unknown"
    where = setup.get("api") or ""
    url = setup.get("url") or ""
    shown = ", ".join(part for part in (where, url) if part)
    return f"`{model}`" + (f" ({shown})" if shown else "")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write the development log from campaign records the factory wrote."
    )
    parser.add_argument(
        "records", nargs="+", help="campaign records, <task>.json, from the factory's --out folder"
    )
    parser.add_argument("--out", required=True, help="folder for the log")
    parser.add_argument("--model", default="", help="the model the run used, if the records do not say")
    parser.add_argument("--url", default="")
    options = parser.parse_args()
    records = [json.loads(Path(path).read_text(encoding="utf-8")) for path in options.records]
    setup = next((r["setup"] for r in records if r.get("setup")), {}) or {
        "model": options.model,
        "url": options.url,
    }
    folder = Path(options.out)
    log = DevelopmentLog(folder.parent, setup, run_id=folder.name)
    for record in records:
        log.campaign(record)
    print(f"wrote {log.folder}")


if __name__ == "__main__":
    main()
