import json
import os
import sqlite3
import threading
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from .graph import SKILL, Entry, Shelf, entry, name_rule
from .roles import TextEnum
from .scope import plain
from .search import common, words
from .standalone import NodeKind, RunRecord, RunStatus, Spec

shipped = Path(__file__).parent / "workflows"
tables = """
create table if not exists versions(
  name text, version integer, hash text, spec text, guide text, author text, request text, created real, deleted integer default 0,
  primary key(name, version));
create table if not exists runs(
  run_id text primary key, workflow text, hash text, backend text, inputs text, outputs text, status text, error text,
  started real, seconds real, role_calls integer, trace text);
create table if not exists tools(name text primary key, server text, card text, seen real);
create table if not exists vectors(item text, model text, hash text, vector blob, primary key(item, model));
create table if not exists lessons(id integer primary key, workflow text, problem text, fix text, created real);
create index if not exists runs_by_workflow on runs(workflow, started);
"""
Row = dict[str, Any]


class Author(TextEnum):
    """Who wrote a version of a workflow."""
    SHIPPED = "shipped"
    AGENT = "agent"
    PERSON = "person"


def default_path() -> Path:
    return Path(os.environ.get("WORKFLOW_SERVER_DB") or Path.home() / ".workflow_server" / "workflows.db")


class Library:
    def __init__(self, path: str | Path | None = None, seed: bool = True) -> None:
        self.path = str(path or default_path())
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        with self.lock, self.db:
            self.db.execute("pragma journal_mode=wal")
            self.db.executescript(tables)
        if seed:
            self.seed()

    def close(self) -> None:
        self.db.close()

    def rows(self, query: str, values: tuple | list = ()) -> list[Row]:
        with self.lock:
            return [dict(row) for row in self.db.execute(query, values).fetchall()]

    def seed(self) -> None:
        specs = [(json.loads(path.read_text(encoding="utf-8")), path.with_suffix(".md")) for path in sorted(shipped.glob("*.json"))]
        book = Shelf({spec["name"]: spec for spec, _ in specs}, self)
        for spec, guide in specs:
            workflow = entry(spec, book).check()
            now = self.latest(spec["name"])
            text = guide.read_text(encoding="utf-8") if guide.exists() else ""
            removed = now is None and self.latest(spec["name"], 1)
            if now and now["author"] != Author.SHIPPED and self.is_shipped(spec["name"]):
                # A library made before shipped workflows were protected: move the patched version to a name of its own.
                try:
                    moved = self.fork(entry(now["spec"], self), now["guide"], Author(now["author"]), now["request"] or "")["name"]
                    note = f"its patched version is now {moved}"
                except (KeyError, ValueError) as problem:
                    note = f"its patched version could not be moved ({problem}); it stays in the version history"
                self._store(workflow, text, Author.SHIPPED, "")
                warnings.warn(f"{spec['name']} is shipped again as the repository has it; {note}", stacklevel=2)
            elif (now is None and not removed) or (now and now["author"] == Author.SHIPPED and (now["spec"] != workflow.spec or now["guide"] != text)):
                self._store(workflow, text, Author.SHIPPED, "")

    def latest(self, name: str, version: int | None = None) -> Row | None:
        query = "select * from versions where name=? " + ("and version=?" if version else "order by version desc limit 1")
        found = self.rows(query, (name, version) if version else (name,))
        if not found or (found[0]["deleted"] and not version):
            return None
        return {**found[0], "spec": json.loads(found[0]["spec"])}

    def spec(self, name: str) -> Spec | None:
        found = self.latest(name)
        return found["spec"] if found else None

    def workflow(self, name: str, version: int | None = None) -> Entry:
        found = self.latest(name, version)
        if not found:
            raise KeyError(f"there is no workflow {name!r}; workflows: {', '.join(s['name'] for s in self.all())}")
        return entry(found["spec"], self)

    def all(self) -> list[Row]:
        return [{**row, "spec": json.loads(row["spec"])} for row in self.rows(
            "select * from versions v where deleted=0 and version=(select max(version) from versions where name=v.name) order by name")]

    def record(self, name: str) -> dict[str, Any]:
        workflow_hash = self.workflow(name).hash()
        rows = self.rows("select status, seconds, backend from runs where workflow=? and hash=?", (name, workflow_hash))
        done = [r for r in rows if r["status"] == RunStatus.DONE]
        return {"hash": workflow_hash, "runs": len(rows), "finished": len(done), "backends": sorted({r["backend"] for r in rows}),
                "mean_seconds": round(sum(r["seconds"] for r in done) / len(done), 1) if done else None}

    def tool(self, name: str) -> Spec | None:
        found = self.rows("select card from tools where name=?", (name,))
        return json.loads(found[0]["card"]) if found else None

    def tools(self) -> dict[str, Spec]:
        return {row["name"]: json.loads(row["card"]) for row in self.rows("select name, card from tools order by name")}

    def save_tools(self, server: str, cards: dict[str, Spec]) -> None:
        with self.lock, self.db:
            self.db.execute("delete from tools where server=?", (server,))
            self.db.executemany("insert or replace into tools values(?,?,?,?)", [(name, server, json.dumps(card), time.time()) for name, card in cards.items()])

    def vectors(self, model: str) -> dict[str, tuple[str, np.ndarray]]:
        return {row["item"]: (row["hash"], np.frombuffer(row["vector"], np.float32)) for row in self.rows("select item, hash, vector from vectors where model=?", (model,))}

    def save_vectors(self, model: str, rows: list[tuple[str, str, bytes]]) -> None:
        with self.lock, self.db:
            self.db.executemany("insert or replace into vectors values(?,?,?,?)", [(item, model, text_hash, vector) for item, text_hash, vector in rows])

    def create(self, spec: Spec, guide: str = "", author: Author = Author.AGENT, request: str = "") -> dict[str, Any]:
        workflow = entry(spec, self)
        if self.latest(workflow.name):
            raise ValueError(f"there is already a workflow named {workflow.name}; patch it or choose another name")
        return self._store(workflow.check(), guide, author, request)

    def merged(self, name: str, changes: Spec | None = None) -> Spec:
        spec = self.spec(name)
        if not spec:
            raise KeyError(f"there is no workflow {name!r}")
        for key, value in (changes or {}).items():
            if key == "name" and value != name:
                raise ValueError("patch cannot rename a workflow; create a new one")
            if key in ("nodes", "inputs", "outputs", "answer") and isinstance(value, dict):
                merged = {**(spec.get(key) or {}), **value}
                spec[key] = {k: v for k, v in merged.items() if v is not None}
            elif value is None:
                spec.pop(key, None)
            else:
                spec[key] = value
        return spec

    def breaks(self, workflow: Entry) -> list[str]:
        book = Shelf({workflow.name: workflow.spec}, self)
        found = [(parent["name"], entry(parent["spec"], book).problems())
                 for parent in self.parents(workflow.name)]
        return [f"this change breaks the workflow {name}, which uses it: {bad[0]}" for name, bad in found if bad]

    def is_shipped(self, name: str) -> bool:
        """True when name is a workflow that comes with the repository (workflow_server/workflows)."""
        return bool(self.rows("select 1 from versions where name=? and author=? limit 1", (name, str(Author.SHIPPED))))

    def free_name(self, name: str) -> str:
        """The first name_2, name_3, ... that no workflow has ever used."""
        used = {row["name"] for row in self.rows("select distinct name from versions")}
        count = 2
        while True:
            made = f"{name[:60]}_{count}"
            if made not in used:
                return made
            count += 1

    def fork(self, workflow: Entry, guide: str, author: Author, request: str) -> dict[str, Any]:
        """Save a changed shipped workflow under a new name, so that the shipped one stays as the repository has it."""
        new = self.free_name(workflow.name)
        copy = entry({**workflow.spec, "name": new}, self).check()
        made = self._store(copy, guide, author, request)
        return {**made, "kept": workflow.name,
                "note": f"{workflow.name} is a shipped workflow, so it was not changed; this version was saved as {new}. Run {new}"}

    def patch(self, name: str, changes: Spec | None = None, guide: str | None = None, author: Author = Author.AGENT, request: str = "") -> dict[str, Any]:
        workflow = entry(self.merged(name, changes), self).check()
        now = self.latest(name)
        text = now["guide"] if guide is None else guide
        if workflow.spec == now["spec"] and text == now["guide"] and not changes:
            raise ValueError("the patch changes nothing")
        if author != Author.SHIPPED and self.is_shipped(name):
            return self.fork(workflow, text, author, request)
        for problem in self.breaks(workflow):
            raise ValueError(problem)
        return self._store(workflow, text, author, request)

    def parents(self, name: str) -> list[Row]:
        return [row for row in self.all() if name in (row["spec"].get("tools") or [])
                or any(name in (node.get(NodeKind.WORKFLOW), node.get(NodeKind.AGENT), node.get(SKILL)) for node in (row["spec"].get("nodes") or {}).values())]

    def delete(self, name: str) -> dict[str, Any]:
        if not self.latest(name):
            raise KeyError(f"there is no workflow {name!r}")
        users = [row["name"] for row in self.parents(name)]
        if users:
            raise ValueError(f"{name} is used by {', '.join(users)}")
        with self.lock, self.db:
            self.db.execute("update versions set deleted=1 where name=? and version=(select max(version) from versions where name=?)", (name, name))
        return {"name": name, "deleted": True}

    def _store(self, workflow: Entry, guide: str, author: Author, request: str) -> dict[str, Any]:
        if not name_rule.match(workflow.name):
            raise ValueError("bad name")
        if len(guide) > 100_000:
            raise ValueError("the guide may have at most 100000 characters")
        with self.lock, self.db:
            last = self.db.execute("select coalesce(max(version), 0) from versions where name=?", (workflow.name,)).fetchone()[0]
            made = {"name": workflow.name, "version": last + 1, "hash": workflow.hash()}
            self.db.execute("insert into versions values(?,?,?,?,?,?,?,?,0)",
                            (workflow.name, last + 1, made["hash"], json.dumps(workflow.spec), guide, author, request, time.time()))
        return made

    def save_run(self, record: RunRecord) -> None:
        values = [record["run_id"], record["workflow"], record["hash"], record["backend"], json.dumps(plain(record["inputs"], None)),
                  json.dumps(plain(record["outputs"], None)), record["status"], record["error"], record["started"],
                  record.get("seconds"), record.get("role_calls"), json.dumps(record.get("trace", []))]
        with self.lock, self.db:
            self.db.execute(f"insert or replace into runs values({','.join('?' * len(values))})", values)

    def runs(self, workflow: str | None = None, limit: int = 20) -> list[Row]:
        query = "select run_id, workflow, hash, backend, inputs, outputs, status, error, started, seconds, role_calls from runs "
        found = self.rows(query + ("where workflow=? " if workflow else "") + "order by started desc limit ?", (workflow, limit) if workflow else (limit,))
        return [{**row, "inputs": json.loads(row["inputs"]), "outputs": json.loads(row["outputs"])} for row in found]

    def run_record(self, run_id: str) -> Row:
        found = self.rows("select * from runs where run_id=?", (run_id,))
        if not found:
            raise KeyError(f"there is no run {run_id!r}")
        return {**found[0], **{key: json.loads(found[0][key]) for key in ("inputs", "outputs", "trace")}}

    def add_lesson(self, workflow: str, problem: str, fix: str) -> None:
        if not problem.strip() or not fix.strip():
            raise ValueError("a lesson needs a problem and the fix that a run confirmed")
        with self.lock, self.db:
            self.db.execute("insert into lessons(workflow, problem, fix, created) values(?,?,?,?)", (workflow, problem, fix, time.time()))

    def lessons(self, workflow: str = "", text: str = "") -> list[Row]:

        found = self.rows("select workflow, problem, fix from lessons where ?='' or workflow=? order by id desc", (workflow, workflow))
        wanted = set(words(text)) - common
        return [row for row in found if not wanted or wanted & set(words(" ".join(row.values())))][:10]
