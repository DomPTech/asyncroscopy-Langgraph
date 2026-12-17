"""Benches: each run keeps which twin or microscope it ran on, and a person can mark a run as checked."""

import json
import sqlite3

import pytest

from workflow_server.__main__ import main
from workflow_server.authoring import authoring
from workflow_server.core.roles import roles
from workflow_server.library.library import Drafts, Library
from workflow_server.library.search import Finder
from workflow_server.settings import SearchSettings, from_raw


def ran(library, scope, bench):
    scope.bench = bench
    record = library.workflow("contrast_sweep").run(scope)
    library.save_run(record)
    return record


def test_a_server_names_its_bench_and_notes():
    spectra, twin = from_raw(
        {
            "servers": {
                "spectra": {
                    "url": "http://127.0.0.1:8000/mcp",
                    "bench": "spectra-300",
                    "notes": " tilt 2 degrees ",
                },
                "twin": {"autoscript": "127.0.0.1:7544"},
            }
        }
    ).servers
    assert (spectra.bench, spectra.notes, twin.bench, twin.notes) == (
        "spectra-300",
        "tilt 2 degrees",
        "twin",
        "",
    )
    with pytest.raises(ValueError, match="bench 'Spectra 300'"):
        from_raw({"servers": {"spectra": {"url": "http://127.0.0.1:8000/mcp", "bench": "Spectra 300"}}})


def test_runs_are_counted_per_bench_and_a_person_checks_one(library, sweep, scope):
    authoring.manage(library, "create", "", sweep)
    ran(library, scope, "edmore-twin")
    good = ran(library, scope, "spectra-300")
    scope.fail_on = "acquire.image"
    bad = ran(library, scope, "spectra-300")
    assert bad["bench"] == "spectra-300"
    with pytest.raises(ValueError, match="only a run that finished"):
        library.check_run(bad["run_id"], "Ada")
    with pytest.raises(ValueError, match="name of the person"):
        library.check_run(good["run_id"], " ")
    assert library.check_run(good["run_id"], "Ada", "Au and C seen")["checked"] == "Ada: Au and C seen"
    assert library.record("contrast_sweep")["benches"] == {
        "edmore-twin": {"runs": 1, "finished": 1, "checked": 0},
        "spectra-300": {"runs": 2, "finished": 1, "checked": 1},
    }
    words = Finder(library, SearchSettings(model=""))
    card = authoring.find(library, words, "focus", "workflow")["workflows"][0]
    assert card["tested"].startswith(
        "a draft: 1 of 1 runs finished on edmore-twin; 1 of 2 runs finished on spectra-300, 1 checked by a person"
    )
    shown = authoring.view(library, "contrast_sweep", "runs")["runs"]
    assert {(run["bench"], run["checked"]) for run in shown} == {
        ("edmore-twin", ""),
        ("spectra-300", "Ada: Au and C seen"),
        ("spectra-300", ""),
    }


def test_search_says_what_the_config_notes_about_this_microscope(library, sweep):
    authoring.manage(library, "create", "", sweep)
    words = Finder(library, SearchSettings(model=""))
    here = {
        "roles": set(roles),
        "tools": set(),
        "model": False,
        "bench": "spectra-300",
        "notes": "tilt 2 degrees",
    }
    assert (
        authoring.find(library, words, "focus", here=here)["this_microscope"] == "spectra-300: tilt 2 degrees"
    )
    assert authoring.find(library, None, here=here)["this_microscope"] == "spectra-300: tilt 2 degrees"
    assert "this_microscope" not in authoring.find(library, words, "focus", here={**here, "notes": ""})


def test_an_old_library_file_gets_the_new_run_columns(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(
        """create table runs(run_id text primary key, workflow text, hash text, backend text, inputs text, outputs text,
          status text, error text, started real, seconds real, role_calls integer, trace text);
        insert into runs values('r', 'a', 'h', 'direct', '{}', '{}', 'done', '', 0, 1, 0, '[]');"""
    )
    old.commit()
    old.close()
    book = Library(path, seed=False)
    assert (book.runs()[0]["bench"], book.runs()[0]["checked"]) == ("", "")
    book.close()
    Library(path, seed=False).close()


def test_the_command_line_checks_a_run(tmp_path, sweep, scope, capsys):
    database = str(tmp_path / "cli.db")
    book = Library(database, seed=False)
    drafts = Drafts(book)
    drafts.create(sweep)
    scope.bench = "spectra-300"
    record = drafts.workflow("contrast_sweep").run(scope)
    book.save_run(record)
    drafts.close()
    book.close()
    assert main(["--db", database, "check", record["run_id"], "--by", "Ada", "--note", "Au seen"]) == 0
    assert json.loads(capsys.readouterr().out) | {"hash": ""} == {
        "run_id": record["run_id"],
        "workflow": "contrast_sweep",
        "hash": "",
        "bench": "spectra-300",
        "checked": "Ada: Au seen",
    }
    assert main(["--db", database, "check", "nothing", "--by", "Ada"]) == 1
