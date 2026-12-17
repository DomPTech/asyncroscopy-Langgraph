"""Benches: each run keeps which twin or microscope it ran on, and a person can mark a run as checked."""

import pytest

from workflow_server.authoring import authoring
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
