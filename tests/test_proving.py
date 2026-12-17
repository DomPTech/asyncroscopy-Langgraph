import json

import pytest
from conftest import clean, workbench

from workflow_server.authoring.proving import improve, miss, prove
from workflow_server.library import library as library_module
from workflow_server.library.library import Drafts, Library, Verdict


class Judge:
    """A judge that gives the verdicts it was handed, in turn."""

    bench = "bench"

    def __init__(self, *verdicts):
        self.verdicts = list(verdicts)

    def __call__(self, task, book, name):
        return self.verdicts.pop(0)


def chain(name, inner=None, seconds=0):
    nodes = {"wait": {"step": "wait", "with": {"seconds": seconds}}}
    edges = [["start", "wait"], ["wait", "end"]]
    if inner:
        nodes["inner"] = {"workflow": inner}
        edges = [["start", "wait"], ["wait", "inner"], ["inner", "end"]]
    return {"name": name, "description": f"{name} for the tests", "nodes": nodes, "edges": edges}


def missed(*misses):
    """A verdict in which every seed failed, each this many times the limit from the goal."""
    runs = [
        {"seed": seed, "passed": False, "clean": False, "seconds": 5.0, "error": "", "miss": far}
        for seed, far in enumerate(misses, 1)
    ]
    return Verdict("tem_autofocus", "bench", runs)


@pytest.fixture
def drafts(tmp_path):
    book = Drafts(Library(tmp_path / "library.db", seed=False))
    yield book
    book.close()
    book.library.close()


def test_the_library_takes_only_proven_workflows(drafts):
    with pytest.raises(ValueError, match="only proven"):
        drafts.library.create(chain("helper"))
    drafts.create(chain("helper"))
    drafts.create(chain("top", "helper"))
    with pytest.raises(ValueError, match="not proven"):
        drafts.library.admit(drafts, "top", clean(clean_runs=2))
    assert drafts.library.admit(drafts, "top", clean()) == ["top", "helper"]
    assert drafts.library.proof("helper")["via"] == "top"
    assert [row["name"] for row in Drafts(drafts.library).all()] == ["helper", "top"]


def test_a_failed_try_is_noted_and_a_failing_proven_workflow_is_demoted(drafts):
    drafts.create(chain("top"))
    assert not prove("tem_autofocus", drafts, "top", Judge(clean(clean_runs=0))).admitted
    assert drafts.library.all() == [] and drafts.library.trials("tem_autofocus")[0]["errors"] == ["it raised"]
    assert prove("tem_autofocus", drafts, "top", Judge(clean())).admitted == ["top"]
    again = Drafts(drafts.library)
    assert prove("tem_autofocus", again, "top", Judge(clean(passed=2))).demoted == ["top"]
    assert drafts.library.latest("top") is None


def test_shipped_workflows_are_admitted_while_their_proof_matches(tmp_path, monkeypatch):
    shipped = workbench()
    top = shipped.workflow("tem_autofocus")
    proofs = tmp_path / "proofs.json"
    monkeypatch.setattr(library_module, "shipped_proofs", proofs)

    def ship(digest):
        found = {"workflow": "tem_autofocus", "hash": digest, "verdict": vars(clean())}
        proofs.write_text(json.dumps({"tem_autofocus": found}))

    ship(top.hash())
    book = Library(tmp_path / "library.db")
    assert {row["name"] for row in book.all()} == {one.name for one in top.tree()}
    book.demote("tem_autofocus")
    book.close()
    assert Library(tmp_path / "library.db").latest("tem_autofocus") is None, "a demotion holds"
    ship("0" * 64)
    assert Library(":memory:").all() == []
    shipped.close()


def test_the_next_try_goes_on_from_the_best_draft(drafts):
    assert improve("tem_autofocus", drafts, "top") == ""
    for seconds, verdict in ((0, missed(40, 40, 40)), (1, missed(2, 3, 2)), (2, missed(60, 60, 60))):
        if drafts.own("top"):
            drafts.patch("top", {"nodes": chain("top", seconds=seconds)["nodes"]})
        else:
            drafts.create(chain("top", seconds=seconds))
        prove("tem_autofocus", drafts, "top", Judge(verdict))
    text = improve("tem_autofocus", drafts, "top")
    assert drafts.own("top")["spec"] == chain("top", seconds=1)
    assert "do not start again" in text and "did no better" in text and "60 times the limit" in text


def test_miss_and_rank_judge_how_near_a_try_came():
    assert miss("center_c2_aperture", {"end": 0.34}) == 34 and miss("eucentric_height", {"end_um": -1.0}) == 2
    assert miss("raster_count", {}) is None
    still, moved = {"start_um": 44.8, "end_um": 44.8}, {"start_um": 44.8, "end_um": 3.0}
    tries = [
        Verdict(
            "eucentric_height",
            "bench",
            [{"seed": 1, "passed": False, "clean": False, "error": "", "miss": far, "measured": run}],
        )
        for far, run in ((90, still), (200, moved))
    ]
    assert "restore list put it back" in tries[0].details()
    assert tries[1].rank() > tries[0].rank(), "a draft that does nothing is not the one to improve"
