import json

import pytest
from conftest import clean, workbench

from workflow_server.authoring import authoring
from workflow_server.authoring.proving import Outcome, improve, miss, prove
from workflow_server.library import library as library_module
from workflow_server.library.library import Drafts, Library, Verdict


class Judge:
    """A judge that gives the verdicts it was handed, in turn."""

    bench = "bench"

    def __init__(self, *verdicts):
        self.verdicts = list(verdicts)

    def __call__(self, task, book, name):
        assert book.workflow(name).problems() == []
        return self.verdicts.pop(0)


def chain(name, inner=None):
    nodes = {"wait": {"step": "wait", "with": {"seconds": 0}}}
    if inner:
        nodes["inner"] = {"workflow": inner}
    edges = (
        [["start", "wait"], ["wait", "inner"], ["inner", "end"]]
        if inner
        else [["start", "wait"], ["wait", "end"]]
    )
    return {"name": name, "description": f"{name} for the tests", "nodes": nodes, "edges": edges}


@pytest.fixture
def drafts(tmp_path):
    book = Drafts(Library(tmp_path / "library.db", seed=False))
    yield book
    book.close()
    book.library.close()


def test_the_library_takes_only_proven_workflows_and_drafts_see_them(drafts):
    with pytest.raises(ValueError, match="only proven"):
        drafts.library.create(chain("helper"))
    drafts.create(chain("helper"))
    drafts.create(chain("top", "helper"))
    assert drafts.library.all() == [] and drafts.proof("top") is None
    with pytest.raises(ValueError, match="not proven"):
        drafts.library.admit(drafts, "top", clean(clean_runs=2))
    assert drafts.library.admit(drafts, "top", clean()) == ["top", "helper"]
    assert [row["name"] for row in drafts.library.all()] == ["helper", "top"]
    assert (
        drafts.library.proof("helper")["via"] == "top"
        and "3/3 seeds passed, 3 of them" in drafts.library.proof("top")["found"]
    )
    assert [one["name"] for one in drafts.library.proven("tem_autofocus")] == ["top"]
    later = Drafts(drafts.library)
    assert [row["name"] for row in later.all()] == ["helper", "top"] and later.own("top") is None


def test_a_failed_try_is_kept_as_a_note_and_a_proven_workflow_that_fails_loses_its_proof(drafts):
    drafts.create(chain("top"))
    outcome = prove("tem_autofocus", drafts, "top", Judge(clean(passed=3, clean_runs=0)))
    assert outcome == Outcome(outcome.verdict) and drafts.library.all() == []
    tries = drafts.library.trials("tem_autofocus")
    assert (
        tries[0]["errors"] == ["it raised"]
        and "wait: step wait" in tries[0]["tried"]
        and "0 of them without a skill error" in tries[0]["found"]
    )
    assert prove("tem_autofocus", drafts, "top", Judge(clean())).admitted == ["top"]
    again = Drafts(drafts.library)
    assert prove("tem_autofocus", again, "top", Judge(clean(passed=2))).demoted == ["top"]
    assert drafts.library.latest("top") is None and len(drafts.library.trials("tem_autofocus")) == 2


def test_a_proven_workflow_that_others_use_keeps_its_version(drafts):
    drafts.create(chain("helper"))
    drafts.create(chain("top", "helper"))
    drafts.library.admit(drafts, "top", clean())
    changed = Drafts(drafts.library)
    changed.patch("helper", {"description": "a better helper"})
    changed.create(chain("second", "helper"))
    outcome = prove("eucentric_height", changed, "second", Judge(clean("eucentric_height")))
    assert "helper differs from the proven version that top use" in outcome.refused
    assert (
        drafts.library.latest("second") is None
        and drafts.library.latest("helper")["spec"]["description"] == "helper for the tests"
    )


def test_deleting_a_proven_workflow_in_drafts_only_hides_it_there(drafts):
    drafts.create(chain("top"))
    drafts.library.admit(drafts, "top", clean())
    fresh = Drafts(drafts.library)
    fresh.delete("top")
    assert fresh.latest("top") is None and fresh.all() == [] and drafts.library.latest("top")
    fresh.create(chain("top"))
    assert fresh.own("top")


def test_a_library_from_before_proofs_admits_the_shipped_workflows(tmp_path, monkeypatch):
    shipped = workbench()
    top = shipped.workflow("tem_autofocus")
    proofs = tmp_path / "proofs.json"
    monkeypatch.setattr(library_module, "shipped_proofs", proofs)
    found = {"workflow": "tem_autofocus", "hash": top.hash(), "verdict": vars(clean())}
    proofs.write_text(json.dumps({"tem_autofocus": found}))
    old = Library(tmp_path / "old.db")
    with old.db:
        old.db.execute("delete from proofs")
        old.db.execute("pragma user_version=0")
    old.close()
    book = Library(tmp_path / "old.db")
    assert book.latest("tem_autofocus")
    book.demote("tem_autofocus")
    book.close()
    assert Library(tmp_path / "old.db").latest("tem_autofocus") is None
    shipped.close()


def test_a_new_library_admits_shipped_workflows_whose_proof_still_matches(tmp_path, monkeypatch):
    shipped = workbench()
    top = shipped.workflow("tem_autofocus")
    proofs = tmp_path / "proofs.json"
    monkeypatch.setattr(library_module, "shipped_proofs", proofs)
    proofs.write_text(
        json.dumps(
            {"tem_autofocus": {"workflow": "tem_autofocus", "hash": top.hash(), "verdict": vars(clean())}}
        )
    )
    book = Library(tmp_path / "library.db")
    names = {row["name"] for row in book.all()}
    assert (
        "tem_autofocus" in names
        and {one.name for one in top.tree()} == names
        and "find_particles" not in names
    )
    book.demote("tem_autofocus")
    book.close()
    assert Library(tmp_path / "library.db").latest("tem_autofocus") is None, (
        "a workflow that lost its proof here is not admitted again"
    )
    proofs.write_text(
        json.dumps(
            {"tem_autofocus": {"workflow": "tem_autofocus", "hash": "0" * 64, "verdict": vars(clean())}}
        )
    )
    assert Library(":memory:").all() == []
    shipped.close()


def test_cards_say_what_is_proven_and_search_shows_failed_tries(drafts):
    drafts.create(chain("top"))
    drafts.create(chain("draft_only"))
    prove("tem_autofocus", drafts, "draft_only", Judge(clean(clean_runs=1)))
    drafts.library.admit(drafts, "top", clean())
    cards = {
        card["name"]: card
        for card in authoring.find(drafts, authoring_finder(drafts), "for the tests")["workflows"]
    }
    assert cards["top"]["tested"].startswith("as the skill for tem_autofocus: 3/3") and cards["draft_only"][
        "tested"
    ].startswith("a draft")
    assert (
        authoring.find(drafts, authoring_finder(drafts), "draft_only")["failed_tries"][0]["workflow"]
        == "draft_only"
    )


def authoring_finder(book):
    from workflow_server.library.search import Finder
    from workflow_server.settings import SearchSettings

    return Finder(book, SearchSettings(model=""))


def missed(*misses):
    """A verdict in which every seed failed, each this many times the limit from the goal."""
    return Verdict(
        "tem_autofocus",
        "bench",
        [
            {
                "seed": seed,
                "passed": False,
                "clean": False,
                "seconds": 5.0,
                "error": "",
                "miss": far,
                "measured": {"defocus_nm": 50 * far},
            }
            for seed, far in enumerate(misses, 1)
        ],
    )


def waits(name, seconds):
    spec = chain(name)
    spec["nodes"]["wait"]["with"]["seconds"] = seconds
    return spec


def test_the_next_try_improves_the_best_draft_and_not_the_last(drafts):
    assert improve("tem_autofocus", drafts, "top") == ""
    for seconds, verdict in ((0, missed(40, 40, 40)), (1, missed(2, 3, 2)), (2, missed(60, 60, 60))):
        if drafts.own("top"):
            drafts.patch("top", {"nodes": waits("top", seconds)["nodes"]})
        else:
            drafts.create(waits("top", seconds))
        prove("tem_autofocus", drafts, "top", Judge(verdict))
    text = improve("tem_autofocus", drafts, "top")
    assert drafts.own("top")["spec"] == waits("top", 1), (
        "the draft that came nearest is the one to go on from"
    )
    assert (
        "do not start again" in text
        and 'seed 2: FAILED, 3 times the limit, measured {"defocus_nm": 150}' in text
    )
    assert "did no better" in text and '"seconds": 2' in text and "60 times the limit" in text
    version = drafts.own("top")["version"]
    improve("tem_autofocus", drafts, "top")
    assert drafts.own("top")["version"] == version, "nothing is stored when the best draft is already there"


def test_a_later_session_goes_on_from_the_best_draft(drafts):
    drafts.create(waits("top", 1))
    prove("tem_autofocus", drafts, "top", Judge(missed(2, 2, 2)))
    later = Drafts(drafts.library)
    assert later.own("top") is None
    assert "2 times the limit" in improve("tem_autofocus", later, "top") and later.own("top")[
        "spec"
    ] == waits("top", 1)
    later.patch("top", {"nodes": waits("top", 0)["nodes"]})
    assert prove("tem_autofocus", later, "top", Judge(clean())).admitted == ["top"]
    assert drafts.library.latest("top")["spec"] == waits("top", 0)


def test_a_best_draft_that_lost_a_part_is_passed_over(drafts):
    drafts.create(chain("helper"))
    drafts.create(chain("top", "helper"))
    prove("tem_autofocus", drafts, "top", Judge(missed(2, 2, 2)))
    other = Drafts(drafts.library)
    other.create(waits("top", 1))
    prove("tem_autofocus", other, "top", Judge(missed(9, 9, 9)))
    later = Drafts(drafts.library)
    improve("tem_autofocus", later, "top")
    assert later.own("top")["spec"] == waits("top", 1)


def test_miss_is_the_error_as_a_multiple_of_the_limit():
    assert miss("center_c2_aperture", {"end": 0.34}) == 34
    assert (
        miss("find_particles", {"f1": 0.6}) == 1
        and miss("eucentric_height", {"end_um": -1.0}) == 2
        and miss("raster_count", {}) is None
    )


def test_the_results_say_when_nothing_was_moved():
    def verdict(*runs):
        return Verdict(
            "eucentric_height",
            "bench",
            [{"seed": 1, "passed": False, "clean": False, "error": "", "measured": run} for run in runs],
        )

    still, moved = {"start_um": 44.8, "end_um": 44.8}, {"start_um": 44.8, "end_um": 3.0}
    assert "restore list put it back" in verdict(still, still).details()
    assert (
        "restore" not in verdict(still, moved).details()
        and "restore" not in verdict({"defocus_nm": 5.0}).details()
    )
    tries = [
        Verdict(
            "eucentric_height",
            "bench",
            [{"seed": 1, "passed": False, "clean": False, "error": "", "miss": far, "measured": run}],
        )
        for far, run in ((90, still), (200, moved))
    ]
    assert tries[1].rank() > tries[0].rank(), "a draft that does nothing is not the one to improve"


def test_a_demotion_holds_when_a_library_with_proofs_is_upgraded(tmp_path, monkeypatch):
    top = workbench().workflow("tem_autofocus")
    proofs = tmp_path / "proofs.json"
    monkeypatch.setattr(library_module, "shipped_proofs", proofs)
    proofs.write_text(
        json.dumps(
            {"tem_autofocus": {"workflow": "tem_autofocus", "hash": top.hash(), "verdict": vars(clean())}}
        )
    )
    library = Library(tmp_path / "old.db")
    library.demote("tem_autofocus")
    with library.db:
        library.db.execute("pragma user_version=0")
        library.db.execute(
            "insert into proofs values(?,?,?,?,?,?,?)", ("other", "h", "other", "t", "b", "{}", 0)
        )
    assert library.rows("select 1 from proofs") and library.latest("tem_autofocus") is None
    library.close()
    again = Library(tmp_path / "old.db")
    assert again.latest("tem_autofocus") is None
    again.close()
