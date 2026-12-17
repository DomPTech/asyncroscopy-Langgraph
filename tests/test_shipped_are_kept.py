"""Option C: an agent never changes a shipped workflow; a patch of it is saved under a new name.

Agents write in Drafts, because the library holds only proven workflows."""

import warnings

import pytest

from workflow_server.authoring import authoring
from workflow_server.library import library as library_module
from workflow_server.library.library import Author, Drafts, Library


@pytest.fixture
def book(tmp_path):
    shelf = Drafts(Library(tmp_path / "w.db", seed=False), tmp_path / "w.drafts.db", shipped=True)
    yield shelf
    shelf.close()
    shelf.library.close()


def test_a_patch_of_a_shipped_workflow_gets_a_new_name(book):
    before = book.latest("light_field")
    reply = authoring.manage(
        book, "patch", "light_field", {"description": "patched by an agent"}, reason="test"
    )
    assert reply["ok"] and reply["name"] == "light_field_2" and reply["kept"] == "light_field"
    assert (
        book.latest("light_field")["spec"] == before["spec"]
        and book.latest("light_field")["author"] == Author.SHIPPED
    )
    assert book.latest("light_field_2")["spec"]["description"] == "patched by an agent"
    again = authoring.manage(book, "patch", "light_field_2", {"description": "patched twice"}, reason="test")
    assert again["ok"] and again["name"] == "light_field_2" and again["version"] == 2


def test_an_agent_cannot_delete_a_shipped_workflow(book):
    reply = authoring.manage(book, "delete", "light_field")
    assert not reply["ok"] and "shipped" in reply["problems"][0] and book.latest("light_field")


def test_python_can_still_take_a_shipped_workflow_out(book):
    def take_out(name):
        for user in book.parents(name):
            take_out(user["name"])
        book.delete(name)

    take_out("tem_autofocus")
    assert book.latest("tem_autofocus") is None and book.latest("focus_until_good") is None


def test_old_drafts_get_their_shipped_workflow_back(tmp_path):
    library, path = Library(":memory:", seed=False), tmp_path / "old.drafts.db"
    old = Drafts(library, path, shipped=True)
    spec = {**old.latest("light_field")["spec"], "description": "an agent's version"}
    old._store(library_module.entry(spec, old), "", Author.AGENT, "before option C")
    old.close()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        book = Drafts(library, path, shipped=True)
    shipped = library_module.shipped_specs()["light_field"][0]
    assert (
        book.latest("light_field")["spec"] == shipped
        and book.latest("light_field")["author"] == Author.SHIPPED
    )
    assert book.latest("light_field_2")["spec"]["description"] == "an agent's version"
    assert any("light_field_2" in str(w.message) for w in caught)
    book.close()


def test_every_shipped_proof_still_matches_its_workflow():
    import json

    source = Drafts(Library(":memory:", seed=False), shipped=True)
    proofs = json.loads(library_module.shipped_proofs.read_text(encoding="utf-8"))
    stale = [
        found["workflow"]
        for found in proofs.values()
        if source.workflow(found["workflow"]).hash() != found["hash"]
    ]
    source.close()
    assert not stale, f"prove these again on the twin, or undo the change: {stale}"


def test_the_served_drafts_keep_one_version_of_each_shipped_workflow(tmp_path):
    counts = []
    for _ in range(2):
        library = Library(tmp_path / "w.db", seed=False)
        drafts = Drafts.beside(library, shipped=True)
        counts.append(len(drafts.rows("select 1 from versions")))
        assert drafts.latest("spectrum_on_feature")["author"] == Author.SHIPPED
        drafts.close()
        library.close()
    assert counts[0] == counts[1] > 0
