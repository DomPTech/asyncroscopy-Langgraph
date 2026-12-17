"""An agent never changes a shipped workflow; a patch of it is saved under a new name."""

import json

from workflow_server.authoring import authoring
from workflow_server.library import library as library_module
from workflow_server.library.library import Author, Drafts, Library


def test_a_shipped_workflow_is_kept(tmp_path):
    book = Drafts(Library(tmp_path / "w.db", seed=False), tmp_path / "w.drafts.db", shipped=True)
    before = book.latest("light_field")
    reply = authoring.manage(book, "patch", "light_field", {"description": "patched"}, reason="test")
    assert reply["ok"] and reply["name"] == "light_field_2" and reply["kept"] == "light_field"
    assert book.latest("light_field")["spec"] == before["spec"]
    assert book.latest("light_field")["author"] == Author.SHIPPED
    reply = authoring.manage(book, "delete", "light_field")
    assert not reply["ok"] and "shipped" in reply["problems"][0] and book.latest("light_field")
    book.close()
    book.library.close()


def test_every_shipped_proof_still_matches_its_workflow():
    source = Drafts(Library(":memory:", seed=False), shipped=True)
    proofs = json.loads(library_module.shipped_proofs.read_text(encoding="utf-8"))
    stale = [p["workflow"] for p in proofs.values() if source.workflow(p["workflow"]).hash() != p["hash"]]
    source.close()
    assert not stale, f"prove these again on the twin, or undo the change: {stale}"
