"""Option C: a shipped workflow is never changed in the library; a patch of it is saved under a new name."""
import json
import warnings

import pytest

from workflow_server import authoring
from workflow_server import library as library_module
from workflow_server.library import Author, Library


@pytest.fixture
def book(tmp_path):
    shelf = Library(tmp_path / "w.db")
    yield shelf
    shelf.close()


def test_a_patch_of_a_shipped_workflow_gets_a_new_name(book):
    before = book.latest("light_field")
    reply = authoring.manage(book, "patch", "light_field", {"description": "patched by an agent"}, reason="test")
    assert reply["ok"] and reply["name"] == "light_field_2" and reply["kept"] == "light_field"
    assert book.latest("light_field")["spec"] == before["spec"] and book.latest("light_field")["author"] == Author.SHIPPED
    assert book.latest("light_field_2")["spec"]["description"] == "patched by an agent"
    again = authoring.manage(book, "patch", "light_field_2", {"description": "patched twice"}, reason="test")
    assert again["ok"] and again["name"] == "light_field_2" and again["version"] == 2


def test_an_agent_cannot_delete_a_shipped_workflow(book):
    reply = authoring.manage(book, "delete", "light_field")
    assert not reply["ok"] and "shipped" in reply["problems"][0] and book.latest("light_field")


def test_python_can_still_take_a_shipped_workflow_out(book):
    # The task notebooks do this on a throwaway library, so that the model must write the skill itself.
    def take_out(name):
        for user in book.parents(name):
            take_out(user["name"])
        book.delete(name)

    take_out("tem_autofocus")
    assert book.latest("tem_autofocus") is None and book.latest("focus_until_good") is None


def test_an_old_library_gets_its_shipped_workflow_back(tmp_path):
    path = tmp_path / "old.db"
    old = Library(path)
    spec = {**old.latest("light_field")["spec"], "description": "an agent's version"}
    old._store(library_module.entry(spec, old), "", Author.AGENT, "before option C")
    old.close()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        book = Library(path)
    shipped = json.loads((library_module.shipped / "light_field.json").read_text())
    assert book.latest("light_field")["spec"] == shipped and book.latest("light_field")["author"] == Author.SHIPPED
    assert book.latest("light_field_2")["spec"]["description"] == "an agent's version"
    assert any("light_field_2" in str(w.message) for w in caught)
    book.close()
