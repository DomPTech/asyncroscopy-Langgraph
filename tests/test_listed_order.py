"""Nodes without edges run in the order they are listed."""

from workflow_server.authoring import authoring


def test_nodes_without_edges_run_in_the_order_listed(library, scope):
    spec = {
        "name": "one_shot",
        "description": "Set the focus, take an image and measure its contrast.",
        "nodes": {
            "focus": {"act": "optics.focus", "with": {"defocus_m": 1e-7}},
            "shot": {"act": "acquire.image", "with": {"size": 64}},
            "score": {"step": "contrast", "with": {"image": "{shot.image}"}},
        },
        "outputs": {"contrast": "{score.contrast}"},
    }
    assert authoring.manage(library, "create", "", spec)["ok"]
    assert "edges" not in library.spec("one_shot")
    record = library.workflow("one_shot").run(scope)
    assert record["status"] == "done", record["error"]
    assert [entry["node"] for entry in record["trace"]] == ["focus", "shot", "score"]
