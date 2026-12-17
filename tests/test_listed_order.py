"""Nodes run in the order they are listed, and the author sees and sends one format: the checks that keep it so."""

import json

from workflow_server.authoring import authoring
from workflow_server.authoring.read_spec import read_spec
from workflow_server.core.steps import steps
from workflow_server.graph.graph import Workflow
from workflow_server.library.search import Finder
from workflow_server.settings import SearchSettings


def straight():
    return {
        "name": "one_shot",
        "description": "Set the focus, take an image and measure its contrast.",
        "nodes": {
            "focus": {"act": "optics.focus", "with": {"defocus_m": 1e-7}},
            "shot": {"act": "acquire.image", "with": {"size": 64}},
            "score": {"step": "contrast", "with": {"image": "{shot.image}"}},
        },
        "outputs": {"contrast": "{score.contrast}"},
    }


def test_nodes_without_edges_run_in_the_order_listed(library, scope):
    assert authoring.manage(library, "create", "", straight())["ok"]
    assert "edges" not in library.spec("one_shot")
    record = library.workflow("one_shot").run(scope)
    assert record["status"] == "done" and [entry["node"] for entry in record["trace"]] == [
        "focus",
        "shot",
        "score",
    ]


def test_an_edge_changes_the_order_only_where_it_leaves(sweep):
    loop = sweep["edges"][5]
    sweep["edges"] = [loop]
    sweep["nodes"] = {
        name: sweep["nodes"][name]
        for name in ("begin", "plan", "focus", "shot", "score", "contrasts", "best", "settle")
    }
    assert Workflow(sweep).problems() == []


def test_a_patch_that_adds_a_node_lists_every_node(library):
    authoring.manage(library, "create", "", straight())
    wait = {"step": "wait", "with": {"seconds": 0}}
    loose = authoring.manage(library, "patch", "one_shot", {"nodes": {"pause": wait}})
    assert "needs its place in the run order" in loose["problems"][0]
    nodes = straight()["nodes"]
    placed = {"focus": nodes["focus"], "pause": wait, "shot": nodes["shot"], "score": nodes["score"]}
    assert authoring.manage(library, "patch", "one_shot", {"nodes": placed})["ok"]
    assert list(library.spec("one_shot")["nodes"]) == ["focus", "pause", "shot", "score"]


def test_the_view_shows_the_json_that_draft_workflow_takes(library):
    authoring.manage(library, "create", "", straight(), "Use it on a thin film.")
    shown = authoring.view(library, "one_shot")
    assert shown["nodes"] == straight()["nodes"] and "graph" not in shown and "source" not in shown


def test_a_length_is_refused_where_a_share_of_the_image_is_wanted():
    spec = {
        "name": "park",
        "description": "Park the beam on the brightest square of a scan.",
        "nodes": {
            "scan": {"act": "acquire.scan"},
            "bright": {
                "step": "brightest_region",
                "with": {"image": "{scan.image}", "pixel_m": "{scan.pixel_m}"},
            },
            "park": {"act": "beam.place", "with": {"x": "{bright.x_m}", "y": "{bright.y}"}},
        },
        "outputs": {},
    }
    problems = Workflow(spec).problems()
    assert problems == [
        "node park x is in shares from 0 to 1, but {bright.x_m} is in m; wire an output in shares"
    ]
    spec["nodes"]["park"]["with"]["x"] = "{bright.x}"
    assert Workflow(spec).problems() == []


def test_an_empty_library_says_to_build_from_roles_and_steps(library):
    listed = authoring.find(library, None, "", "workflow")
    assert (
        listed["workflows"] == []
        and "roles" not in listed
        and "Write one from roles and steps" in listed["next"]
    )
    assert (
        "Write one from roles and steps"
        in authoring.find(library, Finder(library, SearchSettings(model="")), "focus", "workflow")["next"]
    )


def test_a_guide_in_the_spec_and_dollar_braces_are_read_as_meant(library):
    spec = straight()
    spec["guide"] = "Use it on a thin film."
    spec["nodes"]["score"]["with"]["image"] = "${shot.image}"
    spec["outputs"]["contrast"] = "$score.contrast"
    assert authoring.manage(library, "create", "", json.dumps(spec))["ok"]
    assert library.latest("one_shot")["guide"] == "Use it on a thin film."
    assert library.spec("one_shot")["nodes"]["score"]["with"]["image"] == "{shot.image}"
    assert read_spec({"outputs": {"a": "$ 5"}}, "")["outputs"]["a"] == "$ 5"


def test_the_square_is_one_feature_wide_unless_told():
    assert steps["brightest_region"].inputs["width_m"]["default"] == 1e-8
