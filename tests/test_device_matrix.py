from workflow_server.microscopes.device_matrix import Survey, table


def one(why_not="", run=None, hash="a" * 64):
    return {"roles": ["acquire.scan"], "why_not": why_not, "hash": hash, "run": run}


def test_the_table_shows_where_each_workflow_runs_and_why_not():
    twin = Survey("configs/autoscript.yaml", "twin", "direct", roles=["acquire.scan"])
    twin.workflows = {
        "scan": one(run={"status": "passed", "seconds": 12.4, "same_workflow": True, "run_id": "r"})
    }
    spectra = Survey("configs/spectra300.yaml", "spectra", "mcp", missing={"acquire.image": "no camera tool"})
    spectra.workflows = {
        "scan": one(run={"status": "failed", "seconds": None, "same_workflow": False, "run_id": "s"}),
        "photo": one("it has nothing for acquire.image", hash="b" * 64),
    }
    made = table([twin, spectra])
    assert "| workflow | hash | twin | spectra |" in made
    assert "| scan | `aaaaaaaaaa` | yes; last run passed 12 s | yes; last run failed, older version |" in made
    assert "| photo | `bbbbbbbbbb` | not in library | no |" in made
    assert "- missing acquire.image: no camera tool" in made
    assert "- photo: it has nothing for acquire.image" in made
