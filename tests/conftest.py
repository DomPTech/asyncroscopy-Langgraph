import numpy as np
import pytest

from workflow_server.core.roles import roles
from workflow_server.core.scope import Scope
from workflow_server.library.library import Drafts, Library, Verdict


class BenchScope(Scope):
    kind = "bench"

    def __init__(self, offered=None):
        super().__init__()
        self.offered = set(offered or roles)
        self.state = {
            "optics.focus": {"defocus_m": 1e-6},
            "stage.move": {"x_m": 0.0, "y_m": 0.0, "z_m": 0.0, "a_rad": 0.0, "b_rad": 0.0},
            "optics.beam_tilt": {"x_rad": 0.0, "y_rad": 0.0},
            "optics.magnification": {"magnification": 1e5},
        }
        self.fail_on = None

    def available(self):
        return self.offered

    def _do(self, role, args):
        if role == self.fail_on:
            raise RuntimeError("broken on purpose")
        if role == "acquire.image":
            blur = abs(self.state["optics.focus"]["defocus_m"]) * 1e6
            noise = np.random.default_rng(1).normal(0, 1, (args["size"], args["size"]))
            return {"image": 100 + noise * (1 + 5 * blur), "pixel_m": 1e-9, "key": ""}
        if role in self.state:
            self.state[role].update({k: v for k, v in args.items() if v is not None})
        return {}

    def _get(self, role):
        return dict(self.state[role])


@pytest.fixture
def scope():
    return BenchScope()


def workbench(path=":memory:") -> Drafts:
    """Every shipped workflow as a draft, over an empty library."""
    return Drafts(Library(path, seed=False), shipped=True)


def clean(task="tem_autofocus", passed=3, clean_runs=3) -> Verdict:
    """A verdict on three seeds: passed of them passed, clean_runs of those without a skill error."""
    return Verdict(
        task,
        "bench",
        [
            {
                "seed": seed,
                "passed": seed <= passed,
                "clean": seed <= min(passed, clean_runs),
                "seconds": 5.0,
                "error": "" if seed <= clean_runs else "it raised",
            }
            for seed in (1, 2, 3)
        ],
        0.9,
    )


@pytest.fixture
def library(tmp_path):
    """Drafts over an empty library, as an agent writes workflows."""
    book = Drafts(Library(tmp_path / "library.db", seed=False), tmp_path / "drafts.db")
    yield book
    book.close()
    book.library.close()


@pytest.fixture
def sweep():
    return {
        "name": "contrast_sweep",
        "description": "Sweep the focus and stop at the lowest contrast.",
        "inputs": {
            "span_m": {"type": "number", "default": 4e-6},
            "count": {"type": "integer", "default": 9, "min": 3, "max": 50},
        },
        "nodes": {
            "begin": {"read": "optics.focus"},
            "plan": {
                "step": "spread",
                "with": {"centre": "{begin.defocus_m}", "span": "{inputs.span_m}", "count": "{inputs.count}"},
            },
            "focus": {"act": "optics.focus", "with": {"defocus_m": "{plan.values[visits.focus]}"}},
            "shot": {"act": "acquire.image", "with": {"size": 64}},
            "score": {"step": "contrast", "with": {"image": "{shot.image}"}, "collect": True},
            "best": {"step": "turning_point", "with": {"x": "{plan.values}", "y": "{contrasts.value}"}},
            "contrasts": {"step": "column", "with": {"rows": "{score.all}", "name": "contrast"}},
            "settle": {"act": "optics.focus", "with": {"defocus_m": "{best.x}"}},
        },
        "edges": [
            ["start", "begin"],
            ["begin", "plan"],
            ["plan", "focus"],
            ["focus", "shot"],
            ["shot", "score"],
            {
                "from": "score",
                "when": "visits.score < inputs.count",
                "to": "focus",
                "otherwise": "contrasts",
                "max_visits": 50,
            },
            ["contrasts", "best"],
            ["best", "settle"],
            ["settle", "end"],
        ],
        "outputs": {"defocus_m": "{best.x}"},
    }
