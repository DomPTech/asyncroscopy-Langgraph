import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from factory import Factory, Status  # noqa: E402

from workflow_server.export.challenge import Task  # noqa: E402


class Scripted(Factory):
    """A scripted factory: candidate n passes the development seeds once n reaches passes_at."""

    def __init__(self, options: Namespace, passes_at: int, holdout_passes: bool) -> None:
        super().__init__(options)
        self.passes_at, self.holdout_passes, self.seen = passes_at, holdout_passes, []

    def author(self, state):
        attempt = state["attempt"] + 1
        return {
            "attempt": attempt,
            "name": f"v{attempt}",
            "history": [*state["history"], {"attempt": attempt}],
        }

    def validate(self, state):
        return {"problems": []}

    def evaluate(self, task, name, seeds):
        self.seen.append((name, seeds.start))
        passed = (seeds.start == 1 and int(name[1:]) >= self.passes_at) or (
            seeds.start == 101 and self.holdout_passes
        )
        return [
            {"seed": seed, "passed": passed, "seconds": 1.0, "result": "{}", "export_hash": f"hash-{name}"}
            for seed in seeds
        ]


@pytest.mark.parametrize(
    "passes_at, holdout_passes, status, attempts, holdout_seen",
    [
        (3, True, Status.HOLDOUT_PASSED, 3, True),
        (99, True, Status.EXHAUSTED, Factory.attempts, False),
        (1, False, Status.HOLDOUT_FAILED, 1, True),
    ],
)
def test_the_factory_repairs_until_it_passes_then_scores_the_holdout_once(
    tmp_path, passes_at, holdout_passes, status, attempts, holdout_seen
):
    requests = str(Path(__file__).parents[1] / "benchmarks" / "requests_tasks.json")
    factory = Scripted(Namespace(out=str(tmp_path), requests=requests), passes_at, holdout_passes)
    end = factory.graph().invoke({"task": Task.TEM_AUTOFOCUS}, {"recursion_limit": 80})
    assert end["status"] == status and end["attempt"] == attempts
    assert [start for _, start in factory.seen] == [1] * attempts + [101] * holdout_seen
