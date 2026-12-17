import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from factory import Factory, Status  # noqa: E402

from workflow_server.export.challenge import Task  # noqa: E402


class Scripted(Factory):
    """A factory whose author and scorer are scripted: candidate n passes the development seeds once n reaches passes_at."""

    def __init__(self, options: Namespace, passes_at: int, holdout_passes: bool = True) -> None:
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


def run(tmp_path: Path, **more) -> tuple[dict, Scripted]:
    factory = Scripted(
        Namespace(
            out=str(tmp_path), requests=str(Path(__file__).parents[1] / "benchmarks" / "requests_tasks.json")
        ),
        **more,
    )
    return factory.graph().invoke({"task": Task.TEM_AUTOFOCUS}, {"recursion_limit": 80}), factory


def test_the_factory_repairs_then_freezes_and_scores_the_holdout_once(tmp_path: Path) -> None:
    end, factory = run(tmp_path, passes_at=3)
    assert end["status"] == Status.HOLDOUT_PASSED and end["attempt"] == 3 and end["frozen"] == "hash-v3"
    assert factory.seen == [("v1", 1), ("v2", 1), ("v3", 1), ("v3", 101)]
    assert (tmp_path / "tem_autofocus.json").exists()


def test_the_factory_stops_after_eight_candidates_and_never_sees_the_holdout(tmp_path: Path) -> None:
    end, factory = run(tmp_path, passes_at=99)
    assert end["status"] == Status.EXHAUSTED and end["attempt"] == Factory.attempts
    assert all(start == 1 for _, start in factory.seen)


def test_a_holdout_failure_ends_the_campaign_without_repair(tmp_path: Path) -> None:
    end, factory = run(tmp_path, passes_at=1, holdout_passes=False)
    assert end["status"] == Status.HOLDOUT_FAILED and end["attempt"] == 1 and factory.seen[-1] == ("v1", 101)
