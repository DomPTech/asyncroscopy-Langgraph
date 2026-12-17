"""The factory records what each candidate cost: model calls, tokens, twin time and validation problems, with totals."""

import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
import factory as factory_module  # noqa: E402
from factory import Factory, Status  # noqa: E402

from workflow_server.export.challenge import Task  # noqa: E402
from workflow_server.graph.agents import Model  # noqa: E402
from workflow_server.settings import AgentSettings  # noqa: E402
from workflow_server.utils import event_log  # noqa: E402


@pytest.mark.parametrize(
    ("url", "answer"),
    [
        (
            "http://127.0.0.1:11434",
            {"message": {"content": "hi"}, "prompt_eval_count": 1200, "eval_count": 80},
        ),
        (
            "https://api.example.com/v1",
            {
                "choices": [{"message": {"content": "hi"}}],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 80},
            },
        ),
    ],
)
def test_the_model_counts_calls_and_tokens(monkeypatch, url, answer):
    model = Model(AgentSettings(url=url, model="m"))
    monkeypatch.setattr(model, "_post", lambda path, body, limit: answer)
    with event_log.during() as used:
        for _ in range(2):
            assert model.chat("m", [{"role": "user", "content": "hello"}], [], 10)[0] == "hi"
    assert used == {"model_calls": 2, "tokens_read": 2400, "tokens_written": 160}


def test_a_service_without_token_counts_still_counts_calls(monkeypatch):
    model = Model(AgentSettings(url="https://api.example.com/v1", model="m"))
    monkeypatch.setattr(model, "_post", lambda path, body, limit: {"choices": [{"message": {"content": ""}}]})
    with event_log.during() as used:
        model.chat("m", [], [], 10)
    assert used == {"model_calls": 1, "tokens_read": 0, "tokens_written": 0}


class Costed(Factory):
    """The real author(), validate() bookkeeping and record(), with a scripted model conversation and scorer."""

    def evaluate(self, task, name, seeds):
        self.twin_seconds = 12.5
        passed = name.endswith("v2")
        return [
            {"seed": seed, "passed": passed, "seconds": 2.5, "result": "{}", "export_hash": f"hash-{name}"}
            for seed in seeds
        ]

    def validate(self, state):
        problems = ["node x: no such role"] if state["attempt"] == 1 else []
        history = [*state["history"][:-1], {**state["history"][-1], "validation_problems": problems}]
        return {"problems": problems, "history": history}


def test_each_attempt_and_the_campaign_record_their_cost(tmp_path, monkeypatch):
    class Talk:
        def __init__(self, options):
            pass

        async def write(self, text):
            return {
                "calls": [{"tool": "draft_workflow"}] * 3,
                "report": "saved",
                "usage": {"model_calls": 4, "tokens_read": 9000, "tokens_written": 700},
            }

    monkeypatch.setattr(factory_module, "make_author", Talk)
    factory = Costed(
        Namespace(
            out=str(tmp_path), requests=str(Path(__file__).parents[1] / "benchmarks" / "requests_tasks.json")
        )
    )
    end = factory.graph().invoke({"task": Task.TEM_AUTOFOCUS}, {"recursion_limit": 80})
    assert end["status"] == Status.HOLDOUT_PASSED and end["attempt"] == 2
    record = json.loads((tmp_path / "tem_autofocus.json").read_text())
    first, second = record["history"]
    assert (
        first["model_calls"] == 4
        and first["tokens_read"] == 9000
        and first["validation_problems"] == ["node x: no such role"]
    )
    assert second["validation_problems"] == [] and second["twin_seconds"] == 12.5
    assert record["totals"] == {
        "candidates": 2,
        "model_calls": 8,
        "tokens_read": 18000,
        "tokens_written": 1400,
        "author_seconds": record["totals"]["author_seconds"],
        "twin_seconds": 25.0,
    }
