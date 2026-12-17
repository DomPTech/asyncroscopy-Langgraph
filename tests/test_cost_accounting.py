"""The model client counts its calls and the tokens it read and wrote."""

import pytest

from workflow_server.graph.agents import Model
from workflow_server.settings import AgentSettings
from workflow_server.utils import event_log


@pytest.mark.parametrize(
    ("url", "answer", "tokens"),
    [
        (
            "http://127.0.0.1:11434",
            {"message": {"content": "hi"}, "prompt_eval_count": 1200, "eval_count": 80},
            (2400, 160),
        ),
        (
            "https://api.example.com/v1",
            {
                "choices": [{"message": {"content": "hi"}}],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 80},
            },
            (2400, 160),
        ),
        ("https://api.example.com/v1", {"choices": [{"message": {"content": "hi"}}]}, (0, 0)),
    ],
    ids=["ollama", "openai", "no token counts"],
)
def test_the_model_counts_calls_and_tokens(monkeypatch, url, answer, tokens):
    model = Model(AgentSettings(url=url, model="m"))
    monkeypatch.setattr(model, "_post", lambda path, body, limit: answer)
    with event_log.during() as used:
        for _ in range(2):
            assert model.chat("m", [{"role": "user", "content": "hello"}], [], 10)[0] == "hi"
    assert used == {"model_calls": 2, "tokens_read": tokens[0], "tokens_written": tokens[1]}
