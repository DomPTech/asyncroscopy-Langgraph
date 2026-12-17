import json

import pytest

from workflow_server.export import run_receipts

RUNS = [
    {"seed": 1, "ok": True, "seconds": 9.0, "error": None, "final_defocus_m": 2e-8},
    {"seed": 2, "ok": True, "seconds": 10.0, "error": None, "final_defocus_m": -1e-8},
    {"seed": 3, "ok": False, "seconds": 11.0, "error": "RuntimeError('lost')", "final_defocus_m": 4e-6},
]


@pytest.fixture
def receipt(tmp_path):
    skill = tmp_path / "tem_autofocus.py"
    skill.write_bytes(b"def run(m):\n    return {}\n")
    rate, mean = 2 / 3, 10.0
    output = {"score": rate / (1 + mean / 300), "success_rate": rate, "mean_seconds": mean, "runs": RUNS}
    return run_receipts.write(
        tmp_path / "receipt",
        "tem_autofocus",
        {**output, "file": "ignored"},
        skill,
        "tem_autofocus",
        run_receipts.sha256_of(skill),
        [1, 2, 3],
        tmp_path,
        "127.0.0.1:7524",
    )


def test_a_fresh_receipt_checks_out(receipt):
    assert run_receipts.verify(receipt) == []
    kept = json.loads((receipt / "scorer_output.json").read_text(encoding="utf-8"))
    assert set(kept) == {"score", "success_rate", "mean_seconds", "runs"}
    assert "2 of 3 seeds passed" in (receipt / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "name, old, new",
    [("scorer_output.json", '"ok": false', '"ok": true'), ("skill.py", "return {}", "return {'ok': 1}")],
)
def test_an_edit_by_hand_fails_the_check(receipt, name, old, new):
    text = (receipt / name).read_text(encoding="utf-8")
    assert old in text
    (receipt / name).write_text(text.replace(old, new, 1), encoding="utf-8")
    assert any(f"{name} changed" in found for found in run_receipts.verify(receipt))
