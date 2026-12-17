import json

import pytest

from workflow_server.export import run_receipts

RUNS = [
    {"seed": 1, "ok": True, "seconds": 9.0, "error": None, "final_defocus_m": 2e-8},
    {"seed": 2, "ok": True, "seconds": 10.0, "error": None, "final_defocus_m": -1e-8},
    {
        "seed": 3,
        "ok": False,
        "seconds": 11.0,
        "error": "RuntimeError('lost the beam')",
        "final_defocus_m": 4e-6,
    },
]


def scorer_output(runs=RUNS):
    rate, mean = sum(r["ok"] for r in runs) / len(runs), sum(r["seconds"] for r in runs) / len(runs)
    return {
        "score": rate / (1 + mean / 300),
        "success_rate": rate,
        "mean_seconds": mean,
        "runs": runs,
        "clean_success_rate": 0.5,
        "file": "ignored",
        "export_hash": "ignored",
    }


@pytest.fixture
def receipt(tmp_path):
    skill = tmp_path / "tem_autofocus.py"
    skill.write_bytes(b"def run(m):\n    return {}\n")
    return run_receipts.write(
        tmp_path / "receipt",
        "tem_autofocus",
        scorer_output(),
        skill,
        "tem_autofocus",
        run_receipts.sha256_of(skill),
        [1, 2, 3],
        tmp_path,
        "127.0.0.1:7524",
    )


def test_a_fresh_receipt_checks_out_and_keeps_only_the_scorer_output(receipt):
    assert run_receipts.verify(receipt) == []
    kept = json.loads((receipt / "scorer_output.json").read_text(encoding="utf-8"))
    assert set(kept) == {"score", "success_rate", "mean_seconds", "runs"} and kept["runs"] == RUNS
    text = (receipt / "README.md").read_text(encoding="utf-8")
    assert (
        "2 of 3 seeds passed" in text and "| 3 | no | 11.0 | RuntimeError('lost the beam') | 4e-06 |" in text
    )
    crate = json.loads((receipt / "ro-crate-metadata.json").read_text(encoding="utf-8"))
    assert {part["@id"] for part in crate["@graph"] if part["@type"] == "File"} == set(run_receipts.FILES)


def edited(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


@pytest.mark.parametrize(
    ("name", "old", "new", "problem"),
    [
        ("scorer_output.json", '"ok": false', '"ok": true', "scorer_output.json changed"),
        ("README.md", "2 of 3", "3 of 3", "README.md changed"),
        ("skill.py", "return {}", "return {'ok': 1}", "skill.py changed"),
        ("provenance.json", '"seeds": [', '"seeds": [101, ', "provenance.json changed"),
    ],
)
def test_any_edit_by_hand_fails_the_check(receipt, name, old, new, problem):
    edited(receipt / name, old, new)
    assert any(problem in found for found in run_receipts.verify(receipt))


def test_a_score_that_the_runs_do_not_give_fails_even_with_hashes_redone(receipt):
    edited(receipt / "scorer_output.json", '"success_rate": 0.6666666666666666', '"success_rate": 1.0')
    provenance = json.loads((receipt / "provenance.json").read_text(encoding="utf-8"))
    (receipt / "ro-crate-metadata.json").write_text(
        json.dumps(run_receipts.crate(receipt, provenance)), encoding="utf-8"
    )
    problems = run_receipts.verify(receipt)
    assert any("success_rate is 1.0, but the runs give 0.666" in found for found in problems), problems


def test_a_receipt_never_overwrites_another(receipt, tmp_path):
    with pytest.raises(FileExistsError):
        run_receipts.write(
            receipt,
            "tem_autofocus",
            scorer_output(),
            receipt / "skill.py",
            "tem_autofocus",
            "x",
            [1, 2, 3],
            tmp_path,
            "",
        )
