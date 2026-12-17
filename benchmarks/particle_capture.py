"""Evaluator only. Run on a local EDMORE twin with the pinned mlm3 scorer on PYTHONPATH."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(label):
    file = "skills/find_particles.py" if label == "ai" else "references/find_particles_reference.py"
    spec = importlib.util.spec_from_file_location(label, ROOT / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[label] = module
    spec.loader.exec_module(module)
    return module


def capture(m, skills, folder, label, params, truth):
    skill = load(label)
    runner = getattr(skill, "SurveyRunner", skill.Runner)
    original = runner.call
    records = []

    def observed(self, owner, name, node, args):
        result = original(self, owner, name, node, args)
        if name in ("scan", "ref", "pr", "tem", "sx", "sy", "ti", "sc"):
            frame = f"{label}-{len(records)}.npy"
            np.save(folder / frame, result["image"])
            last = json.loads(skills._cfg(m).get_value("twin.mtruth"))["last"]
            stage = m.specimen.stage.position
            records.append(
                {
                    "name": name,
                    "frame": frame,
                    "pixel": result["pixel_m"] * 1e9,
                    "stage": [stage.x * 1e9, stage.y * 1e9],
                    "actual": last,
                }
            )
        elif name in (
            "register",
            "reg",
            "mat",
            "g",
            "tkp",
            "kp",
            "measure",
            "diameters",
            "fl",
            "pick",
            "trp",
            "rp",
        ):
            records.append(
                {
                    "name": name,
                    "data": {
                        k: v
                        for k, v in result.items()
                        if k
                        in (
                            "centre_m",
                            "axes",
                            "found",
                            "dx_m",
                            "dy_m",
                            "angle_deg",
                            "quality",
                            "matrix",
                            "scale",
                            "points",
                        )
                    },
                }
            )
        return result

    runner.call = observed
    report = {"nodes": records}
    try:
        out = skill.run(m, **params)
        report["score"] = skills.check(m, "find_particles", params, truth, out)[1]
    except RuntimeError as e:
        report["error"] = str(e)
    finally:
        runner.call = original
        (folder / (label + ".json")).write_text(json.dumps(report, default=lambda x: x.tolist()))
    print(label, report.get("score", report.get("error")), flush=True)


if __name__ == "__main__":
    from mlm3 import skills

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("seeds", type=int, nargs="+")
    opts = parser.parse_args()
    m = skills.connect(7524)
    try:
        if "TEM Alignment Twin" not in str(m.service.autoscript.server.version):
            raise RuntimeError("Only run against the EDMORE TEM twin")
        for seed in opts.seeds:
            folder = opts.output / str(seed)
            folder.mkdir(parents=True, exist_ok=False)
            params, truth = skills.prepare(m, "find_particles", seed)
            print(seed, params, flush=True)
            (folder / "case.json").write_text(json.dumps({"params": params, "truth": truth}))
            for label in ("reference", "ai"):
                capture(m, skills, folder, label, params, truth)
    finally:
        m.disconnect()
