"""Offline diagnostics. Evaluator coordinates never enter the agent or the skill run."""

import json
import sys
from pathlib import Path

import numpy as np
from mlm3 import skills
from particle_capture import load


def score(points, targets, radii):
    """The scorer's prediction order and first unused match, in nm."""
    used = np.zeros(len(targets), dtype=bool)
    for point in points:
        hits = np.flatnonzero(~used & (np.linalg.norm(targets - point, axis=1) <= radii))
        if hits.size:
            used[hits[0]] = True
    tp = int(used.sum())
    return {
        "found": len(points),
        "matched": tp,
        "true": len(targets),
        "precision": tp / max(1, len(points)),
        "recall": tp / max(1, len(targets)),
        "f1": 2 * tp / max(1, len(points) + len(targets)),
    }


def segment(ai, ref, image, pixel, params):
    """Run Claude's saved intensity-to-region nodes and the reference on identical STEM pixels."""
    inputs = ai.find_particles_inputs(params)
    state = {"inputs": inputs, "sc": {"image": image, "pixel_m": pixel}}
    nodes = ai.WORKFLOWS["find_particles"]["nodes"]
    for key in ("gf", "mean", "med", "mad", "ots", "th", "cc", "rp"):
        node = nodes[key]
        step = ai.steps[node["step"]]
        args = ai.check_args(key, ai.fill(node["with"], state), step.inputs)
        state[key] = step.run(args)
    measured = ref.size_survey_particles(
        image,
        pixel,
        inputs["smallest_m"],
        inputs["largest_m"],
        "bright",
        None,
        inputs["aspect_low"],
    )
    return state["rp"]["found"], measured["found"], measured["everything"]


def xy(rows):
    return np.array([[r["x_m"], r["y_m"]] for r in rows]).reshape(-1, 2) * 1e9


def analyze(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    a, r, case = read("ai"), read("reference"), read("case")
    ai, ref = load("ai"), load("reference")
    params = case["params"]
    lo, hi = params["size_nm"]
    low, high = params["aspect"]
    origin, offset = map(np.array, [case["truth"]["centre_nm"], case["truth"]["offset_nm"]])
    x, y = origin + offset
    ps = [
        p
        for p in skills._particles("MgO_Au_ZnO_powder", x - 3000, y - 3000, x + 3000, y + 3000)
        if lo <= p["equivalent_diameter_nm"] <= hi and low <= skills._aspect(p) <= high
    ]
    targets = np.array([[p["x_nm"], p["y_nm"]] for p in ps]) - offset
    radii = np.array([5 + p["equivalent_diameter_nm"] / 2 for p in ps])

    def items(label, key):
        return [n.get("data", n) for n in label["nodes"] if n["name"] == key]

    def centre(frame):
        return np.array(frame["actual"]["centre_nm"]) - offset

    def select(rows, reference=False):
        return [
            p
            for p in rows
            if (reference or lo <= p["diameter_m"] * 1e9 <= hi)
            and (max(1.6, 0.55 * low) if reference and low > 1.6 else low) <= p["aspect"] <= high
        ]

    def region(points):
        return points[np.all(abs(points - origin) <= 3000, axis=1)]

    def evaluate(points):
        return score(region(points), targets, radii)

    report = {
        "parameters": params,
        "official": {"ai": a.get("score"), "reference": r.get("score")},
        "errors": [d["error"] for d in (a, r) if "error" in d],
    }
    if report["errors"]:
        return report
    if items(a, "register"):
        # Each detector sees the same saved pixels. Only the evaluator substitutes a true centre.
        frame = items(a, "scan")[0]
        measured = items(a, "register")[0]
        actual = centre(frame)
        image = np.load(folder / frame["frame"])
        pixel = frame["pixel"] * 1e-9
        other = ref.size_survey_particles(image, pixel, lo * 1e-9, hi * 1e-9, "bright", None, low)
        aspect_min = low if low <= 1.6 else max(1.6, 0.55 * low)

        def recovery(raw, sized):
            def assess(rows):
                return evaluate(actual + xy(rows))

            selected = [row for row in sized if aspect_min <= row["aspect"] <= high]
            return {
                "candidate_hits": assess(raw)["matched"],
                "size_hits": assess(sized)["matched"],
                **assess(selected),
            }

        raw = (items(a, "diameters") or items(a, "measure"))[0]["found"]
        sized = [row for row in raw if lo * 1e-9 <= row["diameter_m"] <= hi * 1e-9]
        assigned = np.array(measured["centre_m"]) * 1e9
        report["positioning"] = {
            "centre_error_nm": float(np.linalg.norm(assigned - actual)),
            "quality": measured["quality"],
            "covered": int(np.all(abs(targets - actual) <= len(image) * frame["pixel"] / 2, axis=1).sum()),
        }
        report["segmentation"] = {
            "ai": recovery(raw, sized),
            "reference": recovery(other["everything"], other["found"]),
        }
        return report
    rc = np.array(items(r, "register")[0]["centre_m"]) * 1e9
    mat = np.array(items(a, "mat")[0]["matrix"])
    grid = np.array(items(a, "g")[0]["points"]) * 1e9
    report["matrix"] = mat.tolist()
    probe, camera, scan, sx, sy = [items(a, key)[0] for key in ("pr", "tem", "ref", "sx", "sy")]
    reg = items(a, "reg")[0]
    predicted = np.array([reg["dx_m"], reg["dy_m"]]) * 1e9
    baseline = centre(scan) - centre(camera)
    report["registration"] = {
        "measured_nm": predicted.tolist(),
        "actual_nm": baseline.tolist(),
        "error_nm": float(np.linalg.norm(predicted - baseline)),
        "quality": reg["quality"],
        "magnification_change_nm": float(np.linalg.norm(centre(probe) - centre(camera))),
        "x_probe_nm": (centre(sx) - centre(scan)).tolist(),
        "y_probe_nm": (centre(sy) - centre(scan)).tolist(),
    }
    report["frames"] = {}
    report["segmentation"] = {}
    for mode, frames, assigned in (
        ("reference", items(r, "scan"), [rc]),
        ("TEM", items(a, "ti"), grid),
        ("STEM", items(a, "sc"), grid),
    ):
        if not frames:
            continue
        assert len(frames) == len(assigned)
        centres = np.array([centre(f) for f in frames])
        bias = assigned - centres
        matrix = np.eye(2) if mode == "reference" else mat
        # Perfect image-local centroids projected by each mapping, no segmentation involved.
        errors, linear = [], []
        covered = np.zeros(len(ps), bool)
        pairs = []
        for j, f in enumerate(frames):
            im = np.load(folder / f["frame"])
            radius = im.shape[0] * f["pixel"] / 2 - hi / 2
            local = targets - centres[j]
            visible = (abs(local) <= radius).all(axis=1)
            covered |= visible
            delta = local[visible] @ (matrix - np.eye(2)).T
            linear.extend(np.linalg.norm(delta, axis=1))
            errors.extend(np.linalg.norm(delta + bias[j], axis=1))
            if mode == "TEM":
                pairs.append((j, items(a, "trp")[j]["found"], None, radius, None))
                continue
            left, right, all_ref = segment(ai, ref, im, f["pixel"] * 1e-9, params)
            if mode == "STEM":
                assert np.allclose(xy(left), xy(items(a, "rp")[j]["found"]))
            else:
                assert np.allclose(xy(right), xy(items(r, "measure")[j]["found"]))
                # Form predictions strictly from measured registration, stage and image-local detections.
                axes = np.array(items(r, "register")[0]["axes"])
                predicted = rc + xy(select(left)) @ axes.T
                inside = np.all(np.abs(predicted - f["stage"]) <= 3000, axis=1)
                report["hybrid_replay"] = skills.check(
                    None,
                    "find_particles",
                    params,
                    case["truth"],
                    {"positions_nm": predicted[inside].tolist()},
                )[1]
            pairs.append((j, left, right, radius, all_ref))
        report["frames"][mode] = {
            "count": len(frames),
            "coverage": int(covered.sum()),
            "median_centre_nm": float(np.median(np.linalg.norm(bias, axis=1))),
            "median_linear_only_nm": float(np.median(linear)),
            "median_combined_nm": float(np.median(errors)),
            "bias_nm": bias.tolist(),
        }
        if not pairs:
            continue
        for tag, refmode in [("ai", False), ("reference", True)]:
            if mode == "TEM" and refmode:
                continue
            counts = np.zeros(3, dtype=int)
            stages = np.zeros(2, dtype=int)
            for j, left, right, radius, all_ref in pairs:
                points = xy(select(right if refmode else left, refmode))
                local = targets - centres[j]
                mask = (abs(local) <= radius).all(axis=1)
                all_rows = all_ref if refmode else left
                sized = right if refmode else [p for p in left if lo <= p["diameter_m"] * 1e9 <= hi]
                for step, rows in enumerate([all_rows, sized]):
                    pts = xy(rows)
                    ok = np.all(abs(pts) <= radius, axis=1) & np.all(
                        abs(pts + centres[j] - origin) <= 3000, axis=1
                    )
                    stages[step] += score(pts[ok], local[mask], radii[mask])["matched"]
                valid = np.all(abs(points) <= radius, axis=1) & np.all(
                    abs(points + centres[j] - origin) <= 3000, axis=1
                )
                s = score(points[valid], local[mask], radii[mask])
                counts += [s["found"], s["matched"], s["true"]]
            found, matched, total = map(int, counts)
            report["segmentation"][mode + "_" + tag] = {
                "found": found,
                "matched": matched,
                "true": total,
                "candidate_hits": int(stages[0]),
                "size_hits": int(stages[1]),
                "precision": matched / max(1, found),
                "recall": matched / max(1, total),
                "f1": 2 * matched / max(1, found + total),
            }
    # Fix the candidates. Exchange only the centre and the linear transform, then repeat merging/filtering.
    tiles = [v["found"] for key in ("tkp", "kp") for v in items(a, key)]
    actual = np.array([centre(f) for key in ("ti", "sc") for f in items(a, key)])
    nominal = np.vstack((grid, grid))
    report["ablation"] = {}
    for key, centres, matrix in [
        ("original", nominal, mat),
        ("axes_only", nominal, np.eye(2)),
        ("centres_only", actual, mat),
        ("both", actual, np.eye(2)),
    ]:
        found = ai.to_stage(tiles, (centres * 1e-9).tolist(), matrix.tolist(), 0.5 * lo * 1e-9)["found"]
        points = np.array([[p["stage_x_m"], p["stage_y_m"]] for p in select(found)]).reshape(-1, 2) * 1e9
        report["ablation"][key] = evaluate(points)
    for k in ["found", "matched", "true"]:
        assert report["ablation"]["original"][k] == a["score"][k]
    return report


def summary(d):
    """Keep frame, detection, mapping and official metrics separate on each replay."""
    if d["errors"]:
        return "Incomplete execution. " + " ".join(d["errors"])
    if "positioning" in d:
        p = d["positioning"]
        lines = [
            "# Fixed survey evaluation",
            "",
            "## 1. Positioning",
            "",
            f"Centre error {p['centre_error_nm']:.2f} nm. Registration quality {p['quality']:.2f}. The frame covers {p['covered']} target centres.",
            "",
            "## 2. Segmentation on identical STEM pixels",
            "",
            "The evaluator uses the true centre with zero scan rotation. Hits measure target centroids, not mask overlap.",
            "",
            "| Detector | Candidate hits | Size hits | Shape hits | F1 |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, result in d["segmentation"].items():
            lines.append(
                f"| {label} | {result['candidate_hits']} | {result['size_hits']} | {result['matched']} | {result['f1']:.4f} |"
            )
        lines.extend(["", "## 3. Official end-to-end score", ""])
        for label, result in d["official"].items():
            if result:
                lines.append(
                    f"- {label} matched {result['matched']} of {result['true']} targets. F1 {result['f1']:.4f}."
                )
        return "\n".join(lines) + "\n"
    reg = d["registration"]
    lines = [
        "# Particle finder comparison on EDMORE",
        "",
        f"Requested equivalent diameter {d['parameters']['size_nm']} nm and aspect {d['parameters']['aspect']}.",
        "Both exports ran after one specimen preparation. The evaluator alone reads the simulator metadata.",
        "",
        "## 1. Registration and coverage",
        "",
        f"Claude's initial TEM to STEM translation error was {reg['error_nm']:.1f} nm at reported quality {reg['quality']:.2f}.",
        f"The TEM centre changed by {reg['magnification_change_nm']:.1f} nm between probe and registration.",
        "",
        "| Frames | Count | Unique targets covered | Median centre error (nm) | Linear transform alone (nm) | Combined (nm) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in d["frames"].items():
        lines.append(
            f"| {k} | {v['count']} | {v['coverage']} / {d['official']['ai']['true']} | {v['median_centre_nm']:.1f} | {v['median_linear_only_nm']:.1f} | {v['median_combined_nm']:.1f} |"
        )
    lines += [
        "",
        "Coverage excludes a half maximum diameter at frame edges. Centre errors are per frame. Linear and combined errors use ideal local target coordinates, one observation per visible target per frame. The baseline uses the calibrated pixel pitch with x right and y up, assuming aligned axes. These are mapping diagnostics, not measured mask errors.",
        "",
        "## 2. Detection and filtering on identical pixels",
        "",
        "| Frames / detector | Target appearances | Candidate hits | After size | After shape | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in d["segmentation"].items():
        lines.append(
            f"| {k.replace('_', ' / ')} | {v['true']} | {v['candidate_hits']} | {v['size_hits']} | {v['matched']} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.4f} |"
        )
    lines += [
        "",
        "Same frame and evaluator centre for both STEM detectors. Overlaps count once per frame. Candidate hits are after region extraction and minimum area checks. Each column rematches centres independently. This measures target recovery, not mask overlap. The reference uses TEM only for registration.",
        "",
        "## 3. Mapping replay with fixed AI detections",
        "",
        "| Replaced in evaluator | Predictions | Matches | F1 |",
        "|---|---:|---:|---:|",
    ]
    for k, v in d["ablation"].items():
        label = {
            "original": "Nothing",
            "axes_only": "Linear transform only",
            "centres_only": "Tile centres only",
            "both": "Both",
        }[k]
        lines.append(f"| {label} | {v['found']} | {v['matched']} | {v['f1']:.4f} |")
    lines += [
        "",
        "Only the mapping changes. The evaluator repeats merging and field filtering, so the output count can change. Substitutions use measured frame centres from the simulator and/or aligned axes. They cannot be used as benchmark passes.",
        "",
        "## 4. Official end-to-end check",
        "",
        "| Export | Predictions | Matches | Targets | F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in d["official"].items():
        lines.append(f"| {k} | {v['found']} | {v['matched']} | {v['true']} | {v['f1']:.4f} |")
    lines += [
        "",
        "The scorer requires F1 ≥ 0.6. Each match must fall within half the target diameter plus 5 nm. This is a single field, not validation on all seeds.",
    ]
    if "hybrid_replay" in d:
        h = d["hybrid_replay"]
        lines.extend(
            [
                "",
                "## 5. Replay with measured positioning",
                "",
                f"On the saved wide STEM frame, Claude's segmentation and size/shape filters with the reference's measured centre and axes matched {h['matched']} of {h['true']} targets from {h['found']} predictions (F1 {h['f1']:.4f}). The pinned checker evaluated the predictions offline. No simulator coordinates were used to produce them. This combination has not run as an independent live skill.",
            ]
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        folder = Path(arg)
        result = analyze(folder)
        (folder / "diagnostic.json").write_text(json.dumps(result, indent=2))
        (folder / "diagnostic.md").write_text(summary(result), encoding="utf-8")
        print(folder, result["official"], result["errors"])
