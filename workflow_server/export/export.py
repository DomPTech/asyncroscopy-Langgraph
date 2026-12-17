"""Export a library workflow as one standalone skill file for challenge 3.13.

A skill file may use only AutoScript, numpy, scipy and scikit-image (MLM3_Challenges/skill_factory/README.md).
It holds the workflow written out as Python by codegen.generate, the definitions of the core modules that this code
needs (codegen.shake), and the task's conversion functions from challenge.py. Nothing is written by a model.
Do not edit the files in skills/: change the source and export again.
"""

import ast
import builtins
import hashlib
import inspect
import json
import re
import symtable
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ..core import steps as step_module
from ..core.particle_scope import survey_ports
from ..graph.graph import Entry
from ..library.library import Drafts, Library
from .challenge import TASKS, Task, TaskBoundary
from .codegen import flows_in, generate, identifier, named, reads, shake, step_seeds

MODULES = ("roles", "expressions", "steps", "scope", "runtime")
PARTICLE_MODULES = ("particle_survey", "tem_camera", "particle_scope", "image_nodes")
ALLOWED_IMPORTS = {
    "abc", "ast", "dataclasses", "enum", "importlib", "json", "math", "operator", "threading", "time", "typing",
    "uuid", "numpy", "scipy", "skimage",
}  # fmt: skip
VENDOR = "autoscript_tem_microscope_client"
FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "open", "__import__", "input", "breakpoint", "globals", "locals", "vars", "getattr",
    "setattr",
}  # fmt: skip
TWIN_CALL = re.compile(r"\btwin\.[a-z_]")
FORBIDDEN_ATTRIBUTES = {
    "get_value", "set_value", "system", "popen", "urlopen", "socket", "connect", "__builtins__", "__globals__",
    "__subclasses__", "__code__", "__dict__", "__import__",
}  # fmt: skip


@dataclass(frozen=True)
class ExportReport:
    """What went into one skill file, with the hashes of its sources."""

    task: Task
    workflow: str
    workflow_hash: str
    workflows: tuple[str, ...]
    sources: dict[str, str]
    export_hash: str


def sha256(text: str) -> str:
    """The SHA-256 of text, in hex."""
    return hashlib.sha256(text.encode()).hexdigest()


def import_roots(node: ast.Import | ast.ImportFrom) -> list[str]:
    """The top-level packages that an import statement imports."""
    if isinstance(node, ast.Import):
        return [alias.name.split(".")[0] for alias in node.names]
    return [(node.module or "").split(".")[0]]


def workflow_specs(workflow: Entry) -> dict[str, dict]:
    """The specs of the workflow and every workflow it uses. Raises ValueError for an agent or a tool node."""
    return {one.name: one.spec for one in flows_in(workflow)}


def uses_particle_modules(specs: dict[str, dict]) -> bool:
    """Whether a workflow needs the particle modules: it uses one of their steps, their camera survey or a survey scan."""
    for spec in specs.values():
        for node in (spec.get("nodes") or {}).values():
            step = step_module.steps.get(node.get("step", ""))
            if step and step.work.__module__.rsplit(".", 1)[-1] in PARTICLE_MODULES:
                return True
            if node.get("act") == "acquire.tem_particles" or survey_ports(
                "act", node.get("act"), node.get("with") or {}
            ):
                return True
    return False


PARTICLE_FUNCTIONS = '''def camera_only(microscope, **params):
    """Camera-only EDMORE experiment with X, Y and nominal return commands."""
    outputs = ParticleScope(microscope).act("acquire.tem_particles", **find_particles_inputs(params))
    return {**find_particles_result(outputs), "outputs": outputs}


def track(microscope, reference=None, *, mode=None, turn=None, **params):
    """One scan. Pass the previous raw reference or a calibrated overlapping reference."""
    inputs = find_particles_inputs(params)
    inputs["reference"] = reference
    if mode is not None:
        inputs["mode"] = mode
    if turn is not None:
        inputs["turn"] = turn
    record = run_flow(FLOW, ParticleScope(microscope), inputs, (Survey(),))
    if record["status"] != RunStatus.DONE:
        raise RuntimeError(record["error"])
    out = record["outputs"]
    local = [[(p["stage_x_m"] - out["origin_m"][0]) * 1e9, (p["stage_y_m"] - out["origin_m"][1]) * 1e9]
             for p in out["found"]]
    return {**find_particles_result(out), "local_positions_nm": local, **out}


def retrace(microscope, reference, *, tolerance_nm=10, max_corrections=3, **params):
    """Explicit opt-in return to a saved EDMORE reference, with image verification."""
    scope = ParticleScope(microscope)
    target = np.array(reference["stage_m"], float)
    errors = []
    for attempt in range(max_corrections + 1):
        scope.act("stage.move", x_m=float(target[0]), y_m=float(target[1]))
        result = track(microscope, reference, **params)
        delta = np.array(result["travel_m"])
        errors.append(math.hypot(*delta) * 1e9)
        if errors[-1] <= tolerance_nm:
            break
        target = np.array(result["reference"]["stage_m"]) - delta
    return {"verified": errors[-1] <= tolerance_nm, "errors_nm": errors, "result": result}
'''


def read_workflow(name: str, library: Library | None) -> tuple[Entry, str, str, list]:
    """The checked workflow, its hash, its generated code and its flows. Without a library, the shipped ones are read."""
    book = library or Drafts(Library(":memory:", seed=False), shipped=True)
    try:
        workflow = book.workflow(name).check()
        code, _ = generate(workflow)
        return workflow, workflow.hash(), code, flows_in(workflow)
    finally:
        if library is None:
            book.close()
            book.library.close()


def file_header(task: Task, workflow: str, workflow_hash: str, sources: dict[str, str]) -> str:
    """The docstring at the top of a skill file, with the hashes of its sources."""
    return (
        f'"""Skill {task} for challenge 3.13, exported from the workflow_server workflow {workflow}.\n\n'
        "Generated by workflow_server.export. Do not edit: change the workflow or the workflow_server source and export again.\n"
        f"Workflow hash: {workflow_hash}\n"
        + "".join(f"{path}: {digest}\n" for path, digest in sources.items())
        + '"""'
    )


def scope_name(specs: dict[str, dict], design: bool) -> str:
    """The scope class that a skill runs on. design says that a model chose the images itself, as notebook 04 asks."""
    if not uses_particle_modules(specs):
        return "DirectScope"
    nodes = [node for spec in specs.values() for node in (spec.get("nodes") or {}).values()]
    used = [step_module.steps[node["step"]] for node in nodes if node.get("step") in step_module.steps]
    if not design and not any(step.work.__module__.endswith(".image_nodes") for step in used):
        return "ParticleScope"
    survey = any(survey_ports("act", node.get("act"), node.get("with") or {}) for node in nodes)
    return "SurveyScope" if survey else "ImagingScope"


def run_function(boundary: TaskBoundary, scope: str, paired: bool) -> str:
    """The skill's run function, which the scorer calls."""
    extensions = ", (Survey(),)" if scope in ("ParticleScope", "SurveyScope") else ""
    return (
        "def run(microscope: Any, **params: Any) -> dict[str, Any]:\n"
        f"    inputs = {boundary.inputs.__name__}(params)\n"
        + ('    inputs["mode"] = "TEM_STEM"\n' if paired else "")
        + f"    record = run_flow(FLOW, {scope}(microscope), inputs{extensions})\n"
        '    if record["status"] != RunStatus.DONE:\n'
        "        raise RuntimeError(f\"{FLOW.name} {record['status']}: {record['error']}\")\n"
        f'    return {{**{boundary.result.__name__}(record["outputs"]), "outputs": plain(record["outputs"]),\n'
        '            "seconds": record["seconds"], "role_calls": record["role_calls"]}\n'
    )


def assemble(task: Task, library: Library | None = None, workflow_name: str = "") -> tuple[str, ExportReport]:
    """The text of the skill file for task, and a report of what went into it. workflow_name replaces the task's own workflow."""
    task = Task(task)
    boundary = replace(TASKS[task], workflow=workflow_name) if workflow_name else TASKS[task]
    workflow, workflow_hash, code, flows = read_workflow(boundary.workflow, library)
    specs = {one.name: one.spec for one in flows}
    design = getattr(library, "independent_imaging", False)
    if design:
        library.validate(specs[boundary.workflow])
    particle = uses_particle_modules(specs)
    mode = specs[boundary.workflow].get("inputs", {}).get("mode", {})
    paired = (
        particle
        and boundary.workflow == "find_particles_reference"
        and set(mode.get("choices", [])) == {"TEM_STEM", "STEM"}
    )
    extras = (
        task == Task.FIND_PARTICLES
        and boundary.workflow == "find_particles_reference"
        and "reference" in workflow.inputs
    )
    functions = list(dict.fromkeys([*boundary.helpers, boundary.inputs, boundary.result]))
    edges = "\n\n\n".join(inspect.getsource(function).rstrip() for function in functions)
    skill = {
        "name": task.value,
        "task": task.value,
        "instrument": "TEM",
        "description": boundary.description,
        "parameters": boundary.parameters,
        "workflow": boundary.workflow,
        "workflow_hash": workflow_hash,
    }
    if boundary.workflow == "find_particles_reference":
        skill.update(name=boundary.workflow, description=specs[boundary.workflow]["description"])
    tail = f"FLOW = {identifier(boundary.workflow)}\nSKILL = {skill!r}\n\n\n" + run_function(
        boundary, scope_name(specs, design), paired
    )
    if extras:
        tail += "\n\n" + PARTICLE_FUNCTIONS
    seeds = reads(code) | reads(tail) | step_seeds(flows) | {"Any"}
    modules = MODULES + PARTICLE_MODULES if particle else MODULES
    imports, core, sources = shake(modules, seeds, named(code) | named(tail) | named(edges))
    sources["workflow_server/challenge.py"] = sha256(
        (Path(__file__).parent / "challenge.py").read_text(encoding="utf-8")
    )
    chunks = [file_header(task, boundary.workflow, workflow_hash, sources), "\n".join(imports), *core]
    chunks += [
        f"# ---- the workflows, written out ----\n\n{code}",
        f"# ---- workflow_server/challenge.py ----\n\n{edges}",
        tail,
    ]
    text = "\n\n\n".join(chunks) + "\n"
    problems = check_skill(text)
    if problems:
        raise ValueError(f"the exported {task} fails its checks: " + "; ".join(problems))
    return text, ExportReport(
        task, boundary.workflow, workflow_hash, tuple(sorted(specs)), sources, sha256(text)
    )


def undefined_names(text: str) -> set[str]:
    """Names a function in text reads as globals that the module does not define, import or get from builtins."""
    table = symtable.symtable(text, "skill", "exec")
    known = (
        {symbol.get_name() for symbol in table.get_symbols() if symbol.is_assigned() or symbol.is_imported()}
        | set(dir(builtins))
        | {"__builtins__", "__name__", "__file__"}
    )
    missing: set[str] = set()
    tables = list(table.get_children())
    while tables:
        one = tables.pop()
        tables += one.get_children()
        missing |= {
            symbol.get_name() for symbol in one.get_symbols() if symbol.is_global() and symbol.is_referenced()
        } - known
    return missing


def check_skill(text: str) -> list[str]:
    """Static checks of a skill file. They are one gate, not a sandbox."""
    tree = ast.parse(text)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                bad.append("a relative import is left")
            bad += [f"imports {root}" for root in import_roots(node) if root not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.Call):
            bad += call_problems(node)
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
            bad.append(f"uses .{node.attr}")
        elif isinstance(node, ast.Name) and node.id == "__builtins__":
            bad.append("uses __builtins__")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and TWIN_CALL.search(node.value):
            bad.append(f"names a twin-only call: {node.value[:60]!r}")
    run = next((one for one in tree.body if isinstance(one, ast.FunctionDef) and one.name == "run"), None)
    if run is None or [a.arg for a in run.args.args] != ["microscope"] or run.args.kwarg is None:
        bad.append("needs def run(microscope, **params)")
    if not any(
        isinstance(one, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SKILL" for t in one.targets)
        for one in tree.body
    ):
        bad.append("needs SKILL")
    bad += [f"uses {name}, which the file does not define" for name in undefined_names(text)]
    return sorted(set(bad))


def call_problems(node: ast.Call) -> list[str]:
    """What check_skill refuses in one call: a forbidden function, a module named at run time, or pickles."""
    bad = []
    called = (
        node.func.id
        if isinstance(node.func, ast.Name)
        else node.func.attr
        if isinstance(node.func, ast.Attribute)
        else ""
    )
    fixed_name = (
        called in ("getattr", "setattr")
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
        and not node.args[1].value.startswith("_")
        and node.args[1].value not in FORBIDDEN_ATTRIBUTES | {"import_module"}
    )
    graph_compile = called == "compile" and isinstance(node.func, ast.Attribute)
    if called in FORBIDDEN_CALLS and not fixed_name and not graph_compile:
        bad.append(f"calls {called}")
    if called == "import_module" and not (
        node.args
        and isinstance(node.args[0], ast.Constant)
        and str(node.args[0].value).startswith(VENDOR + ".")
    ):
        bad.append("imports a module by a name that is not a constant AutoScript module")
    if any(word.arg == "allow_pickle" for word in node.keywords):
        bad.append("loads pickles")
    return bad


def skill_path(folder: str | Path, task: Task) -> Path:
    """Where export writes the task's file. The scorer reads only the files directly in the folder it is given."""
    return Path(folder) / f"{task}.py"


def export(
    folder: str | Path = "skills",
    tasks: list[Task] | None = None,
    library: Library | None = None,
) -> list[ExportReport]:
    """Write one skill file per task into folder, and export.json with the hashes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    reports = []
    for task in tasks or list(Task):
        text, report = assemble(task, library)
        skill_path(folder, task).write_text(text, encoding="utf-8", newline="\n")
        reports.append(report)
    index = folder / "export.json"
    known = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    known.update({str(report.task): asdict(report) for report in reports})
    index.write_text(json.dumps(known, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return reports


def score(
    task: Task,
    library: Library,
    name: str,
    challenges: str | Path,
    port: int = 7524,
    seeds: Sequence[int] = range(1, 4),
) -> dict:
    """Export workflow name as the task's skill file and score it with the organisers' scorer on the twin at port.

    challenges is the MLM3_Challenges folder. The scorer passes a seed by the end state alone;
    clean_success_rate also needs the skill to finish without an error."""
    if any(seed >= 101 for seed in seeds):
        raise ValueError("seeds 101-105 are the holdout; score candidates on the development seeds")
    try:
        text, report = assemble(task, library, name)
    except (KeyError, ValueError) as problem:
        return {
            "score": 0.0,
            "success_rate": 0.0,
            "clean_success_rate": 0.0,
            "problems": [str(problem.args[0]) if problem.args else repr(problem)],
        }
    folder = Path(tempfile.mkdtemp(prefix="skill_"))
    (folder / f"{task}.py").write_text(text, encoding="utf-8", newline="\n")
    if str(challenges) not in sys.path:
        sys.path.insert(0, str(challenges))
    from mlm3 import skills

    got = skills.evaluate(str(folder), seeds, [str(task)], port)["tasks"][str(task)]
    return {
        **got,
        "clean_success_rate": clean_rate(got.get("runs") or []),
        "export_hash": report.export_hash,
        "file": str(folder / f"{task}.py"),
    }


def clean_rate(runs: list[dict]) -> float:
    """The share of runs that passed and in which the skill raised no error."""
    return sum(bool(run.get("ok")) and not run.get("error") for run in runs) / len(runs) if runs else 0.0
