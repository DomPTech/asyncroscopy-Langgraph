import json
import re
from pathlib import Path
from typing import Any, Iterable

from .graph import SKILL, Agent, close_to, condition, entry, is_agent, node_kinds, routes
from .library import Author, Library, Row
from .roles import Role, Rule, Rules, TextEnum, ValueType, roles
from .scope import plain
from .search import Finder, Item
from .standalone import RunRecord, RunStatus, Spec
from .steps import steps
from .tools import Card, tool_inputs


class Action(TextEnum):
    """What draft_workflow does with a spec."""
    CREATE = "create"
    PATCH = "patch"
    DELETE = "delete"
    CHECK = "check"


class FoundKind(TextEnum):
    """The kinds of thing find_nodes searches."""
    WORKFLOW = "workflow"
    AGENT = "agent"
    ROLE = "role"
    STEP = "step"
    TOOL = "tool"


manual_name = "write_a_workflow"
manual = Path(__file__).parent / "guides" / f"{manual_name}.md"
shares = (((FoundKind.WORKFLOW, FoundKind.AGENT), 3), ((FoundKind.ROLE,), 2), ((FoundKind.STEP,), 2))
parts = ("guide", "spec", "mermaid", "lessons", "runs", "versions")
longest_guide = 6000
Reply = dict[str, Any]
Here = dict[str, Any] | None


def fail(problems: str | Iterable[str], next: str) -> Reply:
    return {"ok": False, "problems": [problems] if isinstance(problems, str) else list(problems), "next": next}


def say(problem: BaseException) -> str:
    return str(problem.args[0]) if problem.args else type(problem).__name__


def unpack(value: Any, name: str) -> Any:
    if not isinstance(value, str):
        return value
    text = re.sub(r"^```\w*\s*|\s*```$", "", value.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError as problem:
        near = text[max(0, problem.pos - 30):problem.pos + 30]
        raise ValueError(f"{name} is text that is not valid JSON: {problem.msg} at character {problem.pos}, near {near!r}. Send {name} as one JSON object, with double quotes") from problem


def lower_ends(edge: Any) -> Any:
    def place(value: Any) -> Any:
        return value.lower() if value in ("START", "END") else value
    if isinstance(edge, list):
        return [place(value) for value in edge]
    if isinstance(edge, dict):
        return {key: place(value) if key in ("from", "to", "otherwise") else value for key, value in edge.items()}
    return edge


def read_spec(spec: Any, name: str) -> Spec:
    spec = unpack(spec, "spec")
    if spec is None:
        spec = {}
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be an object, not {type(spec).__name__}")
    spec = {key: unpack(value, key) if key in ("inputs", "nodes", "edges", "outputs", "restore", "answer", "tools") else value for key, value in spec.items()}
    if isinstance(spec.get("edges"), list):
        spec["edges"] = [lower_ends(edge) for edge in spec["edges"]]
    if name and spec.get("name", name) != name:
        raise ValueError(f"name is {name!r} but spec.name is {spec['name']!r}; use the same name in both")
    return spec


def describe(rule: Rule) -> str:
    text = " ".join(part for part in (rule.get("type", ValueType.ANY), rule.get("unit", "")) if part)
    if rule.get("min") is not None or rule.get("max") is not None:
        text += f", {rule.get('min', '')} to {rule.get('max', '')}"
    if rule.get("choices"):
        text += f", one of {', '.join(map(str, rule['choices']))}"
    if "default" in rule:
        text += ", optional" if rule["default"] in (None, "") else f", default {rule['default']}"
    return text + (f": {rule['doc']}" if rule.get("doc") else "")


def ports(rules: Rules) -> dict[str, str]:
    return {name: describe(rule) for name, rule in rules.items()}


def role_card(role: Role) -> Reply:
    card = {"role": role.name, "does": role.doc}
    if role.can_act:
        card.update(act_with=ports(role.sets), act_gives=ports(role.outputs(False)))
    if role.can_read:
        card["read_gives"] = ports(role.outputs(True))
    return card


def step_card(name: str) -> Reply:
    return {"step": name, "does": steps[name].doc, "with": ports(steps[name].inputs), "gives": ports(steps[name].outputs)}


def tool_card(card: Card, connected: set[str] | None) -> Reply:
    shown = {"tool": card["name"], "does": card["description"][:600], "with": ports(tool_inputs(card)), "gives": {"value": "what the tool returns", "images": "the pictures it returns, drawn for the eye"}}
    if card["role"]:
        shown["role"] = card["role"]
    if connected is not None and card["name"] not in connected:
        shown["can_run"] = False
        shown["note"] = f"the server {card['server']} is not connected now"
    return shown


def tests(library: Library, name: str) -> str:
    record = library.record(name)
    if not record["runs"]:
        return "this version has not run yet"
    took = f", about {record['mean_seconds']} s" if record["mean_seconds"] is not None else ""
    return f"{record['finished']} of {record['runs']} runs finished on {', '.join(record['backends'])}{took}"


def items(library: Library) -> list[Item]:
    found = []
    for row in library.all():
        spec = row["spec"]
        body = spec.get("skill", "") + "\n" + row["guide"] if is_agent(spec) else row["guide"]
        found.append({"kind": FoundKind.AGENT if is_agent(spec) else FoundKind.WORKFLOW, "name": row["name"], "about": spec["description"], "body": body, "row": row})
    for name, role in roles.items():
        found.append({"kind": FoundKind.ROLE, "name": name, "about": role.doc, "body": json.dumps({**ports(role.sets), **ports(role.gives)})})
    for name, step in steps.items():
        found.append({"kind": FoundKind.STEP, "name": name, "about": step.doc, "body": json.dumps({**ports(step.inputs), **ports(step.outputs)})})
    for name, card in library.tools().items():
        found.append({"kind": FoundKind.TOOL, "name": name, "about": card["description"][:1500], "body": f"{card['role']} {' '.join(card['inputs'].get('properties') or {})}", "card": card})
    return found


def entry_card(library: Library, row: Row, here: Here) -> Reply:
    spec = row["spec"]
    card = {"name": row["name"], "summary": spec["description"], "status": "shipped", "inputs": spec.get("inputs") or {},
            "outputs": spec.get("answer") or list(spec.get("outputs") or {}), "can_run": None}
    try:
        one = entry(spec, library)
        needs, outside, agents = one.roles(), one.outside(), one.agents()
        card["tests"] = tests(library, row["name"])
    except (KeyError, ValueError) as problem:
        card.update(can_run=False, tests=say(problem))
        return card
    card["servers"] = needed_servers(needs, outside)
    card["deterministic"] = not agents
    if agents:
        card["agents"] = agents
    if here:
        missing = sorted(needs - set(here["roles"])) + sorted(outside - set(here["tools"]))
        card["can_run"] = not missing and (not agents or here["model"])
        if missing:
            card["missing_roles"] = missing
        if agents and not here["model"]:
            card["missing_model"] = "no agent model is set in the config"
    if row["author"] != Author.SHIPPED:
        card["note"] = f"written by {row['author']}; {card['tests']}"
    return card


def needed_servers(needs: set[str], outside: set[str]) -> list[str]:
    """The servers a workflow needs connected: "microscope" for its roles, and the server of each tool node."""
    return sorted({tool.split(".", 1)[0] for tool in outside} | ({"microscope"} if needs else set()))


def ready_first(card: Reply) -> tuple[int, int, str]:
    """Sort key: workflows that can run now first, then by how many servers they need."""
    return ({True: 0, None: 1, False: 2}[card["can_run"]], len(card.get("servers") or ()), card["name"])


def show_item(library: Library, item: Item, here: Here) -> Reply:
    if item["kind"] in (FoundKind.WORKFLOW, FoundKind.AGENT):
        return entry_card(library, item["row"], here)
    if item["kind"] == FoundKind.ROLE:
        return {**role_card(roles[item["name"]]), **({"can_run": item["name"] in here["roles"]} if here else {})}
    if item["kind"] == FoundKind.STEP:
        return step_card(item["name"])
    return tool_card(item["card"], here["tools"] if here else None)


def find(library: Library, finder: Finder, query: str = "", kind: str = "", limit: int = 10, here: Here = None) -> Reply:
    kind = str(kind or "").strip().lower().rstrip("s")
    if kind and kind not in list(FoundKind):
        return fail(f"there is no kind {kind!r}", f"use one of {', '.join(FoundKind)}, or leave kind empty")
    everything = [item for item in items(library) if kind in ("", item["kind"])]
    query = str(query or "").strip()
    if not query:
        cards = [entry_card(library, item["row"], here) for item in everything if item["kind"] == FoundKind.WORKFLOW]
        reply = {"ok": True, "workflows": sorted(cards, key=ready_first)}
        for word in (FoundKind.AGENT, FoundKind.ROLE, FoundKind.STEP):
            reply[f"{word}s"] = {item["name"]: item["about"] for item in everything if item["kind"] == word}
        listed = {}
        for item in everything:
            if item["kind"] == FoundKind.TOOL:
                listed.setdefault(item["card"]["server"], []).append(item["card"]["tool"])
        return {**reply, "tools": listed, "next": "call find_nodes with the task, or with exact names such as \"optics.focus contrast\", to see inputs and outputs"}
    by_name = {}
    for item in everything:
        by_name.setdefault(item["name"], []).append(item)
    asked = list(dict.fromkeys(word for word in re.split(r"[\s,]+", query) if word in by_name))
    chosen, how = [item for word in asked for item in by_name[word]], "by name"
    if not asked or len(asked) < len(re.split(r"[\s,]+", query)):
        order, how = finder.rank(query, everything)
        ranked = [everything[i] for i in order if everything[i] not in chosen]
        sure = [item for kinds, places in shares for item in [one for one in ranked if one["kind"] in kinds][:places]]
        room = max(0, limit - len(chosen) - len(sure))
        others = [item for item in ranked if item not in sure][:room]
        chosen += [item for item in ranked if item in sure or item in others]
    if not chosen:
        return fail(f"nothing matches {query!r}", f"search again in other words, or leave the query empty to list all names. Search was {how}")
    reply = {"ok": True, "best": [f"{item['kind']} {item['name']}" for item in chosen], "search": how}
    for word in FoundKind:
        shown = [show_item(library, item, here) for item in chosen if item["kind"] == word]
        if shown or word is FoundKind.WORKFLOW:
            reply[f"{word}s"] = shown
    lessons = library.lessons(text=query)[:3]
    if lessons:
        reply["lessons"] = lessons
    reply["next"] = ("these are the closest, best first, and not always a fit. Run a workflow with run_workflow. To build one, use these as nodes: {\"act\": role, \"with\": {...}}, "
                     f"{{\"read\": role}}, {{\"step\": name}}, {{\"tool\": name}}, {{\"agent\": name}} or {{\"workflow\": name}}. The manual is view_workflow with name {manual_name}")
    return reply


def outline(spec: Spec) -> str:
    lines = []
    for name, node in spec["nodes"].items():
        kind = next(kind for kind in node_kinds if kind in node)
        given = f" {json.dumps(node['with'])}" if node.get("with") else ""
        skill = f" skill {node[SKILL]}" if SKILL in node else ""
        lines.append(f"{name}: {kind} {node[kind]}{skill}{given}{' (collect)' if node.get('collect') else ''}")
    return "\n".join(lines)


def drawn(spec: Spec) -> dict[str, Any]:
    def place(name: str) -> str:
        return {"start": "START", "end": "END"}.get(name, name)

    nodes = {name: {"block": next(f"{kind} {node[kind]}" for kind in node_kinds if kind in node) + (f" skill {node[SKILL]}" if SKILL in node else "")}
             for name, node in spec["nodes"].items()}
    edges = []
    for edge in routes(spec["edges"]):
        entry = {"from": place(edge["from"]), "to": place(edge["to"])}
        if edge["when"] is not None:
            entry.update(when=condition(edge), otherwise=place(edge["otherwise"]))
        if edge["max_visits"] is not None:
            entry["max_visits"] = edge["max_visits"]
        edges.append(entry)
    return {"nodes": nodes, "edges": edges}


def sections(text: str) -> dict[str, str]:
    found = re.split(r"^## (.+)$", text, flags=re.M)
    return dict(zip([title.strip() for title in found[1::2]], [body.strip() for body in found[2::2]]))


def view_manual(part: str) -> Reply:
    text = manual.read_text(encoding="utf-8")
    if part.lower() in ("", "guide", "spec"):
        return {"ok": True, "name": manual_name, "guide": text}
    for title, body in sections(text).items():
        if part.lower() in title.lower():
            return {"ok": True, "name": manual_name, "part": title, "guide": body}
    return fail(f"the manual has no part {part!r}", f"use one of: {', '.join(sections(text))}")


def view(library: Library, name: str, part: str = "") -> Reply:
    name, part = str(name or "").strip(), str(part or "").strip()
    if name == manual_name:
        return view_manual(part)
    row = library.latest(name)
    if not row:
        names = [found["name"] for found in library.all()]
        return fail(f"there is no workflow {name!r}.{close_to(name, names)}", f"workflows: {', '.join(names) or 'none'}. The authoring manual is {manual_name}")
    spec, head = row["spec"], {"ok": True, "name": name, "version": row["version"]}
    if part in (spec.get("nodes") or {}):
        return {**head, "part": part, "node": spec["nodes"][part]}
    if part == "guide":
        return {**head, "guide": row["guide"]}
    if part == "spec":
        return {**head, "spec": spec}
    if part == "lessons":
        return {**head, "lessons": library.lessons(name)}
    if part == "versions":
        return {**head, "versions": library.rows("select version, author, request, deleted from versions where name=? order by version desc limit 20", (name,))}
    if part == "runs":
        return {**head, "runs": [{"run_id": run["run_id"], "status": run["status"], "inputs": run["inputs"], "outputs": plain(run["outputs"], 6), "error": run["error"],
                                  "seconds": run["seconds"], "backend": run["backend"]} for run in library.runs(name, 5)]}
    try:
        workflow = entry(spec, library)
        if part == "mermaid" and not is_agent(spec):
            return {**head, "mermaid": workflow.mermaid()}
        record, workflow_hash = tests(library, name), workflow.hash()
    except (KeyError, ValueError) as problem:
        record, workflow_hash = say(problem), row["hash"]
    if part:
        return fail(f"{name} has no part {part!r}", f"use one of: {', '.join([*parts, *(spec.get('nodes') or {})])}")
    guide = row["guide"]
    if len(guide) > longest_guide:
        guide = guide[:longest_guide] + "\n[cut; view part guide for all of it]"
    reply = {**head, "hash": workflow_hash, "description": spec["description"], "inputs": spec.get("inputs") or {}, "guide": guide, "tests": record}
    if is_agent(spec):
        reply.update({key: spec[key] for key in ("skill", "tools", "answer", "model", "max_turns") if spec.get(key)}, kind=FoundKind.AGENT)
    else:
        reply.update(outputs=spec.get("outputs") or {}, graph=drawn(spec), source=outline(spec))
    lessons = library.lessons(name)[:3]
    if lessons:
        reply["lessons"] = lessons
    return {**reply, "next": f"start it with run_workflow. For more, give part: {', '.join(parts)} or a node name"}


def manage(library: Library, action: str, name: str = "", spec: Any = None, guide: str | None = None, reason: str = "", author: Author = Author.AGENT,
           finder: Finder | None = None) -> Reply:
    action, name = str(action or "").strip().lower(), str(name or "").strip()
    if action not in list(Action):
        return fail(f"there is no action {action!r}", f"use one of: {', '.join(Action)}")
    try:
        spec = read_spec(spec, name)
    except ValueError as problem:
        return fail(say(problem), "nothing was saved. Send spec again as one JSON object")
    name = name or str(spec.get("name", ""))
    if name == manual_name:
        return fail(f"{manual_name} is the manual's name", "choose another name")
    if action == Action.DELETE:
        return remove(library, name)
    exists = library.latest(name)
    if action == Action.PATCH and not exists:
        names = [row["name"] for row in library.all()]
        return fail(f"there is no workflow {name!r} to patch.{close_to(name, names)}", f"use action create for a new workflow. Workflows: {', '.join(names) or 'none'}")
    if action == Action.CREATE and exists:
        return fail(f"there is already a workflow named {name}", "use action patch to change it, or choose another name")
    if guide is not None and not isinstance(guide, str):
        return fail("guide must be Markdown text", "nothing was saved. Send guide as text")
    if not spec and guide is None:
        return fail("spec is missing", f"send the workflow as an object in spec. Call view_workflow with name {manual_name} for the format")
    try:
        workflow = entry(library.merged(name, spec) if exists else {"name": name, **spec}, library)
        bad = workflow.problems() or (library.breaks(workflow) if exists and not library.is_shipped(name) else [])
    except (KeyError, TypeError, ValueError) as problem:
        bad = [say(problem)]
    if bad:
        again = (f"nothing was saved. Fix these and call draft_workflow with action {action} again. "
                 + ("Send only what changes, but every changed node complete and all edges" if exists else "Send the whole spec"))
        return fail(bad, f"{again}. Call find_nodes with the names for the inputs and outputs of a role, step or tool, or view_workflow with name {manual_name} for the format")
    more = {} if isinstance(workflow, Agent) else {"mermaid": workflow.mermaid()}
    left = sorted(workflow.leaves())
    if left:
        more["leaves_changed"] = (f"{', '.join(left)}. After a run these stay at the last value that the workflow set. If one must come back to its start, also after an error, "
                                  f"name it in restore, for example \"restore\": [\"{left[0]}\"]")
    if not exists and finder:
        near = [item for item in items(library) if item["kind"] == (FoundKind.AGENT if isinstance(workflow, Agent) else FoundKind.WORKFLOW)]
        order = finder.rank(workflow.spec["description"], near)[0][:3]
        more["similar"] = {near[i]["name"]: near[i]["about"] for i in order}
    if action == Action.CHECK:
        return {"ok": True, "name": workflow.name, "hash": workflow.hash(), "saved": False, **more,
                "next": f"it is valid but not saved. Call draft_workflow with action {Action.PATCH if exists else Action.CREATE} to save it"}
    if exists and workflow.spec == exists["spec"] and guide in (None, exists["guide"]):
        return fail("the patch changes nothing", "send the nodes, edges, inputs, outputs or guide that must be different")
    try:
        if exists:
            made = library.patch(name, spec, guide, author, reason)
        else:
            made = library.create(workflow.spec, guide or "", author, reason)
    except (KeyError, ValueError) as problem:
        return fail(say(problem), "nothing was saved")
    if made.get("kept"):
        return {"ok": True, **made, **more, "next": f"saved as {made['name']}; the shipped {made['kept']} is unchanged. Test it with run_workflow and name {made['name']}, "
                f"and patch {made['name']} from now on"}
    return {"ok": True, **made, **more, "next": "saved. Test it with run_workflow. If the run fails, patch the workflow and say in reason what was wrong"
            + (". If one of the similar ones already does this task, delete yours and use that one" if more.get("similar") else "")}


def remove(library: Library, name: str) -> Reply:
    if library.latest(name) and library.is_shipped(name):
        return fail(f"{name} is a shipped workflow, so an agent cannot delete it", "nothing was deleted")
    try:
        return {"ok": True, **library.delete(name), "next": "deleted. Its old versions and runs stay in the database"}
    except KeyError as problem:
        return fail(say(problem), f"workflows: {', '.join(row['name'] for row in library.all()) or 'none'}")
    except ValueError as problem:
        return fail(say(problem), "first patch or delete the workflows that use it")


def changes_between(old: Spec, new: Spec) -> list[str]:
    changed = []
    for key in sorted(set(old) | set(new)):
        before, after = old.get(key), new.get(key)
        if before == after:
            continue
        if isinstance(before, dict) and isinstance(after, dict):
            changed += [f"{key}.{part}" for part in sorted(set(before) | set(after)) if before.get(part) != after.get(part)]
        else:
            changed.append(key)
    return changed


def learn(library: Library, record: RunRecord) -> dict[str, str] | None:
    if record["status"] != RunStatus.DONE:
        return None
    before = next((run for run in library.runs(record["workflow"], 2) if run["run_id"] != record["run_id"]), None)
    if not before or before["status"] != RunStatus.FAILED or before["hash"] == record["hash"] or before["backend"] != record["backend"]:
        return None
    if any(record["inputs"][key] != value for key, value in before["inputs"].items() if key in record["inputs"]):
        return None
    now = library.latest(record["workflow"])
    old = (library.rows("select spec from versions where name=? and hash=? order by version desc limit 1", (record["workflow"], before["hash"]))
           or library.rows("select spec from versions where name=? and created<=? order by version desc limit 1", (record["workflow"], before["started"])))
    if not now or not old or library.workflow(record["workflow"]).hash() != record["hash"]:
        return None
    changed = changes_between(json.loads(old[0]["spec"]), now["spec"])
    if not changed:
        return None
    fix = f"{now['request']} (changed {', '.join(changed)})" if now["request"] else f"changed {', '.join(changed)}"
    library.add_lesson(record["workflow"], before["error"], fix)
    return {"problem": before["error"], "fix": fix}
