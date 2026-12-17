import json
from functools import partial

import anyio
import pytest
from conftest import BenchScope, workbench
from fastmcp import Client

from agent_skills.files import MARKER, SkillFolder
from agent_skills.server import make_server
from workflow_server.authoring import authoring
from workflow_server.authoring.skill_source import Skills
from workflow_server.graph.graph import run
from workflow_server.settings import AgentSettings, SkillSettings

drift = {
    "name": "check_focus_drift",
    "description": "Say if the focus drifted since the last measurement.",
    "inputs": {"defocus_m": {"type": "number", "unit": "m"}},
    "tools": ["optics.focus"],
    "answer": {"drifted": {"type": "boolean"}, "why": {"type": "string", "default": ""}},
    "skill": "Read the focus and compare it with defocus_m.\n\n## Lessons\n- One shift under 20 nm is noise.",
}

checked = {
    "name": "checked",
    "description": "Check that the focus did not drift.",
    "inputs": {},
    "nodes": {"check": {"agent": "coordinator", "skill": "check_focus_drift", "with": {"defocus_m": 1e-6}}},
    "edges": [["start", "check"], ["check", "end"]],
    "outputs": {"drifted": "{check.drifted}"},
}


class Script:
    """Stands in for the model: gives the turns it was handed, in order."""

    def __init__(self, *turns):
        self.turns, self.settings = list(turns), AgentSettings(model="script", max_turns=4)

    def name(self, agent):
        return "script"

    def ask(self, name, messages, tools, job):
        return "", [
            {"id": str(i), "name": call, "args": args} for i, (call, args) in enumerate(self.turns.pop(0))
        ]


@pytest.fixture
def folder(tmp_path):
    return SkillFolder(tmp_path / "agent_skills")


@pytest.fixture
def skilled(folder):
    folder.save(drift)
    drafts, skills = workbench(), Skills(SkillSettings(folder=str(folder.folder)))
    assert skills.sync(drafts) == []
    yield drafts, skills
    skills.close()
    drafts.close()
    drafts.library.close()


def test_a_saved_skill_reads_back_and_its_timeline_never_changes_it(folder):
    saved = folder.save(drift)
    assert saved.path == folder.folder / "shared" / "check_focus_drift.md"
    assert saved.spec == drift and saved.timeline == []
    line = folder.append("check_focus_drift", "run 1", "check", "answered", '{"drifted":\nfalse}')
    after = folder.read(saved.path)
    assert after.spec == saved.spec and after.hash == saved.hash
    assert after.timeline == [line] and line.endswith('answered | {"drifted": false}')
    changed = folder.save({**drift, "skill": drift["skill"] + "\n- Measure twice."})
    assert changed.spec["skill"].endswith("Measure twice.") and changed.timeline == [line]


def test_a_skill_written_by_hand_gets_the_marker_and_keeps_its_hash(folder):
    path = folder.folder / "tem" / "check_focus_drift.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\nname: check_focus_drift\ndescription: d\n---\nDo it.", encoding="utf-8")
    before = folder.read(path)
    folder.append("check_focus_drift", "answered")
    skill = folder.read(path)
    assert skill.spec["skill"] == "Do it." and len(skill.timeline) == 1 and skill.hash == before.hash
    assert path.read_text(encoding="utf-8").count(MARKER) == 1


@pytest.mark.parametrize(
    "spec, text, says",
    [
        ({**drift, "name": "evil\n"}, None, "lowercase"),
        ({**drift, "skill": f"one\n{MARKER}\ntwo"}, None, "would not read back"),
        (None, "no header", "YAML header"),
    ],
)
def test_a_bad_skill_is_refused(folder, spec, text, says):
    path = folder.folder / "check_focus_drift.md"
    with pytest.raises(ValueError, match=says):
        if spec:
            folder.save(spec)
        else:
            path.parent.mkdir(parents=True)
            path.write_text(text, encoding="utf-8")
            folder.read(path)


def test_the_skills_server_lists_saves_records_and_serves_prompts(folder):
    folder.save(drift)

    async def talk():
        async with Client(make_server(folder.folder)) as client:

            async def call(tool, **args):
                return json.loads((await client.call_tool(tool, args)).content[0].text)

            listed = await call("list_skills")
            recorded = await call("add_outcome", name="check_focus_drift", status="failed", where="run 1")
            missing = await call("add_outcome", name="nothing", status="failed")
            saved = await call("save_skill", spec={**drift, "name": "second", "skill": "Do it."})
            prompts = [prompt.name for prompt in await client.list_prompts()]
            text = (await client.get_prompt("second")).messages[0].content.text
            return listed, recorded, missing, saved, prompts, text

    listed, recorded, missing, saved, prompts, text = anyio.run(talk)
    assert listed["skills"][0] == {
        **listed["skills"][0],
        "spec": drift,
        "path": "shared/check_focus_drift.md",
    }
    assert recorded["ok"] and recorded["line"].endswith("run 1 | failed")
    assert not missing["ok"] and "no skill 'nothing'" in missing["problems"][0]
    assert saved["ok"] and prompts == ["check_focus_drift", "second"] and text.endswith("Do it.")
    assert len(folder.read(folder.paths()["check_focus_drift"]).timeline) == 1


def test_a_md_skill_becomes_an_agent_draft_that_a_run_does_not_change(skilled, folder):
    drafts, skills = skilled
    first = drafts.latest("check_focus_drift")
    assert first["author"] == "skill" and first["spec"] == drift
    folder.append("check_focus_drift", "run 1", "answered", "{}")
    assert skills.sync(drafts) == [] and drafts.latest("check_focus_drift")["version"] == first["version"]
    assert drafts.history("check_focus_drift")["runs"] == 1


def test_a_node_runs_its_skill_and_adds_a_line_to_its_timeline(skilled, folder):
    drafts, skills = skilled
    drafts.create(checked)
    model = Script([("read_optics_focus", {}), ("answer", {"drifted": False, "why": "same focus"})])
    record = run(
        drafts.workflow("checked"), BenchScope(), model=model, remember=partial(skills.heard, drafts)
    )
    assert record["status"] == "done", record["error"]
    (line,) = folder.read(folder.paths()["check_focus_drift"]).timeline
    assert f"run {record['run_id']} | check | answered" in line and '"drifted": false' in line


def test_patching_a_skill_writes_its_file_and_keeps_its_timeline(skilled, folder):
    drafts, skills = skilled
    folder.append("check_focus_drift", "run 1", "failed", "no answer")
    lessons = drift["skill"] + "\n- Answer within 3 turns."
    reply = authoring.manage(drafts, "patch", "check_focus_drift", {"skill": lessons}, skills=skills)
    assert reply["ok"], reply
    on_disk = folder.read(folder.paths()["check_focus_drift"])
    assert on_disk.spec["skill"] == lessons and len(on_disk.timeline) == 1
    assert skills.sync(drafts) == [] and drafts.latest("check_focus_drift")["spec"]["skill"] == lessons


def test_a_sync_leaves_out_bad_files_and_shipped_names_but_takes_the_rest(skilled, folder):
    drafts, skills = skilled
    (folder.folder / "notes.md").write_text("no header here", encoding="utf-8")
    folder.save({**drift, "name": "check_defocus"})
    folder.save({**drift, "name": "second"})
    problems = skills.sync(drafts)
    assert len(problems) == 2 and any("notes" in problem and "YAML header" in problem for problem in problems)
    assert "skill check_defocus has the name of a shipped entry, so it was left out" in problems
    assert (
        drafts.latest("check_defocus")["author"] == "shipped" and drafts.latest("second")["author"] == "skill"
    )


def test_nothing_becomes_a_skill_while_the_skills_server_is_away():
    drafts = workbench()
    skills = Skills(SkillSettings(url="http://127.0.0.1:9/mcp"))
    assert "did not answer" in skills.sync(drafts)[0]
    reply = authoring.manage(drafts, "create", "", {**drift}, skills=skills)
    assert not reply["ok"] and "did not answer" in reply["problems"][0]
    assert drafts.latest("check_focus_drift") is None
