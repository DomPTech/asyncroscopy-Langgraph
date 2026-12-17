import pytest

from agent_skills.files import MARKER, SkillFolder

drift = {
    "name": "check_focus_drift",
    "description": "Say if the focus drifted since the last measurement.",
    "inputs": {"defocus_m": {"type": "number", "unit": "m"}},
    "tools": ["optics.focus"],
    "answer": {"drifted": {"type": "boolean"}, "why": {"type": "string", "default": ""}},
    "skill": "Read the focus and compare it with defocus_m.\n\n## Lessons\n- One shift under 20 nm is noise.",
}


@pytest.fixture
def folder(tmp_path):
    return SkillFolder(tmp_path / "agent_skills")


def test_a_saved_skill_reads_back_as_the_same_agent_spec(folder):
    saved = folder.save(drift)
    assert saved.path == folder.folder / "shared" / "check_focus_drift.md"
    assert saved.spec == drift and saved.timeline == []
    assert folder.read(saved.path).spec == drift


def test_a_timeline_line_never_changes_the_skill(folder):
    before = folder.save(drift)
    line = folder.append(
        "check_focus_drift", "run 3fa2c1", "focus_until_good/check", "answered", '{"drifted":\nfalse}'
    )
    after = folder.read(before.path)
    assert after.spec == before.spec and after.hash == before.hash
    assert after.timeline == [line] and "\n" not in line and line.endswith('answered | {"drifted": false}')


def test_saving_a_changed_skill_keeps_its_timeline(folder):
    folder.save(drift)
    folder.append("check_focus_drift", "run 1", "failed", "no answer in 6 turns")
    changed = folder.save({**drift, "skill": drift["skill"] + "\n- Measure twice."})
    assert changed.spec["skill"].endswith("Measure twice.") and len(changed.timeline) == 1
    assert "no answer in 6 turns" in changed.timeline[0]


def test_a_skill_written_by_hand_gets_the_marker_before_its_first_line(folder):
    path = folder.folder / "tem" / "check_focus_drift.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\nname: check_focus_drift\ndescription: d\n---\nDo it.", encoding="utf-8")
    folder.append("check_focus_drift", "answered")
    skill = folder.read(path)
    assert skill.spec["skill"] == "Do it." and len(skill.timeline) == 1
    assert path.read_text(encoding="utf-8").count(MARKER) == 1


def test_the_first_run_on_a_skill_written_by_hand_keeps_its_hash(folder):
    path = folder.folder / "tem" / "check_focus_drift.md"
    path.parent.mkdir(parents=True)
    path.write_text("---\nname: check_focus_drift\ndescription: d\n---\nDo it.", encoding="utf-8")
    before = folder.read(path)
    folder.append("check_focus_drift", "answered")
    assert folder.read(path).hash == before.hash


def test_the_marker_in_the_header_is_not_the_timeline(folder):
    saved = folder.save({**drift, "description": f"quotes {MARKER} here"})
    folder.append("check_focus_drift", "run 1", "answered")
    changed = folder.save({**saved.spec, "skill": saved.spec["skill"] + "\n- Measure twice."})
    assert changed.hash != saved.hash and changed.spec["description"] == f"quotes {MARKER} here"
    assert len(changed.timeline) == 1 and "run 1" in changed.timeline[0]
    assert changed.path.read_text(encoding="utf-8").count(MARKER) == 2


def test_a_run_on_a_hand_written_file_with_the_marker_in_its_header_stays_out_of_the_skill(folder):
    path = folder.folder / "tem" / "check_focus_drift.md"
    path.parent.mkdir(parents=True)
    path.write_text(f"---\nname: check_focus_drift\ndescription: '{MARKER}'\n---\nDo it.", encoding="utf-8")
    folder.append("check_focus_drift", "answered")
    skill = folder.read(path)
    assert skill.spec["skill"] == "Do it." and len(skill.timeline) == 1


def test_a_name_that_ends_in_a_newline_is_refused(folder):
    with pytest.raises(ValueError, match="lowercase"):
        folder.save({**drift, "name": "evil\n"})


@pytest.mark.parametrize(
    "text, says",
    [
        ("no header", "YAML header"),
        ("---\n- a list\n---\nx", "keys and values"),
        ("---\nname: other\n---\nx", "name: check_focus_drift"),
    ],
)
def test_a_bad_file_is_refused(folder, text, says):
    path = folder.folder / "check_focus_drift.md"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=says):
        folder.read(path)


def test_two_files_with_one_name_are_refused(folder):
    for sub in ("tem", "stem"):
        (folder.folder / sub).mkdir(parents=True)
        (folder.folder / sub / "same.md").write_text("---\nname: same\n---\nx", encoding="utf-8")
    with pytest.raises(ValueError, match="two skills are named same"):
        folder.paths()


def test_the_skills_server_lists_saves_records_and_serves_prompts(folder):
    import json

    import anyio
    from fastmcp import Client

    from agent_skills.server import make_server

    folder.save(drift)
    server = make_server(folder.folder)

    async def talk():
        async with Client(server) as client:

            async def call(tool, **args):
                return json.loads((await client.call_tool(tool, args)).content[0].text)

            listed = await call("list_skills")
            recorded = await call(
                "add_outcome",
                name="check_focus_drift",
                status="failed",
                detail="gave no answer",
                where="run 1",
            )
            missing = await call("add_outcome", name="nothing", status="failed")
            saved = await call("save_skill", spec={**drift, "name": "second", "skill": "Do it."})
            prompts = [prompt.name for prompt in await client.list_prompts()]
            text = (await client.get_prompt("second")).messages[0].content.text
            return listed, recorded, missing, saved, prompts, text

    listed, recorded, missing, saved, prompts, text = anyio.run(talk)
    assert (
        listed["skills"][0]["spec"] == drift and listed["skills"][0]["path"] == "shared/check_focus_drift.md"
    )
    assert recorded["ok"] and recorded["line"].endswith("run 1 | failed | gave no answer")
    assert not missing["ok"] and "no skill 'nothing'" in missing["problems"][0]
    assert saved["ok"] and saved["runs"] == 0
    assert prompts == ["check_focus_drift", "second"] and text.endswith("Do it.")
    assert len(folder.read(folder.paths()["check_focus_drift"]).timeline) == 1


from functools import partial  # noqa: E402

from conftest import BenchScope, clean, workbench  # noqa: E402

from workflow_server.authoring import authoring  # noqa: E402
from workflow_server.authoring.skill_source import Skills  # noqa: E402
from workflow_server.graph.graph import run  # noqa: E402
from workflow_server.library.node_cards import proven  # noqa: E402
from workflow_server.settings import AgentSettings, SkillSettings  # noqa: E402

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
def skilled(folder):
    folder.save(drift)
    drafts, skills = workbench(), Skills(SkillSettings(folder=str(folder.folder)))
    assert skills.sync(drafts) == []
    yield drafts, skills
    skills.close()
    drafts.close()
    drafts.library.close()


def test_a_md_skill_becomes_an_agent_draft_that_a_run_does_not_change(skilled, folder):
    drafts, skills = skilled
    first = drafts.latest("check_focus_drift")
    assert first["author"] == "skill" and first["spec"] == drift
    folder.append("check_focus_drift", "run 1", "answered", "{}")
    assert skills.sync(drafts) == [] and drafts.latest("check_focus_drift")["version"] == first["version"]
    assert drafts.history("check_focus_drift")["runs"] == 1


def test_a_run_adds_a_line_to_the_timeline_of_the_skill_its_node_chose(skilled, folder):
    drafts, skills = skilled
    drafts.create(checked)
    model = Script([("read_optics_focus", {}), ("answer", {"drifted": False, "why": "same focus"})])
    record = run(
        drafts.workflow("checked"), BenchScope(), model=model, remember=partial(skills.heard, drafts)
    )
    assert record["status"] == "done", record["error"]
    timeline = folder.read(folder.paths()["check_focus_drift"]).timeline
    assert len(timeline) == 1 and f"run {record['run_id']} | check | answered" in timeline[0]
    assert '"drifted": false' in timeline[0]


def test_find_nodes_finds_a_skill_by_the_words_of_its_runs(skilled, folder):
    from workflow_server.library.search import Finder
    from workflow_server.settings import SearchSettings

    drafts, skills = skilled
    folder.append("check_focus_drift", "run 1", "failed", "astigmatism fooled the measurement")
    skills.sync(drafts)
    found = authoring.find(drafts, Finder(drafts, SearchSettings(model="")), "astigmatism", "agent")
    assert found["best"][0] == "agent check_focus_drift"
    assert "last failure" in found["agents"][0]["history"] and "astigmatism" in found["agents"][0]["history"]


def test_a_proof_pins_the_skill_and_a_new_lesson_makes_it_a_draft_again(skilled, folder):
    drafts, skills = skilled
    drafts.create(checked)
    drafts.library.admit(drafts, "checked", clean())
    assert drafts.library.latest("check_focus_drift")["spec"] == drift
    assert not proven(drafts, "checked").startswith("no")
    folder.save({**drift, "skill": drift["skill"] + "\n- Wait 2 s after a lens change."})
    skills.sync(drafts)
    assert proven(drafts, "checked").startswith("no")
    assert drafts.library.latest("check_focus_drift")["spec"] == drift


def test_patching_a_skill_writes_its_file_and_keeps_its_timeline(skilled, folder):
    drafts, skills = skilled
    folder.append("check_focus_drift", "run 1", "failed", "no answer")
    lessons = drift["skill"] + "\n- Answer within 3 turns."
    reply = authoring.manage(drafts, "patch", "check_focus_drift", {"skill": lessons}, skills=skills)
    assert reply["ok"] and "timeline" in reply["next"], reply
    on_disk = folder.read(folder.paths()["check_focus_drift"])
    assert on_disk.spec["skill"] == lessons and len(on_disk.timeline) == 1
    assert skills.sync(drafts) == [] and drafts.latest("check_focus_drift")["spec"]["skill"] == lessons
    assert len(authoring.view(drafts, "check_focus_drift", "timeline", skills)["timeline"]) == 1


def test_a_new_agent_becomes_a_skill_file_and_cannot_be_deleted_by_a_model(skilled, folder):
    drafts, skills = skilled
    reply = authoring.manage(drafts, "create", "", {**drift, "name": "second"}, skills=skills)
    assert reply["ok"] and (folder.folder / "shared" / "second.md").exists()
    refused = authoring.manage(drafts, "delete", "second", skills=skills)
    assert not refused["ok"] and "a person deletes its file" in refused["problems"][0]


def test_a_skill_cannot_take_the_name_of_a_shipped_agent(skilled, folder):
    drafts, skills = skilled
    folder.save({**drift, "name": "check_defocus"})
    assert skills.sync(drafts) == ["skill check_defocus has the name of a shipped entry, so it was left out"]
    assert drafts.latest("check_defocus")["author"] == "shipped"


def test_a_server_without_skills_is_as_before():
    from workflow_server.server import make_server

    server = make_server(workbench())
    assert server.skills is None and server.runner.remember is None


def test_a_patch_keeps_a_lesson_that_a_person_added_by_hand(skilled, folder):
    drafts, skills = skilled
    by_hand = drift["skill"] + "\n- Added by a person."
    folder.save({**drift, "skill": by_hand})
    assert authoring.manage(
        drafts, "patch", "check_focus_drift", {"description": "New words."}, skills=skills
    )["ok"]
    on_disk = folder.read(folder.paths()["check_focus_drift"]).spec
    assert on_disk["skill"] == by_hand and on_disk["description"] == "New words."


def test_create_never_replaces_a_skill_file_that_could_not_come_in(skilled, folder):
    drafts, skills = skilled
    waiting = folder.save({**drift, "name": "later", "tools": ["not_made_yet"]})
    assert any("later" in problem for problem in skills.sync(drafts))
    reply = authoring.manage(drafts, "create", "", {**drift, "name": "later"}, skills=skills)
    assert not reply["ok"] and "already a skill file named later" in reply["problems"][0]
    assert folder.read(waiting.path).spec["tools"] == ["not_made_yet"]


def test_a_skill_is_not_changed_while_the_skills_server_is_away(skilled):
    drafts, _ = skilled
    reply = authoring.manage(drafts, "patch", "check_focus_drift", {"description": "New words."})
    assert not reply["ok"] and "skills server is not connected" in reply["problems"][0]
    assert drafts.latest("check_focus_drift")["author"] == "skill"


def test_a_skill_text_is_stored_as_its_file_gives_it_back(skilled):
    drafts, skills = skilled
    assert authoring.manage(
        drafts, "create", "", {**drift, "name": "tidy", "skill": "Do it.\n"}, skills=skills
    )["ok"]
    first = drafts.latest("tidy")
    assert first["spec"]["skill"] == "Do it."
    assert skills.sync(drafts) == [] and drafts.latest("tidy")["version"] == first["version"]


def test_one_sync_takes_a_skill_that_names_a_later_skill(skilled, folder):
    drafts, skills = skilled
    folder.save({**drift, "name": "z_helper", "inputs": {}})
    folder.save({**drift, "name": "a_boss", "tools": ["z_helper"]})
    assert skills.sync(drafts) == []
    assert drafts.latest("a_boss")["author"] == "skill"


def test_a_bad_file_stops_no_other_skill(skilled, folder):
    drafts, skills = skilled
    (folder.folder / "notes.md").write_text("no header here", encoding="utf-8")
    folder.save({**drift, "name": "second"})
    problems = skills.sync(drafts)
    assert len(problems) == 1 and "notes" in problems[0] and "YAML header" in problems[0]
    assert drafts.latest("second")["author"] == "skill"


def test_a_skill_whose_file_is_gone_leaves_the_drafts_unless_a_workflow_uses_it(skilled, folder):
    drafts, skills = skilled
    spare = folder.save({**drift, "name": "spare"})
    skills.sync(drafts)
    drafts.create(checked)
    spare.path.unlink()
    folder.paths()["check_focus_drift"].unlink()
    problems = skills.sync(drafts)
    assert drafts.latest("spare") is None
    assert drafts.latest("check_focus_drift") and "used by checked" in problems[0]


def test_nothing_is_written_when_the_guide_is_too_long(skilled, folder):
    drafts, skills = skilled
    reply = authoring.manage(
        drafts, "create", "", {**drift, "name": "long"}, guide="x" * 100_001, skills=skills
    )
    assert not reply["ok"] and "long" not in folder.paths()


def test_a_node_named_timeline_is_still_shown(skilled):
    drafts, _ = skilled
    drafts.create(
        {
            **checked,
            "nodes": {"timeline": checked["nodes"]["check"]},
            "edges": [["start", "timeline"], ["timeline", "end"]],
            "outputs": {"drifted": "{timeline.drifted}"},
        }
    )
    assert "node" in authoring.view(drafts, "checked", "timeline")


def test_a_node_runs_its_skill_on_the_model_the_skill_names(skilled, folder):
    drafts, skills = skilled
    folder.save({**drift, "model": "a-tuned-model"})
    skills.sync(drafts)
    drafts.create(checked)
    assert (
        drafts.workflow("checked").children()["coordinator+check_focus_drift"].spec["model"]
        == "a-tuned-model"
    )


@pytest.mark.parametrize(
    "change, key, expected",
    [
        ({"tools": None}, "tools", None),
        ({"max_turns": None}, "max_turns", None),
        ({"answer": {"why": None}}, "answer", {"drifted": {"type": "boolean"}}),
    ],
)
def test_a_patch_that_removes_a_key_reaches_the_draft(skilled, folder, change, key, expected):
    drafts, skills = skilled
    folder.save({**drift, "max_turns": 6})
    skills.sync(drafts)
    assert authoring.manage(drafts, "patch", "check_focus_drift", change, skills=skills)["ok"]
    stored = drafts.latest("check_focus_drift")["spec"]
    assert stored.get(key) == expected and stored == folder.read(folder.paths()["check_focus_drift"]).spec
    assert skills.sync(drafts) == []


@pytest.mark.parametrize("header", ["description: 42", "description: 2026-12-16"])
def test_a_header_that_cannot_be_a_prompt_stops_no_other_skill(folder, header):
    from agent_skills.server import make_server

    folder.save(drift)
    (folder.folder / "odd.md").write_text(f"---\nname: odd\n{header}\n---\nx", encoding="utf-8")
    skills = Skills(SkillSettings(folder=str(folder.folder)))
    drafts = workbench()
    problems = skills.sync(drafts)
    assert len(problems) == 1 and "odd" in problems[0] and drafts.latest("check_focus_drift")
    assert make_server(folder.folder)
    skills.close()


def test_a_duplicate_name_stops_no_other_skill(skilled, folder):
    drafts, skills = skilled
    for sub in ("tem", "stem"):
        (folder.folder / sub).mkdir(parents=True, exist_ok=True)
        (folder.folder / sub / "notes.md").write_text("---\nname: notes\n---\nx", encoding="utf-8")
    assert authoring.manage(
        drafts, "patch", "check_focus_drift", {"description": "New words."}, skills=skills
    )["ok"]
    folder.append("check_focus_drift", "run 1", "answered", "{}")
    assert len(folder.read(folder.path_of("check_focus_drift")).timeline) == 1


def test_a_fence_line_in_a_text_is_refused_before_anything_is_written(skilled, folder):
    drafts, skills = skilled
    before = folder.path_of("check_focus_drift").read_text(encoding="utf-8")
    reply = authoring.manage(
        drafts,
        "patch",
        "check_focus_drift",
        {"description": "Checks drift.\n\n---\nSecond part."},
        skills=skills,
    )
    assert reply["ok"] or folder.path_of("check_focus_drift").read_text(encoding="utf-8") == before
    assert folder.read(folder.path_of("check_focus_drift")).spec["name"] == "check_focus_drift"
    with pytest.raises(ValueError, match="would not read back"):
        folder.save({**drift, "skill": f"one\n{MARKER}\ntwo"})


def test_a_skill_with_the_name_of_a_shipped_agent_stays_out_even_when_that_agent_is_not_here(folder):
    from workflow_server.library.library import Drafts, Library

    folder.save({**drift, "name": "focus_judge"})
    drafts, skills = Drafts(Library(":memory:", seed=False)), Skills(SkillSettings(folder=str(folder.folder)))
    assert skills.sync(drafts) == ["skill focus_judge has the name of a shipped entry, so it was left out"]
    assert drafts.latest("focus_judge") is None
    skills.close()


def test_nothing_becomes_a_skill_while_the_skills_server_is_away(folder):
    drafts = workbench()
    skills = Skills(SkillSettings(url="http://127.0.0.1:9/mcp"))
    assert "did not answer" in skills.sync(drafts)[0]
    reply = authoring.manage(drafts, "create", "", {**drift}, skills=skills)
    assert (
        not reply["ok"]
        and "did not answer" in reply["problems"][0]
        and drafts.latest("check_focus_drift") is None
    )


def test_one_sync_removes_two_gone_skills_when_one_uses_the_other(skilled, folder):
    drafts, skills = skilled
    helper = folder.save({**drift, "name": "z_helper", "inputs": {}})
    boss = folder.save({**drift, "name": "a_boss", "tools": ["z_helper"]})
    skills.sync(drafts)
    helper.path.unlink()
    boss.path.unlink()
    assert skills.sync(drafts) == []
    assert drafts.latest("a_boss") is None and drafts.latest("z_helper") is None


def test_an_empty_model_line_keeps_the_model_of_the_agent(skilled, folder):
    drafts, skills = skilled
    folder.save({**drift, "model": None})
    skills.sync(drafts)
    drafts.create(checked)
    assert "model" not in drafts.workflow("checked").children()["coordinator+check_focus_drift"].spec


def test_a_workflow_that_uses_a_skill_can_never_be_exported_or_proven_for_a_task(skilled, tmp_path):
    from workflow_server.authoring.proving import prove
    from workflow_server.export import export

    drafts, _ = skilled
    drafts.create(checked)
    with pytest.raises(ValueError, match="uses the agent"):
        export.assemble("tem_autofocus", drafts, "checked")
    scored = export.score("tem_autofocus", drafts, "checked", tmp_path)
    assert scored["score"] == 0.0 and "uses the agent" in scored["problems"][0]

    def judge(task, library, name):
        from workflow_server.library.library import Verdict

        found = export.score(task, library, name, tmp_path)
        return Verdict(task, "bench", [], found["score"], found["problems"])

    outcome = prove("tem_autofocus", drafts, "checked", judge)
    assert not outcome.verdict.proven and drafts.library.proof("checked") is None
    assert not {"skill_source", "agent_skills"} & set(export.MODULES)


def test_a_relative_skill_folder_is_in_the_repository():
    from workflow_server.authoring.skill_source import repository, skill_folder

    assert skill_folder("agent_skills") == repository / "agent_skills"
    assert (repository / "agent_skills" / "server.py").exists()


@pytest.mark.parametrize(
    "spoil, comes_in",
    [
        (lambda text: text.replace("tools:", "tools: [optics.focsu]\nold_tools:"), False),
        (lambda text: text.replace("description:", "description: [unclosed\nx:"), False),
        (lambda text: "\ufeff" + text.replace("Say", "Now say"), True),
    ],
    ids=["unknown tool", "yaml typo", "byte-order mark"],
)
def test_a_patch_never_writes_over_a_hand_edit_that_did_not_come_in(skilled, folder, spoil, comes_in):
    drafts, skills = skilled
    path = folder.path_of("check_focus_drift")
    path.write_text(spoil(path.read_text(encoding="utf-8")), encoding="utf-8")
    edited = path.read_text(encoding="utf-8")
    skills.sync(drafts)
    reply = authoring.manage(drafts, "patch", "check_focus_drift", {"max_turns": 3}, skills=skills)
    assert reply["ok"] == comes_in
    if comes_in:
        assert "Now say" in path.read_text(encoding="utf-8-sig")
    else:
        assert "changed by hand" in reply["problems"][0] and path.read_text(encoding="utf-8") == edited


@pytest.mark.parametrize(
    "text", ["Line one  \nline two.", "Ends with a space. ", "A\r\nB", "Para.\n   \nNext."]
)
def test_ordinary_skill_text_is_saved(folder, text):
    saved = folder.save({**drift, "name": "plain", "skill": text})
    assert saved.spec["skill"] == text.replace("\r\n", "\n").strip()


def test_a_model_cannot_create_a_skill_with_a_shipped_name(folder):
    from workflow_server.library.library import Drafts, Library

    drafts, skills = Drafts(Library(":memory:", seed=False)), Skills(SkillSettings(folder=str(folder.folder)))
    skills.sync(drafts)
    reply = authoring.manage(drafts, "create", "", {**drift, "name": "focus_judge"}, skills=skills)
    assert not reply["ok"] and "shipped" in reply["problems"][0] and folder.path_of("focus_judge") is None
    skills.close()


def test_a_skills_server_that_hung_is_not_asked_again_at_once():
    import socket
    import time

    with socket.socket() as hung:
        hung.bind(("127.0.0.1", 0))
        hung.listen()
        skills = Skills(SkillSettings(url=f"http://127.0.0.1:{hung.getsockname()[1]}/mcp"))
        skills.seconds = 0.5
        drafts = workbench()
        skills.sync(drafts)
        start = time.monotonic()
        assert "hung less than" in skills.sync(drafts)[0] and time.monotonic() - start < 0.2


def test_a_refusal_from_the_skills_server_blocks_nothing_after_it(skilled, folder):
    drafts, skills = skilled
    bad = authoring.manage(
        drafts, "create", "", {**drift, "name": "marked", "skill": f"a\n{MARKER}\nb"}, skills=skills
    )
    assert not bad["ok"]
    assert authoring.manage(drafts, "create", "", {**drift, "name": "marked"}, skills=skills)["ok"]
    assert authoring.manage(drafts, "patch", "check_focus_drift", {"max_turns": 3}, skills=skills)["ok"]


def test_a_patch_never_brings_back_a_deleted_skill_file(skilled, folder):
    drafts, skills = skilled
    drafts.create(checked)
    folder.path_of("check_focus_drift").unlink()
    reply = authoring.manage(drafts, "patch", "check_focus_drift", {"max_turns": 3}, skills=skills)
    assert not reply["ok"] and "was deleted" in reply["problems"][0]
    assert folder.path_of("check_focus_drift") is None


def test_a_hand_edit_keeps_the_guide_of_its_skill(skilled, folder):
    drafts, skills = skilled
    assert authoring.manage(drafts, "patch", "check_focus_drift", {}, guide="How to use it.", skills=skills)[
        "ok"
    ]
    path = folder.path_of("check_focus_drift")
    path.write_text(path.read_text(encoding="utf-8").replace("Say", "Now say"), encoding="utf-8")
    skills.sync(drafts)
    assert drafts.latest("check_focus_drift")["guide"] == "How to use it."


def test_one_sync_takes_a_helper_dropped_and_deleted_in_one_edit(skilled, folder):
    drafts, skills = skilled
    helper = folder.save({**drift, "name": "z_helper", "inputs": {}})
    folder.save({**drift, "name": "a_boss", "tools": ["z_helper"]})
    skills.sync(drafts)
    folder.save({**drift, "name": "a_boss", "tools": []})
    helper.path.unlink()
    assert skills.sync(drafts) == [] and drafts.latest("z_helper") is None


def test_an_empty_model_line_gives_one_hash(skilled, folder):
    drafts, skills = skilled
    path = folder.path_of("check_focus_drift")
    path.write_text(path.read_text(encoding="utf-8").replace("name:", "model:\nname:", 1), encoding="utf-8")
    skills.sync(drafts)
    assert authoring.manage(drafts, "patch", "check_focus_drift", {"max_turns": 3}, skills=skills)["ok"]
    version = drafts.latest("check_focus_drift")["version"]
    assert skills.sync(drafts) == [] and drafts.latest("check_focus_drift")["version"] == version


def mcp_threads() -> int:
    import threading

    return sum(thread.name == "mcp link" and thread.is_alive() for thread in threading.enumerate())


def test_many_calls_use_one_connection_and_close_leaves_none(folder):
    folder.save(drift)
    before = mcp_threads()
    skills = Skills(SkillSettings(folder=str(folder.folder)))
    for _ in range(10):
        skills.cards()
    assert mcp_threads() == before + 1
    skills.close()
    assert mcp_threads() == before


def test_calls_at_once_open_one_connection(folder):
    from concurrent.futures import ThreadPoolExecutor

    folder.save(drift)
    before = mcp_threads()
    skills = Skills(SkillSettings(folder=str(folder.folder)))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: skills.cards(), range(8)))
    assert mcp_threads() == before + 1
    skills.close()


def test_a_lost_connection_is_closed_and_made_again(folder):
    import time

    from workflow_server.core.roles import ScopeError

    folder.save(drift)
    skills = Skills(SkillSettings(folder=str(folder.folder)))
    lost = skills.link

    def broken(*_):
        raise ScopeError("list_skills failed: connection reset") from ConnectionResetError()

    lost.call = broken
    with pytest.raises(ScopeError):
        skills.cards()
    assert skills.cards()[0] and skills.link is not lost
    for _ in range(50):
        if not lost.thread.is_alive():
            break
        time.sleep(0.1)
    assert not lost.thread.is_alive()
    skills.close()


def test_a_refusal_keeps_the_connection(skilled):
    _, skills = skilled
    link = skills.link
    with pytest.raises(Exception, match="there is no skill"):
        skills.timeline("no_such_skill")
    assert skills.link is link


def test_syncs_at_once_after_files_are_deleted_raise_nothing(skilled, folder):
    from concurrent.futures import ThreadPoolExecutor

    drafts, skills = skilled
    made = [folder.save({**drift, "name": f"s{n}"}) for n in range(6)]
    skills.sync(drafts)
    for skill in made:
        skill.path.unlink()
    with ThreadPoolExecutor(6) as pool:
        found = list(pool.map(lambda _: drafts.add_skills(*skills.cards()), range(6)))
    assert found == [[]] * 6 and all(drafts.latest(f"s{n}") is None for n in range(6))
