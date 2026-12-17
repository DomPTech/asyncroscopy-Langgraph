"""The skills MCP server: each .md skill as an MCP prompt, and three tools to list, save and record skills.

It knows nothing of microscopes or workflows, so the folder and this package can move to another repository."""

from pathlib import Path
from typing import Any

import yaml
from fastmcp import FastMCP
from fastmcp.prompts import Prompt

from .files import Skill, SkillFolder

Reply = dict[str, Any]
recent = 20


def prompt_text(skill: Skill) -> str:
    return f"# Skill: {skill.spec['name']}\n\n{skill.spec.get('description', '')}\n\n{skill.spec['skill']}"


def card(skill: Skill, folder: Path, lines: int = recent) -> Reply:
    return {
        "spec": skill.spec,
        "hash": skill.hash,
        "path": skill.path.relative_to(folder).as_posix(),
        "runs": len(skill.timeline),
        "timeline": skill.timeline[-lines:] if lines > 0 else skill.timeline,
    }


def fail(problem: Exception) -> Reply:
    return {"ok": False, "problems": [str(problem.args[0]) if problem.args else type(problem).__name__]}


def make_server(folder: str | Path, name: str = "agent_skills") -> FastMCP:
    """A server for the skills in folder. Files changed by hand are seen by list_skills at once, and as prompts after a restart."""
    skills = SkillFolder(folder)
    mcp = FastMCP(
        name,
        instructions="Skills for agents, as Markdown. Each skill is also a prompt. list_skills gives each one with its latest runs.",
        on_duplicate="replace",
    )

    def publish(skill: Skill) -> None:
        text = prompt_text(skill)

        def read() -> str:
            return text

        mcp.add_prompt(
            Prompt.from_function(read, name=skill.spec["name"], description=skill.spec.get("description"))
        )

    def load() -> tuple[list[Skill], dict[str, str]]:
        """The skills that can be read and served as prompts, and why each other one cannot."""
        readable, broken = skills.scan()
        served = []
        for one in readable:
            try:
                publish(one)
                served.append(one)
            except Exception as problem:
                broken[one.spec["name"]] = f"{one.path}: it cannot be a prompt: {problem}"
        return served, broken

    load()

    @mcp.tool
    def list_skills(name: str = "", lines: int = recent) -> Reply:
        """Every skill, or the one named: its spec, the hash of its text, its file, how many runs it has, and its
        latest timeline lines. lines 0 gives the whole timeline. broken says why each other skill file cannot be read."""
        try:
            readable, broken = load()
            found = [one for one in readable if name in ("", one.spec["name"])]
            if name and not found:
                raise KeyError(broken.get(name) or f"there is no skill {name!r}")
            shown = {key: why for key, why in broken.items() if name in ("", key)}
            return {"ok": True, "skills": [card(one, skills.folder, lines) for one in found], "broken": shown}
        except (OSError, KeyError, ValueError) as problem:
            return fail(problem)

    @mcp.tool
    def save_skill(spec: dict[str, Any]) -> Reply:
        """Write a new or changed skill. spec is an agent spec; its skill text becomes the body. The timeline stays."""
        try:
            saved = skills.save(spec)
        except (OSError, ValueError, yaml.YAMLError) as problem:
            return fail(problem)
        publish(saved)
        return {"ok": True, **card(saved, skills.folder)}

    @mcp.tool
    def add_outcome(name: str, status: str, detail: str = "", where: str = "") -> Reply:
        """Add one line to a skill's timeline: where it ran (run id and node), how it ended, and its answer or error."""
        try:
            return {"ok": True, "line": skills.append(name, where, status, detail)}
        except (OSError, KeyError, ValueError) as problem:
            return fail(problem)

    return mcp
