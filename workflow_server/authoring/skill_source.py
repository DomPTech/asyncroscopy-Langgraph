"""The link to the agent_skills server: the skills it holds, saving a skill, and adding a run to a skill's timeline."""

import json
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..library.library import Author
from ..microscopes.call_mcp_server import Link
from ..settings import SkillSettings

if TYPE_CHECKING:
    from ..graph.graph import Agent
    from ..library.library import Drafts, Library

Card = dict[str, Any]
repository = Path(__file__).parents[2]


def skill_folder(folder: str) -> Path:
    """The folder of the .md skills. A relative folder is in the repository, wherever the program was started."""
    return Path(folder) if Path(folder).is_absolute() else repository / folder


class Skills:
    """The agent_skills server at settings.url, or one serving settings.folder in this process.

    Override line to change what a run writes into a skill's timeline."""

    seconds = 5.0
    pause = 30.0

    def __init__(self, settings: SkillSettings) -> None:
        """Name the skills server. It connects when first used."""
        self.settings, self.connected = settings, None
        self.synced = False
        self.failed_at = -self.pause
        self.lock = threading.Lock()

    @property
    def link(self) -> Link:
        """The connection, made when it is first needed and made again after it was lost.

        Link.alive is not used: it pings, and a FastMCP 4 server does not answer ping."""
        with self.lock:
            if self.connected is not None and not self.connected.thread.is_alive():
                self.connected = None
            if self.connected is None:
                self.connected = self.connect()
            return self.connected

    def forget(self, link: Link) -> None:
        """Stop using link and close it on a side thread, because a Link may wait up to 10 s to close."""
        with self.lock:
            mine = self.connected is link
            if mine:
                self.connected = None
        if mine:
            threading.Thread(target=link.close, name="skills link close", daemon=True).start()

    def connect(self) -> Link:
        """A new connection. It is made on a side thread, because a Link that fails waits up to 10 s to close."""
        if self.settings.url:
            target: Any = self.settings.url
        else:
            from agent_skills.server import make_server  # noqa: I001  the skills package stays free of workflow_server

            target = make_server(skill_folder(self.settings.folder))
        made: dict[str, Any] = {}

        def make() -> None:
            """Open the Link, and close it when connect stopped waiting for it."""
            try:
                made["link"] = Link(target, timeout=self.seconds)
            except Exception as problem:
                made["problem"] = problem
            if made.get("late") and "link" in made:
                made["link"].close()

        maker = threading.Thread(target=make, name="skills link", daemon=True)
        maker.start()
        maker.join(3 * self.seconds)
        made["late"] = maker.is_alive()
        if "link" in made:
            return made["link"]
        raise made.get("problem") or ConnectionError(
            f"the skills server gave no answer within {self.seconds:g} s"
        )

    def ask(self, tool: str, **args: Any) -> dict[str, Any]:
        """Call a tool of the skills server. After a call hangs, refuse calls for pause seconds."""
        if time.monotonic() - self.failed_at < self.pause:
            raise ConnectionError(f"the skills server hung less than {self.pause:.0f} s ago")
        started, link = time.monotonic(), None
        try:
            link = self.link
            reply = link.call(tool, args)
        except Exception as problem:
            hung = time.monotonic() - started >= self.seconds
            if hung:
                self.failed_at = time.monotonic()
            if link is not None and (hung or problem.__cause__ is not None or not link.thread.is_alive()):
                self.forget(link)
            raise
        if not isinstance(reply, dict) or not reply.get("ok"):
            problems = reply.get("problems") if isinstance(reply, dict) else [str(reply)]
            raise ValueError(f"the skills server refused {tool}: {'; '.join(map(str, problems or []))}")
        return reply

    def cards(self) -> tuple[list[Card], dict[str, str]]:
        """Each skill's spec, hash, file, number of runs and latest timeline lines; and why each other file cannot be read."""
        reply = self.ask("list_skills")
        return reply["skills"], reply.get("broken") or {}

    def timeline(self, name: str) -> list[str]:
        """Every line of one skill's timeline, oldest first."""
        return self.ask("list_skills", name=name, lines=0)["skills"][0]["timeline"]

    def save(self, spec: dict[str, Any]) -> Card:
        """Write an agent's spec as a .md skill, and return its card."""
        return self.ask("save_skill", spec=spec)

    def line(self, outcome: dict[str, Any]) -> tuple[str, str]:
        """The status and the detail of one run: the answer when there is one, else the error."""
        detail = (
            json.dumps(outcome["answer"], ensure_ascii=False)
            if "answer" in outcome
            else outcome.get("error", "")
        )
        return str(outcome.get("status", "")), str(detail)[:500]

    def record(self, name: str, where: str, outcome: dict[str, Any]) -> None:
        """Add a run to the timeline of skill name. A failed write is printed and never fails the run."""
        status, detail = self.line(outcome)
        try:
            self.ask("add_outcome", name=name, status=status, detail=detail, where=where)
        except Exception as problem:
            print(f"the run of skill {name} was not recorded: {problem}", file=sys.stderr)

    def sync(self, drafts: "Drafts") -> list[str]:
        """Bring new and changed skills into drafts. Returns why skills were left out, or why none could be read."""
        try:
            cards = self.cards()
        except Exception as problem:
            self.synced = False
            return [f"the skills server did not answer: {problem}"]
        self.synced = True
        return drafts.add_skills(*cards)

    def heard(self, library: "Library", agent: "Agent", where: str, outcome: dict[str, Any]) -> None:
        """Record how an agent ended, in the timeline of its skill, when that skill is a .md skill."""
        skill = agent.parts[-1] if agent.parts else agent
        row = library.latest(skill.name)
        if row and row["author"] == Author.SKILL:
            self.record(skill.name, where, outcome)

    def close(self) -> None:
        """Close the connection."""
        with self.lock:
            link, self.connected = self.connected, None
        if link:
            link.close()


def open_skills(settings: SkillSettings) -> Skills | None:
    """The skills server that settings name, or None when they name none. It connects when first used."""
    return Skills(settings) if settings.url or settings.folder else None
