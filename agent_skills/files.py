"""Skills as Markdown files: a YAML header, the skill text with its Lessons, then a timeline of runs below a marker.

The header and the text above the marker are the skill. The timeline only grows: one line is added per run and the
part above the marker is never touched by it, so a run never changes the skill."""

import hashlib
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

Spec = dict[str, Any]
MARKER = "<!-- timeline: one line per run, newest last; not part of the skill -->"
FENCE = "---"
name_rule = re.compile(r"[a-z][a-z0-9_]*")


@dataclass(frozen=True)
class Skill:
    spec: Spec
    timeline: list[str]
    hash: str
    path: Path


class SkillFolder:
    """The skills in one folder and its subfolders. The subfolders only sort the files.

    Override parse and render to change the file format, and stamp to change how a timeline line begins."""

    marker = MARKER
    new_in = "shared"

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.lock = threading.Lock()

    def files(self) -> dict[str, list[Path]]:
        """The skill files by name, the file name without .md. A name with two files is a mistake."""
        found: dict[str, list[Path]] = {}
        for path in sorted(self.folder.rglob("*.md")):
            if name_rule.fullmatch(path.stem):
                found.setdefault(path.stem, []).append(path)
        return found

    def paths(self) -> dict[str, Path]:
        """Raises when two files have one name."""
        found = self.files()
        twice = [name for name, paths in found.items() if len(paths) > 1]
        if twice:
            raise ValueError(f"two skills are named {twice[0]}: {', '.join(map(str, found[twice[0]]))}")
        return {name: paths[0] for name, paths in found.items()}

    def path_of(self, name: str) -> Path | None:
        """The file of skill name, or None. Raises only when this name has two files."""
        paths = self.files().get(name) or []
        if len(paths) > 1:
            raise ValueError(f"two skills are named {name}: {', '.join(map(str, paths))}")
        return paths[0] if paths else None

    def scan(self) -> tuple[list[Skill], dict[str, str]]:
        """The skills that can be read, and why each other skill file cannot, by name. One bad file stops no other."""
        skills, broken = [], {}
        for name, paths in self.files().items():
            if len(paths) > 1:
                broken[name] = f"two files are named {name}.md: {', '.join(map(str, paths))}"
                continue
            try:
                skills.append(self.read(paths[0]))
            except (OSError, ValueError, yaml.YAMLError) as problem:
                broken[name] = f"{paths[0]}: {problem}"
        return skills, broken

    def all(self) -> list[Skill]:
        return self.scan()[0]

    def read(self, path: Path) -> Skill:
        text = path.read_text(encoding="utf-8-sig")
        spec, timeline = self.parse(text)
        if spec.get("name") != path.stem:
            raise ValueError(f"{path}: the header must say name: {path.stem}")
        if not isinstance(spec.get("description", ""), str):
            raise ValueError(f"{path}: description must be text; put it in quotes")
        above = self.split(text.replace("\r\n", "\n"))[0].rstrip()
        return Skill(spec, timeline, hashlib.sha256(above.encode()).hexdigest(), path)

    def split(self, text: str) -> tuple[str, str]:
        """The text above the marker and the text below it. Only the first marker below the header counts."""
        lines = text.split("\n")
        bare = [line.rstrip() for line in lines]
        if bare[0] != FENCE or FENCE not in bare[1:]:
            raise ValueError(f"a skill file begins with a YAML header between two {FENCE} lines")
        body_at = sum(len(line) + 1 for line in lines[: 2 + bare[1:].index(FENCE)])
        at = text.find(self.marker, body_at)
        return (text, "") if at < 0 else (text[:at], text[at + len(self.marker) :])

    def parse(self, text: str) -> tuple[Spec, list[str]]:
        above, tail = self.split(text.replace("\r\n", "\n"))
        lines = above.split("\n")
        end = 1 + [line.rstrip() for line in lines][1:].index(FENCE)
        header = yaml.safe_load("\n".join(lines[1:end])) or {}
        if not isinstance(header, dict) or "skill" in header:
            raise ValueError("the header must be keys and values, and the skill text goes below it")
        header = {key: value for key, value in header.items() if value is not None}
        body = "\n".join(lines[end + 1 :])
        timeline = [line for line in tail.split("\n") if line.startswith("- ")]
        return {**header, "skill": body.strip()}, timeline

    def render(self, spec: Spec) -> str:
        """The part of a file above the marker, with the marker."""
        header = {key: value for key, value in spec.items() if key != "skill"}
        written = yaml.safe_dump(header, sort_keys=False, allow_unicode=True, width=120)
        return f"{FENCE}\n{written}{FENCE}\n{str(spec.get('skill', '')).strip()}\n\n{self.marker}\n"

    def save(self, spec: Spec) -> Skill:
        """Write a new or changed skill. The timeline of a skill that exists stays as it is.

        The file is written only when it reads back as the same skill, so no text can break the file."""
        name = str(spec.get("name", ""))
        if not name_rule.fullmatch(name):
            raise ValueError("name must be lowercase letters, digits and underscores, starting with a letter")
        if not isinstance(spec.get("description", ""), str):
            raise ValueError("description must be text")
        spec = {key: value for key, value in spec.items() if value is not None}
        spec["skill"] = str(spec.get("skill", "")).replace("\r\n", "\n").strip()
        text = self.render(spec)
        if self.parse(text)[0] != spec:
            raise ValueError(
                f"skill {name} would not read back the same from its file: a text may hold a {FENCE} line or the marker"
            )
        with self.lock:
            path = self.path_of(name) or self.folder / self.new_in / f"{name}.md"
            old = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n") if path.exists() else ""
            try:
                tail = self.split(old)[1].lstrip("\n") if old else ""
            except ValueError:
                tail = old.partition(self.marker)[2].lstrip("\n")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + tail, encoding="utf-8", newline="\n")
        return self.read(path)

    def stamp(self) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M")

    def append(self, name: str, *parts: str) -> str:
        """Add one line to the timeline of skill name: the time, then parts joined by |. Returns the line."""
        path = self.path_of(name)
        if path is None:
            raise KeyError(f"there is no skill {name!r}")
        flat = [" ".join(str(part).split()) for part in (self.stamp(), *parts)]
        line = "- " + " | ".join(part for part in flat if part)
        with self.lock:
            text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
            start = "" if text.endswith("\n") else "\n"
            if self.split(text)[0] == text:
                start += f"\n{self.marker}\n"
            with path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(start + line + "\n")
        return line
