import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

project = Path(__file__).resolve().parents[1]
configs = project / "configs"
working = project / "outputs" / "startup"


@dataclass(frozen=True)
class Setting:
    path: str
    kind: str = "str"
    label: str = ""
    help: str = ""


@dataclass(frozen=True)
class Column:
    title: str
    read: Callable
    write: Callable | None = None


@dataclass(frozen=True)
class Rows:
    label: str
    columns: tuple
    new: dict
    path: str = "servers"


def read_yaml(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"there is no config file {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, UnicodeDecodeError) as problem:
        raise ValueError(f"{path.name} is not valid YAML: {problem}") from problem
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} must be a YAML mapping")
    return raw


def yaml_text(raw):
    return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)


def write_yaml(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.part")
    part.write_text(yaml_text(raw), encoding="utf-8")
    os.replace(part, path)


def get_path(raw, path):
    for part in path.split("."):
        raw = raw.get(part) if isinstance(raw, dict) else None
    return raw


def set_path(raw, path, value):
    *parents, last = path.split(".")
    for part in parents:
        if not isinstance(raw.get(part), dict):
            if value is None:
                return
            raw[part] = {}
        raw = raw[part]
    if value is None:
        raw.pop(last, None)
    else:
        raw[last] = value


def to_text(kind, value):
    if value is None:
        return ""
    return yaml.safe_dump(value, default_flow_style=True, width=10**6).strip() if kind == "yaml" else str(value)


def from_text(kind, text):
    text = text.strip()
    if not text:
        return None
    if kind == "str":
        return text
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text
