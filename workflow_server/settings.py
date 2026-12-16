import ipaddress
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

name_rule = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
default_port = 8006
tops = {"app", "mcp", "library", "microscope", "servers", "agent", "search"}
keys = {"mcp": {"name", "http_host", "http_port", "allow_network"}, "library": {"database"},
        "agent": {"url", "model", "key_env", "workspace", "max_turns", "timeout_s", "context"}, "search": {"url", "model"}}
server_keys = {"url", "autoscript", "token_env", "device", "enabled", "exclude"}


@dataclass(frozen=True)
class ServerSettings:
    name: str
    url: str = ""
    autoscript: str = ""
    token_env: str = ""
    device: str = ""
    exclude: tuple[str, ...] = ()

    def token(self) -> str | None:
        if not self.token_env:
            return None
        if not os.environ.get(self.token_env):
            raise ValueError(f"server {self.name} needs a token in the environment variable {self.token_env}, which is not set")
        return os.environ[self.token_env]


@dataclass(frozen=True)
class AgentSettings:
    url: str = "http://127.0.0.1:11434"
    model: str = ""
    key_env: str = ""
    max_turns: int = 12
    timeout_s: float = 300.0
    context: int = 32768
    workspace: str = ""


@dataclass(frozen=True)
class SearchSettings:
    url: str = "http://127.0.0.1:11434"
    model: str = "nomic-embed-text"


@dataclass(frozen=True)
class Settings:
    name: str = "workflow_server"
    http_host: str = "127.0.0.1"
    http_port: int = default_port
    allow_network: bool = False
    database: str = ""
    microscope: str = ""
    app: str = ""
    servers: tuple[ServerSettings, ...] = ()
    agent: AgentSettings = field(default_factory=AgentSettings)
    search: SearchSettings = field(default_factory=SearchSettings)


def is_loopback(host: Any) -> bool:
    try:
        return ipaddress.ip_address(str(host).strip("[]")).is_loopback
    except ValueError:
        return str(host).lower() == "localhost"


def server_settings(name: Any, given: Any) -> ServerSettings:
    if not name_rule.match(str(name)):
        raise ValueError(f"server name {name!r} must be lowercase letters, digits and underscores, starting with a letter")
    if not isinstance(given, dict):
        raise ValueError(f"server {name} must have url, or autoscript for a simulator")
    extra = sorted(set(given) - server_keys)
    if extra:
        raise ValueError(f"server {name} has unknown keys {', '.join(extra)}; it takes {', '.join(sorted(server_keys))}")
    url, autoscript = str(given.get("url") or "").strip(), str(given.get("autoscript") or "").strip()
    if bool(url) == bool(autoscript):
        raise ValueError(f"server {name} needs either url or autoscript")
    if url:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"server {name}: {url!r} is not an http address")
        if parts.username or parts.password:
            raise ValueError(f"server {name}: put the token in an environment variable and name it in token_env, not in the address")
    elif not re.match(r"^[^:/\s]+:\d{1,5}$", autoscript):
        raise ValueError(f"server {name}: autoscript must be HOST:PORT, not {autoscript!r}")
    exclude = given.get("exclude") or []
    if not isinstance(exclude, list) or not all(isinstance(one, str) for one in exclude):
        raise ValueError(f"server {name}: exclude must be a list of tool names; * stands for any letters")
    return ServerSettings(str(name), url, autoscript, str(given.get("token_env") or ""), str(given.get("device") or ""), tuple(exclude))


def section(raw: dict[str, Any], name: str, problems: list[str]) -> dict[str, Any]:
    value = raw.get(name) or {}
    if not isinstance(value, dict):
        problems.append(f"{name} must be a mapping")
        return {}
    extra = sorted(set(value) - keys[name])
    if extra:
        problems.append(f"{name} has unknown keys {', '.join(extra)}; it takes {', '.join(sorted(keys[name]))}")
    return {key: item for key, item in value.items() if key in keys[name] and (item not in (None, "") or (name, key, item) == ("search", "model", ""))}


def number(given: dict[str, Any], key: str, kind: type, low: float, high: float, problems: list[str], where: str) -> None:
    value = given.get(key)
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float) if kind is float else int) or not low <= value <= high):
        problems.append(f"{where}.{key} must be a number from {low} to {high}, not {value!r}")


def from_raw(raw: Any) -> Settings:
    if not isinstance(raw, dict):
        raise ValueError("the config must be a YAML mapping")
    problems = []
    extra = sorted(set(raw) - tops)
    if extra:
        problems.append(f"unknown keys {', '.join(map(str, extra))}; a config has {', '.join(sorted(tops))}")
    mcp, library, agent, search = (section(raw, name, problems) for name in ("mcp", "library", "agent", "search"))
    for where, given_section, names in (("mcp", mcp, ("name", "http_host")), ("library", library, ("database",)), ("agent", agent, ("url", "model", "key_env", "workspace")),
                                        ("search", search, ("url", "model"))):
        for key in names:
            if key in given_section and not isinstance(given_section[key], str):
                problems.append(f"{where}.{key} must be text, not {given_section[key]!r}")
    for key in ("microscope", "app"):
        if raw.get(key) is not None and not isinstance(raw[key], str):
            problems.append(f"{key} must be text, not {raw[key]!r}")
    number(mcp, "http_port", int, 1, 65535, problems, "mcp")
    number(agent, "max_turns", int, 1, 100, problems, "agent")
    number(agent, "context", int, 2048, 1048576, problems, "agent")
    number(agent, "timeout_s", float, 1, 3600, problems, "agent")
    allow = mcp.get("allow_network", False)
    if not isinstance(allow, bool):
        problems.append("mcp.allow_network must be true or false")
    if not allow and not is_loopback(mcp.get("http_host", "127.0.0.1")):
        problems.append(f"mcp.http_host {mcp['http_host']} reaches beyond this computer and this server has no login; use 127.0.0.1, or set mcp.allow_network to true")
    servers = []
    given = raw.get("servers") or {}
    if not isinstance(given, dict):
        problems.append("servers must be a mapping of name to url or autoscript")
        given = {}
    for name, entry in given.items():
        if isinstance(entry, dict) and entry.get("enabled") is False:
            continue
        try:
            servers.append(server_settings(name, entry))
        except ValueError as problem:
            problems.append(str(problem))
    microscope = str(raw.get("microscope") or "")
    if microscope and microscope not in [server.name for server in servers]:
        problems.append(f"microscope is {microscope!r}, which is not one of the enabled servers")
    if problems:
        raise ValueError("; ".join(problems))
    return Settings(database=str(library.get("database", "")), microscope=microscope, app=str(raw.get("app") or ""), servers=tuple(servers),
                    agent=AgentSettings(**agent), search=SearchSettings(**search), **mcp)


def read_settings(path: str | Path) -> Settings:

    path = Path(path)
    if not path.exists():
        raise ValueError(f"there is no config file {path}")
    try:
        return from_raw(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    except yaml.YAMLError as problem:
        raise ValueError(f"{path.name} is not valid YAML: {problem}") from problem
