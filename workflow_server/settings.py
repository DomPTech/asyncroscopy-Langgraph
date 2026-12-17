"""The YAML config: which servers to connect, which one is the microscope, and the models. Every mistake is listed at once."""

import ipaddress
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

name_rule = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
bench_rule = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
default_port = 8006
tops = {"app", "mcp", "library", "log", "microscope", "servers", "agent", "search", "skills"}
keys = {
    "mcp": {"name", "http_host", "http_port", "allow_network"},
    "library": {"database"},
    "agent": {"url", "model", "key_env", "max_turns", "timeout_s", "context", "workspace"},
    "search": {"url", "model"},
    "skills": {"url", "folder"},
}
text_keys = (
    "mcp.name mcp.http_host library.database agent.url agent.model agent.key_env agent.workspace "
    "search.url search.model skills.url skills.folder microscope app log"
).split()
number_keys = {
    "mcp.http_port": (int, 1, 65535),
    "agent.max_turns": (int, 1, 100),
    "agent.context": (int, 2048, 1048576),
    "agent.timeout_s": (float, 1, 3600),
}
server_keys = set("url autoscript token_env device enabled exclude scan_size bench notes".split())


@dataclass(frozen=True)
class ServerSettings:
    """One server from the config: where it is, and what the workflow server may use of it."""

    name: str
    url: str = ""
    autoscript: str = ""
    token_env: str = ""
    device: str = ""
    exclude: tuple[str, ...] = ()
    scan_size: int = 0
    bench: str = ""
    notes: str = ""

    def token(self) -> str | None:
        """The token from the environment variable token_env, or None when the server needs none."""
        if not self.token_env:
            return None
        if not os.environ.get(self.token_env):
            raise ValueError(
                f"server {self.name} needs a token in the environment variable {self.token_env}, which is not set"
            )
        return os.environ[self.token_env]


@dataclass(frozen=True)
class AgentSettings:
    """The model that runs agent nodes, and its limits."""

    url: str = "http://127.0.0.1:11434"
    model: str = ""
    key_env: str = ""
    max_turns: int = 12
    timeout_s: float = 300.0
    context: int = 32768
    workspace: str = ""


@dataclass(frozen=True)
class SearchSettings:
    """The embedding model that find_nodes searches with."""

    url: str = "http://127.0.0.1:11434"
    model: str = "nomic-embed-text"


@dataclass(frozen=True)
class SkillSettings:
    """Where the agent_skills server is: its address, or a folder of .md skills to serve in this process. Empty for none."""

    url: str = ""
    folder: str = ""


@dataclass(frozen=True)
class Settings:
    """Everything the config sets. The defaults serve on this computer only, with no servers."""

    name: str = "workflow_server"
    http_host: str = "127.0.0.1"
    http_port: int = default_port
    allow_network: bool = False
    database: str = ""
    microscope: str = ""
    app: str = ""
    log: str = ""
    servers: tuple[ServerSettings, ...] = ()
    agent: AgentSettings = field(default_factory=AgentSettings)
    search: SearchSettings = field(default_factory=SearchSettings)
    skills: SkillSettings = field(default_factory=SkillSettings)


def is_loopback(host: Any) -> bool:
    """Whether host is this computer."""
    try:
        return ipaddress.ip_address(str(host).strip("[]")).is_loopback
    except ValueError:
        return str(host).lower() == "localhost"


def server_settings(name: Any, given: Any) -> ServerSettings:
    """Check one server entry of the config and return its settings. Raises ValueError on the first problem."""
    if not name_rule.match(str(name)):
        raise ValueError(
            f"server name {name!r} must be lowercase letters, digits and underscores, starting with a letter"
        )
    if not isinstance(given, dict):
        raise ValueError(f"server {name} must have url, or autoscript for a simulator")
    if extra := unknown_keys(f"server {name}", given, server_keys):
        raise ValueError(extra)
    url, autoscript = str(given.get("url") or "").strip(), str(given.get("autoscript") or "").strip()
    check_address(name, url, autoscript)
    exclude = given.get("exclude") or []
    if not isinstance(exclude, list) or not all(isinstance(one, str) for one in exclude):
        raise ValueError(f"server {name}: exclude must be a list of tool names; * stands for any letters")
    scan_size = given.get("scan_size") or 0
    if not isinstance(scan_size, int) or isinstance(scan_size, bool) or not 0 <= scan_size <= 16384:
        raise ValueError(f"server {name}: scan_size must be a whole number of pixels, such as 512")
    bench = str(given.get("bench") or name)
    if not bench_rule.match(bench):
        raise ValueError(
            f"server {name}: bench {bench!r} must be lowercase letters, digits, _ and -, such as spectra-300"
        )
    return ServerSettings(
        str(name),
        url,
        autoscript,
        str(given.get("token_env") or ""),
        str(given.get("device") or ""),
        tuple(exclude),
        scan_size,
        bench,
        str(given.get("notes") or "").strip(),
    )


def is_http(url: str) -> bool:
    """Whether url is an http or https address with a host."""
    parts = urlsplit(url)
    return parts.scheme in ("http", "https") and bool(parts.hostname)


def check_address(name: Any, url: str, autoscript: str) -> None:
    """Raise ValueError unless the server has exactly one of an http url and an AutoScript HOST:PORT."""
    if bool(url) == bool(autoscript):
        raise ValueError(f"server {name} needs either url or autoscript")
    if url:
        if not is_http(url):
            raise ValueError(f"server {name}: {url!r} is not an http address")
        if urlsplit(url).username or urlsplit(url).password:
            raise ValueError(
                f"server {name}: put the token in an environment variable and name it in token_env, not in the address"
            )
    elif not re.match(r"^[^:/\s]+:\d{1,5}$", autoscript):
        raise ValueError(f"server {name}: autoscript must be HOST:PORT, not {autoscript!r}")


def unknown_keys(where: str, given: dict[str, Any], allowed: set[str]) -> str:
    """Name the keys of given that are not allowed, or empty text when there are none."""
    extra = sorted(set(given) - allowed)
    return (
        f"{where} has unknown keys {', '.join(extra)}; it takes {', '.join(sorted(allowed))}" if extra else ""
    )


def section(raw: dict[str, Any], name: str, problems: list[str]) -> dict[str, Any]:
    """The known keys of one config section. Unknown keys and a section that is not a mapping go into problems."""
    value = raw.get(name) or {}
    if not isinstance(value, dict):
        problems.append(f"{name} must be a mapping")
        return {}
    if extra := unknown_keys(name, value, keys[name]):
        problems.append(extra)
    return {
        key: item
        for key, item in value.items()
        if key in keys[name] and (item not in (None, "") or (name, key, item) == ("search", "model", ""))
    }


def check_number(where: str, value: Any, kind: type, low: float, high: float, problems: list[str]) -> None:
    """Add a problem when value is set but is not a kind from low to high."""
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, (int, float) if kind is float else int)
        or not low <= value <= high
    ):
        problems.append(f"{where} must be a number from {low} to {high}, not {value!r}")


def from_raw(raw: Any) -> Settings:
    """The settings from the parsed YAML. Raises one ValueError that lists every problem."""
    if not isinstance(raw, dict):
        raise ValueError("the config must be a YAML mapping")
    problems: list[str] = []
    extra = sorted(set(raw) - tops)
    if extra:
        problems.append(f"unknown keys {', '.join(map(str, extra))}; a config has {', '.join(sorted(tops))}")
    given = {name: section(raw, name, problems) for name in keys}
    for where in text_keys:
        name, _, key = where.rpartition(".")
        check_text(where, given[name].get(key) if name else raw.get(key), problems)
    for where, (kind, low, high) in number_keys.items():
        name, key = where.split(".")
        check_number(where, given[name].get(key), kind, low, high, problems)
    check_network(given["mcp"], problems)
    check_skills(given["skills"], problems)
    servers = read_servers(raw.get("servers") or {}, problems)
    microscope = str(raw.get("microscope") or "")
    if microscope and microscope not in [server.name for server in servers]:
        problems.append(f"microscope is {microscope!r}, which is not one of the enabled servers")
    if problems:
        raise ValueError("; ".join(problems))
    return Settings(
        database=str(given["library"].get("database", "")),
        microscope=microscope,
        app=str(raw.get("app") or ""),
        log=str(raw.get("log") or ""),
        servers=tuple(servers),
        agent=AgentSettings(**given["agent"]),
        search=SearchSettings(**given["search"]),
        skills=SkillSettings(**given["skills"]),
        **given["mcp"],
    )


def check_text(where: str, value: Any, problems: list[str]) -> None:
    """Add a problem when value is set but is not text."""
    if value is not None and not isinstance(value, str):
        problems.append(f"{where} must be text, not {value!r}")


def check_skills(skills: dict[str, Any], problems: list[str]) -> None:
    """Add a problem when skills has both url and folder, or its url is not an http address."""
    if skills.get("url") and skills.get("folder"):
        problems.append("skills takes url or folder, not both")
    url = skills.get("url")
    if isinstance(url, str) and url and not is_http(url):
        problems.append(f"skills.url {url!r} is not an http address")


def check_network(mcp: dict[str, Any], problems: list[str]) -> None:
    """This server has no login, so it listens beyond this computer only when the config says so."""
    allow, host = mcp.get("allow_network", False), mcp.get("http_host", "127.0.0.1")
    if not isinstance(allow, bool):
        problems.append("mcp.allow_network must be true or false")
    if not allow and not is_loopback(host):
        problems.append(
            f"mcp.http_host {host} reaches beyond this computer and this server has no login; "
            "use 127.0.0.1, or set mcp.allow_network to true"
        )


def read_servers(given: Any, problems: list[str]) -> list[ServerSettings]:
    """The servers that are not switched off with enabled: false."""
    if not isinstance(given, dict):
        problems.append("servers must be a mapping of name to url or autoscript")
        return []
    servers = []
    for name, entry in given.items():
        if isinstance(entry, dict) and entry.get("enabled") is False:
            continue
        try:
            servers.append(server_settings(name, entry))
        except ValueError as problem:
            problems.append(str(problem))
    return servers


def read_settings(path: str | Path) -> Settings:
    """Read the YAML config at path. Raises ValueError when it is missing, not YAML or wrong."""
    path = Path(path)
    if not path.exists():
        raise ValueError(f"there is no config file {path}")
    try:
        return from_raw(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    except yaml.YAMLError as problem:
        raise ValueError(f"{path.name} is not valid YAML: {problem}") from problem
