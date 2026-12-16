import os
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable
from urllib.parse import urlsplit

from .links import Link, content, pictures, refused, shown
from .mcp_scope import McpScope
from .roles import ScopeError, TextEnum, roles
from .scope import Backend, Scope, Values, connect
from .settings import ServerSettings, Settings, is_loopback
from .tools import Card, cards

if TYPE_CHECKING:
    from .library import Library

reserved = {name.split(".")[0] for name in roles}


class ServerState(TextEnum):
    """Where the connection to one server stands."""
    WAITING = "waiting"
    CONNECTED = "connected"
    REFUSED = "refused"
    FAILED = "failed"


class Origin(TextEnum):
    """Who named a server: the config file, or the app that pushed its list."""
    CONFIG = "config"
    APP = "app"


@dataclass
class Server:
    settings: ServerSettings
    origin: Origin = Origin.CONFIG
    state: ServerState = ServerState.WAITING
    problem: str = ""
    link: Link | None = None
    scope: Scope | None = None
    tools: dict[str, Card] = field(default_factory=dict)
    instrument: bool = False

    @property
    def address(self) -> str:
        return shown(self.settings.url) if self.settings.url else self.settings.autoscript


def place(url: str) -> tuple[str | None, int, str]:
    parts = urlsplit(url)
    host = "localhost" if is_loopback(parts.hostname or "") else parts.hostname
    return host, parts.port or (443 if parts.scheme == "https" else 80), parts.path.rstrip("/")


def slug(name: Any, used: Iterable[str] | set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")[:30] or "server"
    base = base if base[0].isalpha() else f"s_{base}"
    made, count = base, 2
    while made in used or made in reserved:
        made, count = f"{base}_{count}", count + 1
    return made


def angstrom_database(app: str) -> Path:
    if app.lower() == "angstrom":
        return Path(os.environ.get("APPDATA", Path.home())) / "com.sciagentgui.app" / "em-agent-gui.db"
    return Path(app)


def saved_in_angstrom(app: str) -> list[dict[str, str]]:
    path = angstrom_database(app)
    if not path.exists():
        raise ValueError(f"Angstrom's database is not at {path}")
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    try:
        rows = db.execute("select name, host, port, transport from mcp_server_configs order by name").fetchall()
    finally:
        db.close()
    return [{"name": name, "url": f"http://{host}:{port}/{'sse' if transport == 'sse' else 'mcp'}"} for name, host, port, transport in rows
            if host and isinstance(port, int) and 0 < port < 65536 and transport in (None, "", "sse", "http", "streamable_http", "streamable-http")]


class Connected(Scope):
    def __init__(self, settings: Settings, library: "Library", instance: str = "") -> None:
        super().__init__()
        self.settings, self.library, self.instance = settings, library, instance
        self.servers = {one.name: Server(one) for one in settings.servers}
        self.pushed = False
        self.problem = ""
        self.microscope: Server | None = None
        self.skipped: list[str] = []
        self.refresh()

    @property
    def kind(self) -> str:
        return self.microscope.scope.kind if self.microscope else "none"

    @property
    def unreadable(self) -> frozenset[str] | set[str]:
        return self.microscope.scope.unreadable if self.microscope else frozenset()

    def available(self) -> set[str]:
        return self.microscope.scope.available() if self.microscope else set()

    def info(self) -> Values:
        return self.microscope.scope.info() if self.microscope else {"backend": "none", "roles": []}

    def tools(self) -> dict[str, Card]:
        return {name: card for server in list(self.servers.values()) if not self.other_microscope(server) for name, card in server.tools.items()}

    def other_microscope(self, server: Server) -> bool:
        return (server.instrument or bool(server.scope and server.scope.available())) and server is not self.microscope

    def adopt(self, listed: list[Any], pushed: bool = True) -> None:
        self.pushed = self.pushed or pushed
        fixed = {place(server.settings.url) for server in self.servers.values() if server.origin == Origin.CONFIG and server.settings.url}
        old = {place(server.settings.url): server for server in self.servers.values() if server.origin == Origin.APP}
        kept = {name: server for name, server in self.servers.items() if server.origin == Origin.CONFIG}
        self.skipped = []
        for one in listed[:50]:
            if not isinstance(one, dict):
                self.skipped.append("an entry that is not an object with name and url")
                continue
            url = str(one.get("url") or "")
            try:
                parts, spot = urlsplit(url), place(url)
            except ValueError:
                self.skipped.append(f"{shown(url) if url else one!r}: not a valid address")
                continue
            if parts.username or parts.password:
                self.skipped.append(f"{shown(url)}: an address may not hold a password; add the server under servers in the config with token_env")
                continue
            if one.get("role") == "operator" or parts.scheme not in ("http", "https") or not parts.hostname or spot in fixed:
                continue
            fixed.add(place(url))
            server = old.pop(place(url), None)
            name = server.settings.name if server else slug(one.get("name"), {*kept, *(other.settings.name for other in old.values())})
            server = server or Server(ServerSettings(name, url), Origin.APP)
            if one.get("needs_token") and server.state != ServerState.CONNECTED:
                server.problem = "it needs a token; add it under servers in the config with token_env"
            kept[name] = server
        self.servers = kept
        for server in old.values():
            self._drop(server)

    def refresh(self, needed: Any = None) -> None:
        app_problem = ""
        if self.settings.app and not self.pushed:
            try:
                self.adopt(saved_in_angstrom(self.settings.app), pushed=False)
            except (ValueError, OSError, sqlite3.Error) as problem:
                app_problem = f"the servers saved in Angstrom could not be read: {problem}"
        servers = list(self.servers.values())
        wanted = [server for server in servers if needed is None or server.settings.name in needed or server is self.microscope]
        if wanted:
            with ThreadPoolExecutor(min(8, len(wanted)), "connect") as pool:
                list(pool.map(self._connect, wanted))
        able = [server for server in servers if server.scope and server.scope.available()]
        named = self.settings.microscope
        chosen = [server for server in able if server.settings.name == named] if named else able
        self.microscope = chosen[0] if len(chosen) == 1 else None
        if len(chosen) > 1:
            problem = f"more than one connected server can be the microscope: {', '.join(server.settings.name for server in chosen)}. Set microscope in the config to one of them"
        elif named and not chosen:
            why = self.servers[named].problem if named in self.servers else "it is not in the list of servers"
            problem = f"the microscope {named} is not available: {why or 'it offers no microscope roles'}"
        elif not chosen:
            failed = "; ".join(f"{server.settings.name}: {server.problem}" for server in servers if server.problem)
            problem = f"no connected server is a microscope{'; ' + failed if failed else ''}"
        else:
            problem = ""
        skipped = "; ".join(self.skipped)
        self.problem = "; ".join(part for part in (problem, app_problem, f"servers left out: {skipped}" if skipped else "") if part)
        for server in servers:
            if server.state == ServerState.CONNECTED:
                self.library.save_tools(server.settings.name, {} if self.other_microscope(server) else server.tools)

    def _alive(self, server: Server) -> bool:
        if server.state != ServerState.CONNECTED:
            return False
        if server.link:
            return server.link.alive()
        try:
            server.scope.refresh()
            return True
        except Exception:
            return False

    def _connect(self, server: Server) -> None:
        if self._alive(server):
            return
        told = server.problem if server.state == ServerState.WAITING else ""
        self._drop(server)
        one = server.settings
        try:
            if one.autoscript:
                server.scope = connect(Backend.DIRECT, one.autoscript)
                server.state, server.problem = ServerState.CONNECTED, ""
                return
            server.link = Link(one.url, one.token())
            about = server.link.about
            if self.instance and about.get("instance") == self.instance:
                self._drop(server)
                server.state, server.problem = ServerState.REFUSED, "it is this server itself"
                return
            if about.get("role") == "operator":
                self._drop(server)
                server.state, server.problem = ServerState.REFUSED, "it is an operator endpoint, whose tools are for people"
                return
            server.state, server.problem = ServerState.CONNECTED, ""
            declared = {}
            try:
                server.scope = McpScope(server.link, device=one.device or None)
                declared = server.scope.declared
            except ScopeError as problem:
                server.instrument = True
                server.problem = f"it cannot be the microscope: {problem}"
            server.tools = cards(one.name, server.link.offered, declared, one.exclude)
        except Exception as problem:
            self._drop(server)
            server.state, server.problem = ServerState.FAILED, told or str(problem) or type(problem).__name__

    def _drop(self, server: Server) -> None:
        for part in (server.scope, server.link):
            try:
                if part:
                    part.close()
            except Exception:
                continue
        server.link, server.scope, server.tools, server.state, server.instrument = None, None, {}, ServerState.WAITING, False

    def close(self) -> None:
        for server in self.servers.values():
            self._drop(server)

    def begin(self, run_id: str, what: str, tools: Any = ()) -> None:
        used = {name.split(".")[0] for name in tools}
        for server in self.servers.values():
            if server.link and (server is self.microscope or server.settings.name in used):
                server.link.take_turn(run_id, f"workflow {what}", self.stop_flag)

    def finish(self) -> None:
        problems = []
        steps = [self.microscope.scope.finish] if self.microscope else []
        for step in [*steps, *(server.link.give_turn for server in self.servers.values() if server.link)]:
            try:
                step()
            except Exception as problem:
                problems.append(str(problem))
        if problems:
            raise ScopeError("; ".join(problems))

    def _do(self, role: str, args: Values) -> Values:
        return self.microscope.scope._do(role, args)

    def _get(self, role: str) -> Values:
        return self.microscope.scope._get(role)

    def _use(self, name: str, args: Values, limit: float) -> Values:
        card = self.tools()[name]
        server = self.servers[card["server"]]
        got = server.link.ask(card["tool"], {key: value for key, value in args.items() if value is not None}, acts=True, limit=limit, stop=self.stop_flag)
        value = refused(name, content(got))
        return {"value": value, "images": pictures(got)}

    def status(self) -> list[dict[str, Any]]:

        return [{"name": server.settings.name, "address": server.address, "origin": server.origin, "state": server.state, "problem": server.problem,
                 "tools": 0 if self.other_microscope(server) else len(server.tools), "in_use": not self.other_microscope(server), "roles": sorted(server.scope.available()) if server.scope else []} for server in list(self.servers.values())]
