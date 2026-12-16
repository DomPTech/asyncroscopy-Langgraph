"""Start the workflow MCP server from a YAML config. The microscope it drives (AutoScript, or an MCP server) is started separately."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflow_server.settings import read_settings
from startup_scripts.config_schema import Column, Rows, Setting, configs
from startup_scripts.process_manager import Program, launcher_main, say

TITLE = "Workflow server"
LAUNCHER = "startup_scripts/run_workflow_server.py"
DEFAULT_CONFIG = configs / "workflows_mcp.yaml"
SETTINGS = [
    Setting("mcp.name", label="Server name"),
    Setting("mcp.http_host", label="HTTP host", help="127.0.0.1 keeps the server on this computer"),
    Setting("mcp.http_port", "int", "HTTP port"),
    Setting("mcp.allow_network", "bool", "Let other computers connect (no login)"),
    Setting("microscope", label="Microscope", help="the connected server that workflows drive"),
    Setting("app", label="Angstrom", help="angstrom, or the path of its database file; blank for off"),
    Setting("library.database", label="Library file", help="blank for the default"),
    Setting("agent.url", label="Model address"),
    Setting("agent.model", label="Model name"),
    Setting("agent.key_env", label="Model key variable", help="the name of an environment variable, not the key"),
    Setting("agent.max_turns", "int", "Model turns at most"),
    Setting("agent.context", "int", "Model context (tokens)"),
    Setting("agent.timeout_s", "int", "Model time limit (s)"),
    Setting("search.url", label="Search address"),
    Setting("search.model", label="Search model"),
]
STATUS_PATTERNS = [
    (re.compile(r"^Workflow server ready at (http\S+/mcp)"), "running", False),
    (re.compile(r"^Failed: port \d+"), "port in use", True),
    (re.compile(r"^(Failed|Config error): "), "failed", True),
]


def read_address(entry):
    return str(entry.get("url") or entry.get("autoscript") or "")


def write_address(entry, text):
    for key in ("url", "autoscript"):
        entry.pop(key, None)
    entry["url" if "://" in text else "autoscript"] = text.strip()


ROWS = Rows("Connected servers", (Column("Address", read_address, write_address),), {"autoscript": "127.0.0.1:7524"})


def is_config(raw):
    return isinstance(raw.get("mcp"), dict) and "tango" not in raw


def load_config(path):
    return read_settings(path)


def local_host(host):
    return {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host.strip("[]"))


def http_address(host, port):
    host = local_host(host)
    return f"http://{f'[{host}]' if ':' in host else host}:{port}/mcp"


def describe(path, config, show):
    path = Path(path).resolve()
    address = http_address(config.http_host, config.http_port)
    if show:
        say(f"Config: {path}")
        say(f"Address: {address}")
        for server in config.servers:
            say(f"Connected server: {server.name} at {server.url or server.autoscript}{' (microscope)' if server.name == config.microscope else ''}")
        if not config.servers:
            say("Connected servers: none")
    program = Program("workflow server", [sys.executable, "-m", "workflow_server", "--config", str(path), "serve"],
                      config.http_port, local_host(config.http_host), log=False)
    return f"run_workflow_server_{config.http_port}", [program], f"Workflow server ready at {address}"


def main(argv=None):
    return launcher_main(argparse.ArgumentParser(description="Start the workflow MCP server from a YAML config."), load_config, describe, argv)


if __name__ == "__main__":
    sys.exit(main())
