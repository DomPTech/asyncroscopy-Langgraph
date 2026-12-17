"""Start the workflow MCP server from a YAML config. Start the microscope it drives first, from its own repository."""

import argparse
import os
import signal
import socket
import sys
import threading
from _thread import interrupt_main
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from workflow_server.__main__ import main as workflow_server
from workflow_server.settings import read_settings


def port_in_use(host: str, port: int) -> bool:
    try:
        socket.create_connection(
            ({"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host.strip("[]")), port), timeout=0.5
        ).close()
        return True
    except OSError:
        return False


def stop_at_end_of_input() -> None:
    """Stop when standard input closes. The system closes it when the program that holds the other end ends, also in a crash."""
    while os.read(0, 1024):
        pass
    interrupt_main()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml", required=True, metavar="PATH", help="the config to start from")
    parser.add_argument(
        "--stop-with-input",
        action="store_true",
        help="stop when standard input closes, so that this server ends with the program that started it",
    )
    args = parser.parse_args(argv)
    try:
        settings = read_settings(args.yaml)
        if port_in_use(settings.http_host, settings.http_port):
            raise ValueError(f"port {settings.http_port} is already in use by another program")
    except (OSError, ValueError) as problem:
        print(f"Failed: {problem}", flush=True)
        return 1
    for name in ("SIGBREAK", "SIGTERM"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.default_int_handler)
    if args.stop_with_input:
        threading.Thread(target=stop_at_end_of_input, daemon=True).start()
    try:
        return workflow_server(["--config", args.yaml, "serve"])
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
