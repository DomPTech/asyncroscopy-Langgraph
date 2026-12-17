"""Serve the skills in a folder over HTTP: python -m agent_skills --folder agent_skills --port 8018"""

import argparse
from pathlib import Path

from .server import make_server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default=str(Path(__file__).parent), help="the folder of the .md skills")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8018)
    options = parser.parse_args()
    make_server(options.folder).run(transport="http", host=options.host, port=options.port, show_banner=False)


if __name__ == "__main__":
    main()
