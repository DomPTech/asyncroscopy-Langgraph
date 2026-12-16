import asyncio
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastmcp import Client
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLabel, QPushButton, QTableWidgetItem

from startup_guis.script_gui import ScriptGui, open_window
from workflow_server.settings import default_port
from startup_scripts import run_workflow_server
from startup_scripts.config_schema import get_path

live_titles = ("State", "Tools", "Microscope roles")


async def ask_server(address):
    async with Client(address, timeout=20) as client:
        reply = (await client.call_tool("connected_servers", {})).structured_content
    if not isinstance(reply, dict) or not reply.get("ok"):
        raise RuntimeError(f"the server replied {reply}")
    return reply


class WorkflowServerGui(ScriptGui):
    replied = Signal(object)

    def __init__(self, config_path=None):
        self.reply = {}
        super().__init__(run_workflow_server, config_path)
        self.replied.connect(self.show_reply)

    def build(self):
        super().build()
        self.refresh_button = QPushButton("Refresh connected servers")
        self.refresh_button.clicked.connect(self.refresh)
        self.live = QLabel("Press Refresh to ask the running server")
        self.buttons.insertWidget(2, self.refresh_button)
        self.buttons.insertWidget(3, self.live)
        count = self.table.columnCount()
        self.table.setColumnCount(count + len(live_titles))
        self.table.setHorizontalHeaderLabels(["Name", "Address", *live_titles])

    def load(self, path):
        self.reply = {}
        super().load(path)

    def show_rows(self):
        super().show_rows()
        self.loading = True
        states = {server["name"]: server for server in self.reply.get("servers", [])}
        for row in range(self.table.rowCount()):
            server = states.get(self.table.item(row, 0).text(), {})
            state = server.get("state", "")
            cells = (f"{state}: {server['problem']}" if server.get("problem") else state, str(server.get("tools", "")), ", ".join(server.get("roles") or []))
            for column, text in enumerate(cells, start=2):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                item.setFlags(item.flags() & ~item.flags().ItemIsEditable)
                self.table.setItem(row, column, item)
        self.loading = False

    def address(self):
        return run_workflow_server.http_address(get_path(self.raw, "mcp.http_host") or "127.0.0.1", get_path(self.raw, "mcp.http_port") or default_port)

    def refresh(self):
        self.refresh_button.setEnabled(False)
        self.live.setText(f"Asking {self.address()}")
        threading.Thread(target=self.ask, args=(self.address(),), daemon=True).start()

    def ask(self, address):
        try:
            reply = asyncio.run(ask_server(address))
        except Exception as problem:
            reply = {"problem": f"No answer from {address}: {problem}"}
        self.send(self.replied, reply)

    def show_reply(self, reply):
        self.reply = reply
        self.extra_rows = {server["name"]: {"url": f"{server['address']} ({server['origin']})"} for server in reply.get("servers", []) if server["name"] not in self.rows()}
        self.refresh_button.setEnabled(True)
        self.live.setText(reply.get("problem") or f"Microscope: {reply.get('microscope') or 'none'}")
        self.show_rows()

    def show_output(self, text):
        super().show_output(text)
        if text.startswith("Workflow server ready at "):
            self.refresh()


if __name__ == "__main__":
    sys.exit(open_window(WorkflowServerGui))
