"""A window that edits a config, starts and stops the workflow server, and shows the servers connected to it."""

import asyncio
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import yaml
from fastmcp import Client
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project))

from workflow_server.settings import default_port, from_raw

configs = project / "configs"
settings = {
    "mcp.name": "Server name",
    "mcp.http_host": "HTTP host",
    "mcp.http_port": "HTTP port",
    "mcp.allow_network": "Let other computers connect (no login)",
    "app": "Angstrom",
    "library.database": "Library file",
    "agent.url": "Model address",
    "agent.model": "Model name",
    "agent.key_env": "Model key variable",
    "agent.max_turns": "Model turns at most",
    "agent.context": "Model context (tokens)",
    "agent.timeout_s": "Model time limit (s)",
    "search.url": "Search address",
    "search.model": "Search model",
}
hints = {
    "mcp.http_host": "127.0.0.1 keeps the server on this computer",
    "app": "angstrom, or the path of its database file; blank for off",
    "library.database": "blank for the default",
    "agent.key_env": "the name of an environment variable, not the key",
}
basic = {"agent.model"}
automatic = "Automatic: the only one connected"
numbers = {"mcp.http_port", "agent.max_turns", "agent.context", "agent.timeout_s"}
columns = ["Name", "Address", "State", "Tools", "Microscope roles"]
green, red, grey = "#1a7f37", "#cf222e", "#6e7781"
style = """
QPushButton { padding: 6px 14px; }
QPushButton#start, QPushButton#stop { color: white; font-weight: bold; border: none; border-radius: 4px; padding: 8px 24px; }
QPushButton#start { background: #1f7a35; }
QPushButton#stop { background: #b42318; }
QPushButton#start:disabled, QPushButton#stop:disabled { background: #8b949e; }
"""
editable = Qt.ItemFlag.ItemIsEditable


def get(raw: dict, path: str) -> Any:
    for part in path.split("."):
        raw = raw.get(part) if isinstance(raw, dict) else None
    return raw


def put(raw: dict, path: str, value: Any) -> None:
    *parents, last = path.split(".")
    for part in parents:
        if not isinstance(raw.get(part), dict):
            raw[part] = {}
        raw = raw[part]
    raw.pop(last, None) if value is None else raw.update({last: value})


async def ask_server(address: str) -> dict:
    async with Client(address, timeout=20) as client:
        return (await client.call_tool("connected_servers", {})).structured_content


class ServerWindow(QMainWindow):
    printed = Signal(str)
    ended = Signal(int)
    replied = Signal(object)

    def __init__(self, config_path: str | Path | None = None):
        super().__init__()
        self.raw: dict = {}
        self.config_path = configs
        self.reply: dict = {}
        self.process: subprocess.Popen | None = None
        self.loading = False
        self.start_file = project / "outputs" / "startup" / f"gui_{os.getpid()}.yaml"
        self.build()
        self.printed.connect(self.show_output)
        self.ended.connect(self.show_end)
        self.replied.connect(self.show_reply)
        self.load(config_path or configs / "autoscript.yaml")

    def build(self) -> None:
        self.setWindowTitle("Workflow server")
        self.setStyleSheet(style)
        self.resize(760, 560)
        self.badge, self.validity, self.live = (
            QLabel(),
            QLabel(wordWrap=True),
            QLabel(wordWrap=True),
        )
        self.show_badge("not running", grey)
        self.files = QComboBox(minimumWidth=240)
        self.files.addItems([path.name for path in sorted(configs.glob("*.yaml"))])
        self.files.textActivated.connect(lambda name: self.load(configs / name))
        self.start_button, self.stop_button = self.button("Start", self.start), self.button("Stop", self.stop)
        self.refresh_button = self.button("Check microscope", self.refresh)
        self.start_button.setObjectName("start")
        self.stop_button.setObjectName("stop")
        self.stop_button.setEnabled(False)

        self.microscope, self.address = QComboBox(), QLineEdit()
        self.microscope.activated.connect(lambda: self.choose_microscope(self.microscope.currentData()))
        self.address.textEdited.connect(self.edit_address)
        main = QFormLayout()
        main.addRow("Microscope", self.microscope)
        main.addRow("Address", self.address)
        self.fields: dict[str, QLineEdit | QCheckBox] = {}
        form = QWidget()
        rows = QFormLayout(form)
        for path, label in settings.items():
            if path == "mcp.allow_network":
                field = QCheckBox()
                field.toggled.connect(lambda on, path=path: self.change(path, on))
            else:
                field = QLineEdit(placeholderText=hints.get(path, ""), toolTip=hints.get(path, ""))
                field.textChanged.connect(lambda text, path=path: self.change(path, self.value(path, text)))
            (main if path in basic else rows).addRow(label, field)
            self.fields[path] = field
        area = QScrollArea(widgetResizable=True)
        area.setWidget(form)

        self.table = QTableWidget(0, len(columns))
        self.table.setHorizontalHeaderLabels(columns)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self.cell_changed)
        self.preview, self.output = QPlainTextEdit(readOnly=True), QPlainTextEdit(readOnly=True)
        self.output.setMaximumBlockCount(5000)
        for box in (self.preview, self.output):
            box.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            box.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))

        upper, parts = QSplitter(Qt.Orientation.Horizontal), QSplitter(Qt.Orientation.Vertical)
        self.more = QSplitter(Qt.Orientation.Vertical)
        self.more.hide()
        self.more_button = QPushButton("More settings", checkable=True)
        self.more_button.toggled.connect(self.show_more)
        connected = self.titled("Connected servers", self.table)
        connected.layout().addLayout(
            self.row(self.button("Add server", self.ask_row), self.button("Remove server", self.remove_row))
        )
        upper.addWidget(self.titled("Settings", area))
        upper.addWidget(self.titled("Config that Start will use", self.preview))
        self.more.addWidget(upper)
        self.more.addWidget(connected)
        parts.addWidget(self.more)
        parts.addWidget(self.titled("Output", self.output))
        parts.setSizes([560, 250])
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addLayout(
            self.row(
                QLabel("Config"),
                self.files,
                self.button("Open", self.open),
                self.button("Save as", self.save),
                self.more_button,
            )
        )
        layout.addLayout(main)
        layout.addWidget(parts, 1)
        layout.addWidget(self.validity)
        layout.addLayout(
            self.row(
                self.start_button,
                self.stop_button,
                self.badge,
                self.refresh_button,
            )
        )
        layout.addWidget(self.live)
        self.setCentralWidget(page)

    def show_more(self, on: bool) -> None:
        self.more.setVisible(on)
        self.resize(*(1240, 960) if on else (760, 560))

    def button(self, text: str, action: Any) -> QPushButton:
        button = QPushButton(text)
        button.clicked.connect(lambda: action())
        return button

    def row(self, *widgets: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        for widget in widgets:
            row.addWidget(widget)
        row.addStretch()
        return row

    def titled(self, text: str, widget: QWidget) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel(f"<b>{text}</b>"))
        layout.addWidget(widget)
        return box

    def show_badge(self, text: str, colour: str) -> None:
        self.badge.setText(text)
        self.badge.setStyleSheet(
            f"color: {colour}; border: 1px solid {colour}; border-radius: 8px; padding: 2px 10px;"
        )

    def value(self, path: str, text: str) -> Any:
        text = text.strip()
        if path in numbers and re.fullmatch(r"\d+", text):
            return int(text)
        return text or None

    def load(self, path: str | Path) -> None:
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            if not isinstance(raw, dict):
                raise ValueError("a config must be a YAML mapping")
        except (OSError, ValueError, yaml.YAMLError) as problem:
            self.show_output(f"Not loaded: {problem}")
            return
        self.raw, self.reply, self.loading, self.config_path = raw, {}, True, Path(path)
        for key, field in self.fields.items():
            value = get(raw, key)
            field.setChecked(value is True) if isinstance(field, QCheckBox) else field.setText(
                "" if value is None else str(value)
            )
        self.loading = False
        self.live.clear()
        self.files.setCurrentIndex(self.files.findText(Path(path).name))
        self.show_rows()
        self.validate()

    def text(self) -> str:
        return yaml.safe_dump(self.raw, sort_keys=False, allow_unicode=True)

    def change(self, path: str, value: Any) -> None:
        if not self.loading:
            put(self.raw, path, value)
            self.validate()

    def validate(self) -> bool:
        self.preview.setPlainText(self.text())
        try:
            from_raw(self.raw)
            self.validity.setText("Config is valid")
            self.validity.setStyleSheet(f"color: {green}")
            return True
        except ValueError as problem:
            self.validity.setText(f"Config error: {problem}")
            self.validity.setStyleSheet(f"color: {red}")
            return False

    def open(self) -> None:
        path = QFileDialog.getOpenFileName(self, "Open config", str(configs), "YAML (*.yaml *.yml)")[0]
        if path:
            self.load(path)

    def save(self) -> None:
        path = QFileDialog.getSaveFileName(self, "Save config", str(self.config_path), "YAML (*.yaml *.yml)")[
            0
        ]
        if path:
            try:
                part = Path(path).with_suffix(".part")
                part.write_text(self.text(), encoding="utf-8")
                os.replace(part, path)
                self.show_output(f"Saved {path}")
            except OSError as problem:
                self.show_output(f"Not saved: {problem}")

    def servers(self) -> dict:
        servers = self.raw.get("servers")
        return servers if isinstance(servers, dict) else {}

    def show_microscope(self) -> None:
        name = str(self.raw.get("microscope") or "")
        self.microscope.clear()
        self.microscope.addItem(automatic, "")
        for server in self.servers():
            self.microscope.addItem(str(server), server)
        self.microscope.setCurrentIndex(self.microscope.findData(name))
        entry = self.servers().get(name) or {}
        self.address.setText(str(entry.get("url") or entry.get("autoscript") or ""))
        self.address.setEnabled(name in self.servers())

    def choose_microscope(self, name: str) -> None:
        """Make a server the microscope. This also enables it, so the two cannot disagree."""
        if name:
            self.set_enabled(name, True)
        self.change("microscope", name or None)
        self.show_rows()

    def edit_address(self, text: str) -> None:
        self.set_address(self.microscope.currentData(), text)
        self.show_table()

    def set_address(self, name: str, text: str) -> None:
        entry = {
            key: value
            for key, value in (self.servers().get(name) or {}).items()
            if key not in ("url", "autoscript")
        }
        entry["url" if "://" in text else "autoscript"] = text.strip()
        self.change("servers", {**self.servers(), name: entry})

    def set_enabled(self, name: str, on: bool) -> None:
        entry = {key: value for key, value in (self.servers().get(name) or {}).items() if key != "enabled"}
        self.change("servers", {**self.servers(), name: entry if on else {**entry, "enabled": False}})
        if not on:
            self.release(name)

    def release(self, name: str) -> None:
        """A server that is off or removed cannot stay the microscope."""
        if self.raw.get("microscope") == name:
            self.change("microscope", None)

    def show_rows(self) -> None:
        self.show_microscope()
        self.show_table()

    def show_table(self) -> None:
        self.loading = True
        live = {server["name"]: server for server in self.reply.get("servers", [])}
        names = list(dict.fromkeys([*self.servers(), *live]))
        self.table.setRowCount(len(names))
        for row, name in enumerate(names):
            own, server = name in self.servers(), live.get(name, {})
            entry = self.servers().get(name) or {}
            address = (
                str(entry.get("url") or entry.get("autoscript") or "")
                if own
                else f"{server['address']} ({server['origin']})"
            )
            state = (
                f"{server['state']}: {server['problem']}"
                if server.get("problem")
                else server.get("state", "")
            )
            for column, text in enumerate(
                (
                    str(name),
                    address,
                    state,
                    str(server.get("tools", "")),
                    ", ".join(server.get("roles") or []),
                )
            ):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                if not (own and column == 1):
                    item.setFlags(item.flags() & ~editable)
                if own and column == 0:
                    item.setCheckState(
                        Qt.CheckState.Unchecked if entry.get("enabled") is False else Qt.CheckState.Checked
                    )
                self.table.setItem(row, column, item)
        self.loading = False

    def cell_changed(self, item: QTableWidgetItem) -> None:
        if self.loading:
            return
        name = self.table.item(item.row(), 0).text()
        if item.column() == 1:
            self.set_address(name, item.text())
        else:
            self.set_enabled(name, item.checkState() == Qt.CheckState.Checked)
        self.show_microscope()

    def ask_row(self) -> None:
        name, accepted = QInputDialog.getText(
            self, "Add server", "Name, in lowercase letters, digits and underscores"
        )
        if accepted and name.strip():
            self.add_row(name.strip())

    def add_row(self, name: str) -> None:
        if name in self.servers():
            self.show_output(f"{name} is already in the list")
        else:
            self.change("servers", {**self.servers(), name: {"autoscript": "127.0.0.1:7524"}})
            self.show_rows()

    def remove_row(self) -> None:
        item = self.table.item(self.table.currentRow(), 0)
        if item and item.text() in self.servers():
            self.change(
                "servers", {name: entry for name, entry in self.servers().items() if name != item.text()}
            )
            self.release(item.text())
            self.show_rows()
        else:
            self.show_output("Select a server of this config first")

    def refresh(self) -> None:
        host = str(get(self.raw, "mcp.http_host") or "127.0.0.1").strip("[]")
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
        address = f"http://{f'[{host}]' if ':' in host else host}:{get(self.raw, 'mcp.http_port') or default_port}/mcp"
        self.refresh_button.setEnabled(False)
        self.live.setText(f"Asking {address}")
        threading.Thread(target=self.ask, args=(address,), daemon=True).start()

    def ask(self, address: str) -> None:
        try:
            reply = asyncio.run(ask_server(address))
        except Exception as problem:
            reply = {"problem": f"No answer from {address}: {problem}"}
        self.send(self.replied, reply)

    def show_reply(self, reply: dict) -> None:
        self.reply = reply
        self.refresh_button.setEnabled(True)
        name = reply.get("microscope")
        self.live.setText(
            f"Microscope connected: {name}" if name else reply.get("problem") or "No microscope"
        )
        self.show_rows()

    def start(self) -> None:
        if not self.validate():
            self.show_output("Not started: the config has an error")
            return
        self.start_file.parent.mkdir(parents=True, exist_ok=True)
        self.start_file.write_text(self.text(), encoding="utf-8")
        group = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(project / "startup_scripts" / "workflow_server.py"),
                "--yaml",
                str(self.start_file),
                "--stop-with-input",
            ],
            cwd=project,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **group,
        )
        self.show_badge("starting", grey)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        threading.Thread(target=self.read_output, args=(self.process,), daemon=True).start()

    def send(self, signal: Any, value: Any) -> None:
        try:
            signal.emit(value)
        except RuntimeError:
            return

    def read_output(self, process: subprocess.Popen) -> None:
        for line in process.stdout:
            self.send(self.printed, line)
        self.send(self.ended, process.wait())

    def stop(self) -> None:
        self.stop_button.setEnabled(False)
        self.show_output("Stopping")
        threading.Thread(target=self.stop_process).start()

    def stop_process(self) -> None:
        """Ask the server to stop, and give a running workflow time to put its settings back."""
        if self.process is None or self.process.poll() is not None:
            return
        try:
            self.process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
            self.process.wait(90)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()

    def show_output(self, text: str) -> None:
        self.output.appendPlainText(text.rstrip("\r\n"))
        if "Uvicorn running on" in text:
            self.show_badge("running", green)
            self.refresh()

    def show_end(self, code: int) -> None:
        self.show_output(f"Ended with exit code {code}")
        self.show_badge(f"failed, exit code {code}" if code else "not running", red if code else grey)
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def closeEvent(self, event: Any) -> None:
        self.stop_process()
        self.start_file.unlink(missing_ok=True)
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ServerWindow(sys.argv[1] if len(sys.argv) > 1 else None)
    window.show()
    sys.exit(app.exec())
