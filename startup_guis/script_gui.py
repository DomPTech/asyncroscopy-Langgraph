import copy
import os
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QMainWindow,
                               QPlainTextEdit, QPushButton, QScrollArea, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from startup_scripts.config_schema import configs, from_text, get_path, project, read_yaml, set_path, to_text, working, write_yaml, yaml_text
from startup_scripts.process_manager import environment, own_group, stop_tree

style = """
QPushButton { padding: 6px 14px; }
QPushButton#start { background: #1f7a35; color: white; font-weight: bold; border: none; border-radius: 4px; padding: 8px 24px; }
QPushButton#stop { background: #b42318; color: white; font-weight: bold; border: none; border-radius: 4px; padding: 8px 24px; }
QPushButton#start:disabled, QPushButton#stop:disabled { background: #8b949e; }
QPlainTextEdit#output { background: #0b0f14; color: #c9d1d9; }
"""
grey, green, red = "#6e7781", "#1a7f37", "#cf222e"


class ScriptGui(QMainWindow):
    printed = Signal(str)
    ended = Signal(int)

    def __init__(self, script, config_path=None):
        super().__init__()
        self.script = script
        self.raw, self.fields, self.extra_rows = {}, {}, {}
        self.config_path = None
        self.process = None
        self.loading = self.failed = False
        stem = f"{Path(script.LAUNCHER).stem}_gui_{os.getpid()}"
        self.start_file, self.check_file = working / f"{stem}.yaml", working / f"{stem}_check.yaml"
        self.timer = QTimer(self, singleShot=True, interval=300)
        self.timer.timeout.connect(self.validate)
        self.printed.connect(self.show_output)
        self.ended.connect(self.show_end)
        self.build()
        self.load(config_path or script.DEFAULT_CONFIG)

    def build(self):
        self.setWindowTitle(self.script.TITLE)
        self.setStyleSheet(style)
        self.resize(1240, 900)
        title = QLabel(self.script.TITLE)
        title.setFont(QFont(self.font().family(), 16, QFont.Weight.Bold))
        self.badge = QLabel()
        self.files = QComboBox(minimumWidth=240)
        self.files.addItems(self.config_names())
        self.files.textActivated.connect(lambda name: self.load(configs / name))
        self.start_button, self.stop_button = QPushButton("Start", objectName="start"), QPushButton("Stop", objectName="stop")
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.buttons = QHBoxLayout()
        self.buttons.addWidget(self.start_button)
        self.buttons.addWidget(self.stop_button)
        self.buttons.addStretch()
        top = QHBoxLayout()
        for widget in (title, self.badge):
            top.addWidget(widget)
        top.addStretch()
        top.addWidget(QLabel("Config"))
        top.addWidget(self.files)
        for text, action in (("Open", self.open), ("Save as", self.save)):
            button = QPushButton(text)
            button.clicked.connect(action)
            top.addWidget(button)
        upper = QSplitter(Qt.Orientation.Horizontal)
        if self.script.SETTINGS:
            upper.addWidget(self.build_form())
        upper.addWidget(self.build_preview())
        self.output = self.text_box(read_only=True)
        self.output.setObjectName("output")
        self.output.setMaximumBlockCount(5000)
        parts = QSplitter(Qt.Orientation.Vertical)
        for widget in (upper, self.build_rows(), self.titled("Output", self.output)):
            parts.addWidget(widget)
        parts.setSizes([350, 210, 250])
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addLayout(top)
        layout.addWidget(parts, 1)
        self.validity = QLabel(wordWrap=True)
        layout.addWidget(self.validity)
        layout.addLayout(self.buttons)
        self.setCentralWidget(page)
        self.show_badge(None)
        self.show_running(False)

    def text_box(self, read_only):
        box = QPlainTextEdit(readOnly=read_only, lineWrapMode=QPlainTextEdit.LineWrapMode.NoWrap)
        box.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        return box

    def titled(self, text, widget, *buttons):
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel(f"<b>{text}</b>"))
        row.addStretch()
        for button_text, action in buttons:
            button = QPushButton(button_text)
            button.clicked.connect(action)
            row.addWidget(button)
        layout.addLayout(row)
        layout.addWidget(widget)
        return box

    def build_form(self):
        form = QWidget()
        layout = QFormLayout(form)
        for setting in self.script.SETTINGS:
            if setting.kind == "bool":
                widget = QCheckBox(setting.label)
                widget.toggled.connect(lambda on, path=setting.path: self.change(path, on))
                layout.addRow("", widget)
            else:
                widget = QLineEdit(placeholderText=setting.help)
                widget.textChanged.connect(lambda text, setting=setting: self.change(setting.path, from_text(setting.kind, text)))
                layout.addRow(setting.label or setting.path, widget)
            widget.setToolTip(setting.help)
            self.fields[setting.path] = setting, widget
        area = QScrollArea(widgetResizable=True)
        area.setWidget(form)
        return self.titled("Settings", area)

    def build_preview(self):
        self.preview = self.text_box(read_only=True)
        return self.titled("Config that Start will use", self.preview)

    def build_rows(self):
        titles = ["Name", *(column.title for column in self.script.ROWS.columns)]
        self.table = QTableWidget(0, len(titles))
        self.table.setHorizontalHeaderLabels(titles)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self.cell_changed)
        return self.titled(self.script.ROWS.label, self.table, ("Add", self.ask_row), ("Remove", self.remove_row))

    def config_names(self):
        names = []
        for path in sorted(configs.glob("*.yaml")):
            try:
                if self.script.is_config(read_yaml(path)):
                    names.append(path.name)
            except (OSError, ValueError):
                continue
        return names

    def load(self, path):
        path = Path(path)
        try:
            raw = read_yaml(path)
        except (OSError, ValueError) as problem:
            self.show_output(f"Not loaded: {problem}\n")
            return
        if not self.script.is_config(raw):
            self.show_output(f"Not loaded: {path.name} is not a config for {Path(self.script.LAUNCHER).name}\n")
            return
        self.raw, self.config_path, self.extra_rows = raw, path, {}
        self.loading = True
        for key, (setting, widget) in self.fields.items():
            value = get_path(raw, key)
            if setting.kind == "bool":
                widget.setChecked(value is True)
            else:
                widget.setText(to_text(setting.kind, value))
        self.loading = False
        self.files.setCurrentIndex(self.files.findText(path.name))
        self.show_rows()
        self.validate()
        self.show_output(f"Loaded {path}\n")

    def rows(self):
        rows = get_path(self.raw, self.script.ROWS.path)
        return rows if isinstance(rows, dict) else {}

    def show_rows(self):
        self.loading = True
        shown = {**self.rows(), **self.extra_rows}
        self.table.setRowCount(len(shown))
        for row, (name, entry) in enumerate(shown.items()):
            entry = entry if isinstance(entry, dict) else {}
            own = name in self.rows()
            first = QTableWidgetItem(str(name))
            first.setData(Qt.ItemDataRole.UserRole, name)
            first.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled | (Qt.ItemFlag.ItemIsUserCheckable if own else Qt.ItemFlag.NoItemFlags))
            if own:
                first.setCheckState(Qt.CheckState.Unchecked if entry.get("enabled") is False else Qt.CheckState.Checked)
            self.table.setItem(row, 0, first)
            for index, column in enumerate(self.script.ROWS.columns, start=1):
                item = QTableWidgetItem(column.read(entry))
                item.setToolTip(item.text())
                if not own or not column.write:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, index, item)
        self.loading = False

    def cell_changed(self, item):
        if self.loading:
            return
        name = self.table.item(item.row(), 0).data(Qt.ItemDataRole.UserRole)
        if not isinstance(self.rows().get(name), dict):
            set_path(self.raw, self.script.ROWS.path, {**self.rows(), name: {}})
        entry = self.rows()[name]
        if item.column():
            self.script.ROWS.columns[item.column() - 1].write(entry, item.text())
        elif item.checkState() == Qt.CheckState.Checked:
            entry.pop("enabled", None)
        else:
            entry["enabled"] = False
        self.timer.start()

    def ask_row(self):
        name, accepted = QInputDialog.getText(self, self.script.ROWS.label, "Name, in lowercase letters, digits and underscores")
        if accepted and name.strip():
            self.add_row(name.strip())

    def add_row(self, name):
        if name in self.rows():
            self.show_output(f"{name} is already in the list\n")
            return
        set_path(self.raw, self.script.ROWS.path, {**self.rows(), name: copy.deepcopy(self.script.ROWS.new)})
        self.extra_rows.pop(name, None)
        self.show_rows()
        self.timer.start()

    def remove_row(self):
        if self.table.currentRow() < 0:
            self.show_output("Select a row first\n")
            return
        name = self.table.item(self.table.currentRow(), 0).data(Qt.ItemDataRole.UserRole)
        if name not in self.rows():
            self.show_output(f"{name} is not in this config, so it cannot be removed here\n")
            return
        del self.rows()[name]
        self.show_rows()
        self.timer.start()

    def change(self, path, value):
        if not self.loading:
            set_path(self.raw, path, value)
            self.timer.start()

    def problem(self, path):
        try:
            write_yaml(path, self.raw)
            self.script.load_config(path)
        except (OSError, ValueError) as problem:
            return str(problem)
        return ""

    def validate(self):
        self.preview.setPlainText(yaml_text(self.raw))
        problem = self.problem(self.check_file)
        self.validity.setText(f"Config error: {problem}" if problem else "Config is valid")
        self.validity.setStyleSheet(f"color: {red if problem else green}")

    def open(self):
        path = QFileDialog.getOpenFileName(self, "Open config", str(configs), "YAML (*.yaml *.yml)")[0]
        if path:
            self.load(path)

    def save(self):
        path = QFileDialog.getSaveFileName(self, "Save config", str(self.config_path or configs), "YAML (*.yaml *.yml)")[0]
        if path:
            self.save_to(path)

    def save_to(self, path):
        try:
            write_yaml(path, self.raw)
            self.show_output(f"Saved {path}\n")
        except OSError as problem:
            self.show_output(f"Not saved: {problem}\n")

    def command(self, *extra):
        return [sys.executable, "-u", str(project / self.script.LAUNCHER), "--yaml", str(self.start_file), *extra]

    def start(self):
        problem = self.problem(self.start_file)
        if problem:
            self.show_output(f"Config error, not started: {problem}\n")
            return
        self.failed = False
        self.show_badge("starting")
        self.show_running(True)
        self.process = subprocess.Popen(self.command("--parent-pid", str(os.getpid())), cwd=project, env=environment(), stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", **own_group())
        threading.Thread(target=self.read_output, args=(self.process,), daemon=True).start()

    def send(self, signal, value):
        try:
            signal.emit(value)
        except RuntimeError:
            return

    def read_output(self, process):
        for line in process.stdout:
            self.send(self.printed, line)
        self.send(self.ended, process.wait())

    def running(self):
        return self.process is not None and self.process.poll() is None

    def stop(self):
        if self.running():
            self.stop_button.setEnabled(False)
            self.show_output("Stopping\n")
            threading.Thread(target=self.stop_process).start()

    def stop_process(self):
        stop_tree(self.process, 90)
        subprocess.run(self.command("--cleanup"), cwd=project, capture_output=True)

    def show_running(self, running):
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def show_badge(self, text, error=False):
        colour = red if error else green if text else grey
        self.badge.setText(text or "not running")
        self.badge.setStyleSheet(f"color: {colour}; border: 1px solid {colour}; border-radius: 8px; padding: 2px 10px;")

    def show_output(self, text):
        self.output.appendPlainText(text.rstrip("\r\n"))
        for pattern, badge, error in self.script.STATUS_PATTERNS:
            match = pattern.search(text)
            if match:
                self.failed = error
                self.show_badge(badge.format(*match.groups()), error)
                break

    def show_end(self, code):
        self.show_output(f"Ended with exit code {code}\n")
        self.show_running(False)
        if not self.failed:
            self.show_badge(None)

    def closeEvent(self, event):
        self.timer.stop()
        if self.running():
            self.stop_process()
        for path in (self.start_file, self.check_file):
            path.unlink(missing_ok=True)
        super().closeEvent(event)


def open_window(window_class):
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = window_class(sys.argv[1] if len(sys.argv) > 1 else None)
    window.show()
    return app.exec()
