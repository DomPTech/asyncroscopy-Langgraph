import os
import signal
import socket
import subprocess
import sys
import time

import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from startup_scripts import workflow_server as launcher
from startup_scripts.workflow_server import port_in_use

ready = "Uvicorn running on"


@pytest.fixture
def port():
    with socket.create_server(("127.0.0.1", 0)) as free:
        return free.getsockname()[1]


def workflow_config(folder, port, **more):
    path = folder / "workflows.yaml"
    raw = {"mcp": {"http_port": port}, "library": {"database": str(folder / "library.db")}, **more}
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def launch(path, *extra):
    group = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    return subprocess.Popen(
        [sys.executable, "-u", launcher.__file__, "--yaml", str(path), *extra],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        **group,
    )


def read_until_ready(process):
    lines = []
    for line in process.stdout:
        lines.append(line)
        if ready in line:
            return
    pytest.fail("the server never became ready:\n" + "".join(lines))


def wait_closed(port):
    end = time.monotonic() + 20
    while port_in_use("127.0.0.1", port):
        assert time.monotonic() < end, f"something still answers on {port}"
        time.sleep(0.1)


def test_bad_config_exits_without_starting(tmp_path, capsys, port):
    assert launcher.main(["--yaml", str(tmp_path / "missing.yaml")]) == 1
    assert "Failed: there is no config file" in capsys.readouterr().out
    assert launcher.main(["--yaml", str(workflow_config(tmp_path, port, mcp={"http_host": "0.0.0.0"}))]) == 1
    assert "no login" in capsys.readouterr().out


def test_the_server_starts_and_stops(tmp_path, port):
    process = launch(workflow_config(tmp_path, port))
    read_until_ready(process)
    assert port_in_use("127.0.0.1", port)
    process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
    text = process.communicate(timeout=30)[0]
    assert process.returncode == 0, text
    wait_closed(port)


def test_stopping_closes_the_run_queue(tmp_path, port):
    """A stop must unwind through serve, because that is where a running workflow puts its settings back."""
    closed = tmp_path / "closed"
    code = (
        "import sys; from pathlib import Path; from workflow_server import server; from startup_scripts import workflow_server as launcher\n"
        "close = server.RunQueue.close\n"
        f"server.RunQueue.close = lambda self: (close(self), Path({str(closed)!r}).touch())\n"
        "sys.exit(launcher.main(sys.argv[1:]))"
    )
    group = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", code, "--yaml", str(workflow_config(tmp_path, port))],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        **group,
    )
    read_until_ready(process)
    process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
    text = process.communicate(timeout=30)[0]
    assert process.returncode == 0 and closed.exists(), text


def test_a_used_port_is_refused_and_its_owner_is_left_alone(tmp_path, port):
    with socket.create_server(("127.0.0.1", port)):
        process = launch(workflow_config(tmp_path, port))
        text = process.communicate(timeout=30)[0]
        assert process.returncode == 1 and f"port {port} is already in use" in text
        assert port_in_use("127.0.0.1", port)


def test_a_vanished_parent_stops_the_server(tmp_path, port):
    command = [
        sys.executable,
        "-u",
        launcher.__file__,
        "--yaml",
        str(workflow_config(tmp_path, port)),
        "--stop-with-input",
    ]
    start = f"import subprocess, time; server = subprocess.Popen({command!r}, stdin=subprocess.PIPE); time.sleep(60)"
    parent = subprocess.Popen(
        [sys.executable, "-c", start], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    read_until_ready(parent)
    parent.kill()
    parent.communicate(timeout=30)
    wait_closed(port)


@pytest.fixture
def qt():
    widgets = pytest.importorskip("PySide6.QtWidgets")
    return widgets.QApplication.instance() or widgets.QApplication([])


def test_window_edits_the_connected_servers(qt):
    from startup_guis.workflow_server import ServerWindow

    window = ServerWindow()
    assert window.validity.text() == "Config is valid"
    window.add_row("second_twin")
    row = next(
        row for row in range(window.table.rowCount()) if window.table.item(row, 0).text() == "second_twin"
    )
    window.table.item(row, 1).setText("127.0.0.1:7649")
    assert window.raw["servers"]["second_twin"] == {"autoscript": "127.0.0.1:7649"}
    window.show_reply(
        {
            "ok": True,
            "microscope": "edmore_twin",
            "servers": [
                {
                    "name": "edmore_twin",
                    "address": "x",
                    "origin": "config",
                    "state": "connected",
                    "problem": "",
                    "tools": 41,
                    "roles": ["stage.move"],
                },
                {
                    "name": "saved",
                    "address": "y",
                    "origin": "app",
                    "state": "failed",
                    "problem": "refused",
                    "tools": 0,
                    "roles": [],
                },
            ],
        }
    )
    cells = {
        window.table.item(row, 0).text(): [window.table.item(row, column).text() for column in range(1, 5)]
        for row in range(window.table.rowCount())
    }
    assert cells["edmore_twin"][1:] == ["connected", "41", "stage.move"]
    assert cells["saved"] == ["y (app)", "failed: refused", "0", ""] and "saved" not in window.raw["servers"]
    window.table.setCurrentCell(row, 0)
    window.remove_row()
    assert "second_twin" not in window.raw["servers"]
    window.fields["mcp.http_port"].setText("banana")
    assert window.validity.text().startswith("Config error: mcp.http_port")
    window.close()


def test_window_keeps_the_microscope_and_the_servers_in_step(qt):
    from startup_guis.workflow_server import ServerWindow

    window = ServerWindow()
    assert window.more.isHidden() and window.microscope.currentData() == "autoscript"
    window.set_enabled("asyncroscopy_mcp", False)
    window.choose_microscope("asyncroscopy_mcp")
    window.edit_address("http://127.0.0.1:8000/mcp")
    assert window.raw["microscope"] == "asyncroscopy_mcp"
    assert window.raw["servers"]["asyncroscopy_mcp"] == {"url": "http://127.0.0.1:8000/mcp"}
    cells = {window.table.item(row, 0).text(): window.table.item(row, 0) for row in range(4)}
    cells["autoscript"].setCheckState(qt_unchecked())
    assert window.raw["microscope"] == "asyncroscopy_mcp" and window.validity.text() == "Config is valid"
    cells["asyncroscopy_mcp"].setCheckState(qt_unchecked())
    assert "microscope" not in window.raw and window.microscope.currentData() == ""
    assert window.validity.text() == "Config is valid" and not window.address.isEnabled()
    window.more_button.click()
    assert not window.more.isHidden()
    window.close()


def qt_unchecked():
    from PySide6.QtCore import Qt

    return Qt.CheckState.Unchecked


def test_window_starts_the_server_and_closing_it_stops_it(qt, tmp_path, port):
    from startup_guis.workflow_server import ServerWindow

    window = ServerWindow(workflow_config(tmp_path, port))
    window.start()
    end = time.monotonic() + 40
    while window.badge.text() != "running":
        assert time.monotonic() < end, window.output.toPlainText()
        qt.processEvents()
        time.sleep(0.02)
    assert port_in_use("127.0.0.1", port) and not window.start_button.isEnabled()
    window.close()
    assert window.process.returncode == 0
    wait_closed(port)
    assert not window.start_file.exists()
