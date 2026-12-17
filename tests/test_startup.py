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


def test_the_server_starts_refuses_a_second_on_its_port_and_stops(tmp_path, port):
    config = workflow_config(tmp_path, port)
    process = launch(config)
    read_until_ready(process)
    assert port_in_use("127.0.0.1", port)
    second = launch(config)
    text = second.communicate(timeout=30)[0]
    assert second.returncode == 1 and f"port {port} is already in use" in text
    assert port_in_use("127.0.0.1", port)
    process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
    text = process.communicate(timeout=30)[0]
    assert process.returncode == 0, text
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
    connected = dict(name="edmore_twin", address="x", origin="config", state="connected", problem="")
    failed = dict(name="saved", address="y", origin="app", state="failed", problem="refused")
    servers = [dict(connected, tools=41, roles=["stage.move"]), dict(failed, tools=0, roles=[])]
    window.show_reply({"ok": True, "microscope": "edmore_twin", "servers": servers})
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
