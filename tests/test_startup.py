import json
import os
import signal
import socket
import subprocess
import sys
import time

import psutil
import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from startup_scripts import config_schema, run_workflow_server
from startup_scripts.process_manager import answers, clean_up, identity, own_group, stop_tree


def workflow_config(folder, port, **more):
    path = folder / "workflows.yaml"
    raw = {"mcp": {"http_port": port}, "library": {"database": str(folder / "library.db")}, **more}
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def launch(path, *extra):
    return subprocess.Popen([sys.executable, "-u", run_workflow_server.__file__, "--yaml", str(path), *extra], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, **own_group())


def read_until(process, start):
    lines = []
    for line in process.stdout:
        lines.append(line.strip())
        if line.startswith(start):
            return lines
    pytest.fail(f"{start!r} was never printed:\n" + "\n".join(lines))


def wait_closed(*ports):
    end = time.monotonic() + 20
    while any(answers("127.0.0.1", port) for port in ports):
        assert time.monotonic() < end, f"something still answers on {ports}"
        time.sleep(0.1)


def test_bad_config_exits_without_starting(tmp_path, capsys):
    assert run_workflow_server.main(["--yaml", str(tmp_path / "missing.yaml")]) == 1
    assert "Config error: there is no config file" in capsys.readouterr().out
    assert run_workflow_server.main(["--yaml", str(workflow_config(tmp_path, 7631, mcp={"http_host": "0.0.0.0"}))]) == 1
    assert "no login" in capsys.readouterr().out


def test_the_server_starts_and_stops(tmp_path):
    process = launch(workflow_config(tmp_path, 7635))
    read_until(process, "Workflow server ready at http://127.0.0.1:7635/mcp")
    assert answers("127.0.0.1", 7635)
    os.kill(process.pid, signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
    lines = process.stdout.read().split("\n")
    assert [line for line in lines if line.startswith("Stopp")] == ["Stopping workflow server", "Stopped"]
    assert process.wait(20) == 0
    wait_closed(7635)
    assert not (config_schema.working / "run_workflow_server_7635.json").exists()


def test_a_used_port_is_refused_and_its_owner_is_left_alone(tmp_path):
    with socket.create_server(("127.0.0.1", 7638)):
        process = launch(workflow_config(tmp_path, 7638))
        text = process.communicate(timeout=30)[0]
        assert process.returncode == 1
        assert "port 7638, which workflow server needs, is already in use" in text and "Starting" not in text
        assert answers("127.0.0.1", 7638)


def test_a_vanished_parent_stops_the_server(tmp_path):
    parent = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    process = launch(workflow_config(tmp_path, 7644), "--parent-pid", str(parent.pid))
    read_until(process, "Workflow server ready at")
    for child in psutil.Process(parent.pid).children():
        child.kill()
    parent.kill()
    parent.wait()
    process.communicate(timeout=30)
    assert process.returncode == 0
    wait_closed(7644)


def test_cleanup_stops_only_what_a_crashed_launcher_recorded():
    config_schema.working.mkdir(parents=True, exist_ok=True)
    state = config_schema.working / "run_workflow_server_7645.json"
    ours, other = (subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **own_group()) for _ in range(2))
    try:
        state.write_text(json.dumps({"launcher": identity(os.getpid()), "children": [identity(ours.pid)]}), encoding="utf-8")
        with pytest.raises(RuntimeError, match="already running"):
            clean_up("run_workflow_server_7645")
        assert ours.poll() is None
        state.write_text(json.dumps({"launcher": [os.getpid(), 0], "children": [identity(ours.pid), [other.pid, 0]]}), encoding="utf-8")
        assert clean_up("run_workflow_server_7645") >= 1
        assert ours.wait(10) is not None and other.poll() is None
    finally:
        state.unlink(missing_ok=True)
        stop_tree(ours, 2)
        stop_tree(other, 2)


@pytest.fixture
def qt():
    widgets = pytest.importorskip("PySide6.QtWidgets")
    return widgets.QApplication.instance() or widgets.QApplication([])


def pump(qt, done):
    end = time.monotonic() + 40
    while not done():
        assert time.monotonic() < end, "the window did not get there in time"
        qt.processEvents()
        time.sleep(0.02)


def test_mcp_window_edits_the_connected_servers(qt):
    from startup_guis.workflow_server_gui import WorkflowServerGui
    window = WorkflowServerGui()
    assert window.validity.text() == "Config is valid"
    window.add_row("second_twin")
    row = next(row for row in range(window.table.rowCount()) if window.table.item(row, 0).text() == "second_twin")
    window.table.item(row, 1).setText("127.0.0.1:7649")
    assert window.raw["servers"]["second_twin"] == {"autoscript": "127.0.0.1:7649"}
    window.show_reply({"ok": True, "microscope": "edmore_twin", "servers": [
        {"name": "edmore_twin", "address": "x", "origin": "config", "state": "connected", "problem": "", "tools": 41, "roles": ["stage.move"]},
        {"name": "saved", "address": "y", "origin": "app", "state": "failed", "problem": "refused", "tools": 0, "roles": []}]})
    cells = {window.table.item(row, 0).text(): [window.table.item(row, column).text() for column in range(1, 5)] for row in range(window.table.rowCount())}
    assert cells["edmore_twin"][1:] == ["connected", "41", "stage.move"]
    assert cells["saved"] == ["y (app)", "failed: refused", "0", ""] and "saved" not in window.raw["servers"]
    window.table.setCurrentCell(row, 0)
    window.remove_row()
    assert "second_twin" not in window.raw["servers"]
    window.fields["mcp.http_port"][1].setText("banana")
    window.validate()
    assert window.validity.text().startswith("Config error: mcp.http_port")
    window.close()


def test_window_starts_the_server_and_closing_it_stops_it(qt, tmp_path):
    from startup_guis.workflow_server_gui import WorkflowServerGui
    window = WorkflowServerGui(workflow_config(tmp_path, 7650))
    window.start()
    pump(qt, lambda: window.badge.text() == "running")
    assert answers("127.0.0.1", 7650) and not window.start_button.isEnabled()
    window.close()
    wait_closed(7650)
    assert not window.start_file.exists()
