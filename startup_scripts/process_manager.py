import json
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field

import psutil

from startup_scripts.config_schema import project, working


@dataclass(frozen=True)
class Program:
    name: str
    command: list
    port: int
    host: str = "127.0.0.1"
    cwd: str = str(project)
    env: dict = field(default_factory=dict)
    extra_ports: tuple = ()
    timeout_s: float = 60.0
    ready_text: str = ""
    log: bool = True


def say(text):
    try:
        print(text, flush=True)
    except OSError:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")


def answers(host, port):
    try:
        socket.create_connection((host, port), timeout=0.5).close()
        return True
    except OSError:
        return False


def environment(extra=None):
    return {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **(extra or {})}


def own_group():
    return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}


def family(pid):
    try:
        process = psutil.Process(pid)
        return [process, *process.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


def kill(processes):
    everyone = {one.pid: one for process in processes if process.is_running() for one in [process, *family(process.pid)]}
    for process in everyone.values():
        try:
            process.kill()
        except psutil.NoSuchProcess:
            continue
    psutil.wait_procs(list(everyone.values()), timeout=5)
    return len(everyone)


def stop_tree(process, timeout_s=30.0):
    members = family(process.pid) if process.poll() is None else []
    if not members:
        return
    try:
        if os.name == "nt":
            os.kill(process.pid, signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGTERM)
        alive = psutil.wait_procs(members, timeout=timeout_s)[1]
    except OSError:
        alive = members
    kill(alive)
    process.wait()


class StopRequest:
    def __init__(self, parent_pid=None):
        self.signalled = False
        self.parent = None
        for name in ("SIGINT", "SIGTERM", "SIGBREAK", "SIGHUP"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), self.mark)
        if parent_pid:
            try:
                self.parent = psutil.Process(parent_pid)
            except psutil.NoSuchProcess:
                self.signalled = True

    def mark(self, *_):
        self.signalled = True

    def asked(self):
        return self.signalled or (self.parent is not None and not self.parent.is_running())


def identity(pid):
    return [pid, psutil.Process(pid).create_time()]


def recorded(entry):
    try:
        process = psutil.Process(entry[0])
        return process if process.create_time() == entry[1] else None
    except psutil.NoSuchProcess:
        return None


def clean_up(name):
    state = working / f"{name}.json"
    if not state.exists():
        return 0
    saved = json.loads(state.read_text(encoding="utf-8"))
    if recorded(saved["launcher"]):
        raise RuntimeError(f"these servers are already running under process {saved['launcher'][0]}; stop that one first")
    count = kill([process for process in map(recorded, saved["children"]) if process])
    state.unlink()
    return count


class Processes:
    def __init__(self, name):
        self.state = working / f"{name}.json"
        self.children = []

    def start(self, program):
        working.mkdir(parents=True, exist_ok=True)
        log = working / f"{program.name}_{program.port}.log" if program.log else None
        output = open(log, "wb") if log else None
        try:
            process = subprocess.Popen(program.command, cwd=program.cwd, env=environment(program.env), stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=subprocess.STDOUT if output else None, **own_group())
        except OSError as problem:
            raise RuntimeError(f"{program.name} could not start: {problem}") from problem
        finally:
            if output:
                output.close()
        self.children.append((program, process, log))
        living = [identity(child.pid) for _, child, _ in self.children if child.poll() is None]
        self.state.write_text(json.dumps({"launcher": identity(os.getpid()), "children": living}), encoding="utf-8")
        return log

    def check(self):
        for program, process, log in self.children:
            if process.poll() is not None:
                raise RuntimeError(f"{program.name} stopped with exit code {process.returncode}{last_output(log)}")

    def close(self):
        for program, process, _ in reversed(self.children):
            if process.poll() is None:
                say(f"Stopping {program.name}")
                stop_tree(process)
        self.state.unlink(missing_ok=True)


def is_ready(program, log):
    if not answers(program.host, program.port):
        return False
    return not program.ready_text or program.ready_text in log.read_text(encoding="utf-8", errors="replace")


def last_output(log):
    if not log:
        return ""
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    return "\n".join([f". Its last output, from {log}:", *(f"  {line}" for line in lines)]) if lines else ". It printed nothing."


def refuse_used_ports(program):
    for port in (program.port, *program.extra_ports):
        if answers(program.host, port):
            raise RuntimeError(f"port {port}, which {program.name} needs, is already in use by another program")


def bring_up(processes, programs, stop):
    for program in programs:
        refuse_used_ports(program)
    for program in programs:
        refuse_used_ports(program)
        say(f"Starting {program.name}")
        began = time.monotonic()
        log = processes.start(program)
        while not is_ready(program, log):
            processes.check()
            if stop.asked():
                return False
            if time.monotonic() - began > program.timeout_s:
                raise RuntimeError(f"{program.name} was not ready on port {program.port} within {program.timeout_s:g} s{last_output(log)}")
            time.sleep(0.1)
        processes.check()
        say(f"{program.name} is ready on {program.host}:{program.port} after {time.monotonic() - began:.1f} s")
    return True


def supervise(name, programs, ready, parent_pid=None):
    stop = StopRequest(parent_pid)
    processes = Processes(name)
    try:
        left = clean_up(name)
        if left:
            say(f"Stopped {left} processes left by an earlier run")
        if bring_up(processes, programs, stop):
            say(f"{ready}. Press Ctrl+C to stop.")
        while not stop.asked():
            processes.check()
            time.sleep(0.2)
        return 0
    except RuntimeError as problem:
        say(f"Failed: {problem}")
        return 1
    finally:
        if processes.children:
            processes.close()
            say("Stopped")


def launcher_main(parser, load_config, describe, argv=None):
    sys.stdout.reconfigure(errors="replace")
    parser.add_argument("--yaml", required=True, metavar="PATH", help="the config to start from")
    parser.add_argument("--parent-pid", type=int, help="stop when this process ends")
    parser.add_argument("--cleanup", action="store_true", help="only stop what a crashed run of this config left behind")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.yaml)
    except (OSError, ValueError) as problem:
        say(f"Config error: {problem}")
        return 1
    name, programs, ready = describe(args.yaml, config, not args.cleanup)
    if not args.cleanup:
        return supervise(name, programs, ready, args.parent_pid)
    try:
        say(f"Stopped {clean_up(name)} processes left by an earlier run")
        return 0
    except RuntimeError as problem:
        say(f"Failed: {problem}")
        return 1
