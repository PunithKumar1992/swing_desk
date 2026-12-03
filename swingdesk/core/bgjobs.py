"""Background jobs whose status survives a page refresh or an app restart.

The app starts a job with start(); a small wrapper process runs the real command and records its state in
data/exports/jobs/<name>.json (running → done / failed, with start / end time and exit code). Pages read status(name)
instead of keeping a process handle in the browser session.

    python -m swingdesk.core.bgjobs <name> <log-path> <python args...>     (internal: the wrapper)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import config

JOBS = config.ROOT / "data" / "exports" / "jobs"


def _path(name: str) -> Path:
    JOBS.mkdir(parents=True, exist_ok=True)
    return JOBS / f"{name}.json"


def _write(name: str, state: dict) -> None:
    p = _path(name)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.replace(tmp, p)


def _alive(pid: int) -> bool:
    if not pid:
        return False
    if sys.platform == "win32":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def status(name: str) -> dict | None:
    """{'name','label','state' (running|done|failed|stopped),'started','ended','seconds','rc','log','last_line'} or None."""
    p = _path(name)
    if not p.exists():
        return None
    try:
        s = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if s.get("state") == "running" and not _alive(int(s.get("pid") or 0)):
        s["state"] = "stopped"  # wrapper vanished (PC restarted, process killed)
    end = s.get("ended") or time.time()
    s["seconds"] = max(0.0, end - float(s.get("started") or end))
    s["last_line"] = ""
    log = Path(s.get("log") or "")
    if log.exists():
        try:
            tail = log.read_bytes()[-3000:].decode("utf-8", "ignore").replace("\r", "\n").splitlines()
            s["last_line"] = next((ln.strip() for ln in reversed(tail) if ln.strip()), "")
        except OSError:
            pass
    return s


def running(name: str) -> bool:
    s = status(name)
    return bool(s and s["state"] == "running")


def start(name: str, args: list[str], log: Path, label: str = "") -> bool:
    """Start `python <args>` in the background under `name`. Returns False if that job is already running."""
    if running(name):
        return False
    log.parent.mkdir(parents=True, exist_ok=True)
    _write(name, {"name": name, "label": label or name, "state": "starting", "started": time.time(), "log": str(log), "pid": 0,
                  "args": args})
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    p = subprocess.Popen([sys.executable, "-m", "swingdesk.core.bgjobs", name, str(log), label or name, *args], cwd=str(config.ROOT),
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags,
                         start_new_session=sys.platform != "win32")
    s = json.loads(_path(name).read_text(encoding="utf-8"))
    if s.get("state") == "starting":  # the wrapper overwrites this within a moment; keep its pid meanwhile
        s.update(state="running", pid=p.pid)
        _write(name, s)
    return True


def clear(name: str) -> None:
    try:
        _path(name).unlink()
    except OSError:
        pass


def _main(argv: list[str]) -> int:
    name, log, label, args = argv[0], Path(argv[1]), argv[2], argv[3:]
    t0 = time.time()
    _write(name, {"name": name, "label": label, "state": "running", "pid": os.getpid(), "started": t0, "log": str(log), "args": args,
                  "started_at": datetime.now().isoformat(timespec="seconds")})
    with open(log, "w", encoding="utf-8") as fh:
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        rc = subprocess.call([sys.executable, *args], cwd=str(config.ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env,
                             creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    _write(name, {"name": name, "label": label, "state": "done" if rc == 0 else "failed", "pid": os.getpid(), "started": t0,
                  "ended": time.time(), "rc": rc, "log": str(log), "args": args})
    return rc


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
