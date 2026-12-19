"""`kgpu shell`: a terminal on a Kaggle machine, through Kaggle's documented Jupyter Server.

The session starts in about 15 s with the project's files in /kaggle/working. Each line typed runs as a shell
command on Kaggle with its output streamed back (`cd` persists); lines starting with ":" are kgpu's own commands
(`:help`). Quota is charged from start to stop like any session, so the session is stopped on every way out:
`exit`, Ctrl-D, an error, and after `shell_idle_s` without input. Kaggle itself ends an unattended interactive
session within an hour (research 02: alive at 30 min, gone at 60 min).

The Jupyter URLs carry the session's access token in their path, so they are never logged; `:url` shows the
browser one on request, for JupyterLab or VS Code ("existing Jupyter server").
"""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import requests

from kgpu.errors import KgpuError, NetworkError, UsageError
from kgpu.packing import runtime_sources
from kgpu.protocol import JobPaths

HTTP_TIMEOUT_S = (15.0, 300.0)
WS_TIMEOUT_S = 120.0
SINGLE_UPLOAD_MAX = 32 * 1024 * 1024  # larger files go up in chunks (Jupyter Server's chunked contents API)
UPLOAD_CHUNK = 16 * 1024 * 1024
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
REMOTE_ROOT = JobPaths.WORK_DIR
HELP = """kgpu shell: type shell commands; they run on Kaggle (cwd starts at /kaggle/working, `cd` persists).
  :put LOCAL [REMOTE]   upload a file          :get REMOTE [LOCAL]   download a file
  :gpu                  nvidia-smi             :py CODE              run Python in the session
  :url                  browser URL (JupyterLab / VS Code); it carries an access token: do not share it
  :help                 this text              exit, :q or Ctrl-D    stop the session (stops the quota)
  Ctrl-C interrupts a running command."""


@dataclass(frozen=True)
class Action:
    kind: str  # "shell" | "cd" | "python" | "put" | "get" | "gpu" | "url" | "help" | "exit" | "none"
    args: tuple[str, ...] = ()


def parse_line(line: str) -> Action:
    """What a typed line asks for. Shell syntax is passed through untouched; only kgpu's own commands are split."""
    text = line.strip()
    if not text:
        return Action("none")
    if text in ("exit", "quit", ":q", ":exit", ":quit"):
        return Action("exit")
    if text == "cd" or text.startswith("cd "):
        return Action("cd", (text[2:].strip() or "~",))
    if not text.startswith(":"):
        return Action("shell", (text,))
    name, _, rest = text[1:].partition(" ")
    if name == "py":
        if not rest.strip():
            raise UsageError("usage: :py CODE")
        return Action("python", (rest,))
    if name in ("put", "get"):
        parts = shlex.split(rest)
        if len(parts) not in (1, 2):
            raise UsageError(f"usage: :{name} {'LOCAL [REMOTE]' if name == 'put' else 'REMOTE [LOCAL]'}")
        return Action(name, tuple(parts))
    if name in ("gpu", "url", "help"):
        return Action(name)
    raise UsageError(f"unknown command :{name} (:help lists them)")


class Jupyter:
    """The parts of the Jupyter Server API the shell needs: a kernel, its websocket, file upload and download."""

    def __init__(self, url: str) -> None:
        parts = urlsplit(url)
        self.base = f"{parts.scheme}://{parts.netloc}{parts.path}".rstrip("/")
        self.query = parts.query
        self.kernel_id = ""
        self._ws: Any = None
        self._session = uuid.uuid4().hex

    def url(self, path: str, websocket: bool = False) -> str:
        base = "wss://" + self.base.split("://", 1)[1] if websocket else self.base
        return base + path + (f"?{self.query}" if self.query else "")

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        try:
            resp = requests.request(method, self.url(path), timeout=HTTP_TIMEOUT_S, **kwargs)
        except (requests.ConnectionError, requests.Timeout) as exc:
            raise NetworkError("The session's server did not answer.", "It may have stopped; start a new one.") from exc
        if resp.status_code >= 400:
            raise KgpuError(f"The session's server refused {method} {path.split('?')[0]} (HTTP {resp.status_code}).")
        return resp

    def start_kernel(self) -> None:
        self.kernel_id = str(self._request("POST", "/api/kernels", json={}).json()["id"])
        self.connect()

    def connect(self) -> None:
        import websocket

        target = self.url(f"/api/kernels/{self.kernel_id}/channels", websocket=True)
        self._ws = websocket.create_connection(target, timeout=WS_TIMEOUT_S)

    def interrupt(self) -> None:
        self._request("POST", f"/api/kernels/{self.kernel_id}/interrupt")

    def execute(self, code: str, out: Callable[[str], None]) -> bool:
        """Run code in the kernel, passing its output on as it arrives. -> False if it raised."""
        msg_id = uuid.uuid4().hex
        header = {"msg_id": msg_id, "username": "kgpu", "session": self._session, "msg_type": "execute_request",
                  "version": "5.3"}  # fmt: skip
        content = {"code": code, "silent": False, "store_history": False, "user_expressions": {},
                   "allow_stdin": False}  # fmt: skip
        self._ws.send(json.dumps({"header": header, "parent_header": {}, "metadata": {}, "content": content,
                                  "channel": "shell"}))  # fmt: skip
        ok = True
        while True:
            message = json.loads(self._ws.recv())
            if message.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            kind, body = message.get("msg_type"), message.get("content", {})
            if kind == "stream":
                out(body.get("text", ""))
            elif kind in ("execute_result", "display_data"):
                out(str(body.get("data", {}).get("text/plain", "")) + "\n")
            elif kind == "error":
                ok = False
                out(_ANSI.sub("", "\n".join(body.get("traceback") or [f"{body.get('ename')}: {body.get('evalue')}"])))
                out("\n")
            elif kind == "status" and body.get("execution_state") == "idle":
                return ok

    def upload(self, local: Path, remote: str, on_bytes: Callable[[int], None] | None = None) -> None:
        """Upload a file of any size (chunked above SINGLE_UPLOAD_MAX, as JupyterLab does)."""
        size = local.stat().st_size
        path = "/api/contents/" + quote(remote)
        with local.open("rb") as fh:
            if size <= SINGLE_UPLOAD_MAX:
                body: dict[str, Any] = {
                    "type": "file",
                    "format": "base64",
                    "content": base64.b64encode(fh.read()).decode(),
                }
                self._request("PUT", path, json=body)
                if on_bytes:
                    on_bytes(size)
                return
            number = 1
            while chunk := fh.read(UPLOAD_CHUNK):
                last = fh.tell() >= size
                body = {"type": "file", "format": "base64", "content": base64.b64encode(chunk).decode(),
                        "chunk": -1 if last else number}  # fmt: skip
                self._request("PUT", path, json=body)
                if on_bytes:
                    on_bytes(len(chunk))
                number += 1

    def download(self, remote: str, local: Path) -> int:
        """Download a file (streamed). -> bytes written."""
        partial = local.with_name(local.name + ".part")
        written = 0
        with self._request("GET", "/files/" + quote(remote), stream=True) as resp, partial.open("wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                fh.write(chunk)
                written += len(chunk)
        partial.replace(local)
        return written

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close()
            finally:
                self._ws = None


def remote_path(cwd: str, name: str) -> str:
    """A path for the contents API, which is relative to /kaggle/working."""
    full = name if name.startswith("/") else f"{cwd.rstrip('/')}/{name}"
    if not (full == REMOTE_ROOT or full.startswith(REMOTE_ROOT + "/")):
        raise UsageError(f"Files move in and out of {REMOTE_ROOT} only (asked for {full}).")
    return full[len(REMOTE_ROOT) :].lstrip("/")


class IdleWatch:
    """Stops the session after `limit_s` without input while no command runs (the quota burns while it is open)."""

    def __init__(self, limit_s: float, on_idle: Callable[[], None]) -> None:
        self.limit_s = limit_s
        self.on_idle = on_idle
        self.last = time.monotonic()
        self.busy = False
        self._stop = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    def touch(self) -> None:
        self.last = time.monotonic()

    def stop(self) -> None:
        self._stop.set()

    def _watch(self) -> None:
        while not self._stop.wait(5):
            if not self.busy and time.monotonic() - self.last >= self.limit_s:
                self.on_idle()
                return


def stdout_writer(text: str) -> None:
    print(text, end="", flush=True)


def cwd_of(jupyter: Jupyter) -> str:
    seen: list[str] = []
    jupyter.execute("import os; print(os.getcwd())", seen.append)
    return "".join(seen).strip() or REMOTE_ROOT


def runtime_code(sources: dict[str, str]) -> str:
    """Python for the session that makes `import kgpu` work there, as in a batch job: the same helper modules in
    the same folder, on sys.path and on PYTHONPATH (which the shell commands inherit)."""
    return (
        "import json as _j, os as _o, sys as _s\n"
        f"_d = {JobPaths.RUNTIME_DIR!r}\n"
        "_o.makedirs(_o.path.join(_d, 'kgpu'), exist_ok=True)\n"
        f"for _n, _t in _j.loads({json.dumps(sources)!r}).items():\n"
        "    open(_o.path.join(_d, 'kgpu', _n), 'w', encoding='utf-8').write(_t)\n"
        "_s.path.insert(0, _d)\n"
        "_o.environ['PYTHONPATH'] = _o.pathsep.join(p for p in (_d, _o.environ.get('PYTHONPATH', '')) if p)\n"
    )


def send_project(jupyter: Jupyter, archive: bytes, files: int, info: Callable[[str], None]) -> None:
    """Unpack the project into /kaggle/working and install kgpu's job helpers, as a run would have them."""
    name = f"kgpu_project_{uuid.uuid4().hex[:8]}.zip"
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / name
        local.write_bytes(archive)
        jupyter.upload(local, name)
    code = (f"import os, zipfile; zipfile.ZipFile({name!r}).extractall({REMOTE_ROOT!r}); os.remove({name!r}); "
            f"os.chdir({REMOTE_ROOT!r})")  # fmt: skip
    if not jupyter.execute(code, stdout_writer) or not jupyter.execute(runtime_code(runtime_sources()), stdout_writer):
        raise KgpuError("Could not unpack the project in the session.")
    info(f"project: {files} files in {REMOTE_ROOT}")


class Shell:
    """The prompt loop. `stop` ends the Kaggle session; it is called exactly once, on whatever ends the loop."""

    def __init__(self, jupyter: Jupyter, browser_url: str, gpu: bool, stop: Callable[[], None],
                 info: Callable[[str], None], idle_s: float) -> None:  # fmt: skip
        self.jupyter = jupyter
        self.browser_url = browser_url
        self.gpu = gpu
        self.info = info
        self.started = time.monotonic()
        self.cwd = REMOTE_ROOT
        self._stop = stop
        self._stopped = threading.Lock()
        self.idle = IdleWatch(idle_s, self._idle_stop)

    def stop(self) -> None:
        if self._stopped.acquire(blocking=False):
            self.idle.stop()
            self.jupyter.close()
            self._stop()

    def _idle_stop(self) -> None:
        self.info(f"no input for {self.idle.limit_s / 60:.0f} min: stopping the session to save quota")
        self.stop()
        os._exit(0)  # the main thread is blocked reading input; nothing is left to clean up

    def prompt(self) -> str:
        minutes = int(time.monotonic() - self.started) // 60
        return f"kgpu {'GPU' if self.gpu else 'CPU'} {minutes}m {self.cwd}$ "

    def loop(self, read: Callable[[str], str] = input) -> None:
        try:
            while True:
                try:
                    line = read(self.prompt())
                except KeyboardInterrupt:
                    print("\n(exit or Ctrl-D stops the session)")
                    continue
                except EOFError:
                    print()
                    return
                self.idle.touch()
                try:
                    action = parse_line(line)
                except UsageError as exc:
                    print(exc.message)
                    continue
                if action.kind == "exit":
                    return
                self.idle.busy = True
                try:
                    self.do(action)
                except KeyboardInterrupt:
                    self.jupyter.interrupt()
                    print("\n(interrupted)")
                except UsageError as exc:
                    print(exc.message)
                finally:
                    self.idle.busy = False
                    self.idle.touch()
        finally:
            self.stop()

    def run(self, code: str) -> None:
        try:
            self.jupyter.execute(code, stdout_writer)
        except KeyboardInterrupt:
            self.jupyter.interrupt()
            self.jupyter.execute("pass", lambda _t: None)  # let the interrupted cell finish reporting
            print("\n(interrupted)")

    def do(self, action: Action) -> None:
        if action.kind == "none":
            return
        if action.kind == "help":
            print(HELP)
        elif action.kind == "url":
            print(self.browser_url)
            print("(this URL gives full access to the session: do not share it)")
        elif action.kind == "shell":
            self.run(f"get_ipython().system({action.args[0]!r})")
        elif action.kind == "gpu":
            self.run("get_ipython().system('nvidia-smi')")
        elif action.kind == "python":
            self.run(action.args[0])
        elif action.kind == "cd":
            self.run(f"import os; os.chdir(os.path.expanduser({action.args[0]!r}))")
            self.cwd = cwd_of(self.jupyter)
        elif action.kind == "put":
            local = Path(action.args[0]).expanduser()
            if not local.is_file():
                raise UsageError(f"{local} is not a file.")
            target = remote_path(self.cwd, action.args[1] if len(action.args) > 1 else local.name)
            t = time.monotonic()
            self.jupyter.upload(local, target)
            took = time.monotonic() - t
            print(f"uploaded {local.stat().st_size / 1e6:.1f} MB to {REMOTE_ROOT}/{target} in {took:.1f} s")
        elif action.kind == "get":
            source = remote_path(self.cwd, action.args[0])
            local = Path(action.args[1]).expanduser() if len(action.args) > 1 else Path(source.rsplit("/", 1)[-1])
            if local.is_dir():
                local = local / source.rsplit("/", 1)[-1]
            t = time.monotonic()
            size = self.jupyter.download(source, local)
            print(f"downloaded {size / 1e6:.1f} MB to {local} in {time.monotonic() - t:.1f} s")
