import base64
import json
from pathlib import Path
from typing import Any

import pytest

from kgpu import shell
from kgpu.errors import UsageError


def test_parse_line() -> None:
    p = shell.parse_line
    assert p("  ") == shell.Action("none")
    assert p("ls -la | grep x") == shell.Action("shell", ("ls -la | grep x",))
    assert p("cd /tmp") == shell.Action("cd", ("/tmp",)) and p("cd") == shell.Action("cd", ("~",))
    assert p("cdx") == shell.Action("shell", ("cdx",))
    assert p(":put 'my file.bin' data/") == shell.Action("put", ("my file.bin", "data/"))
    assert p(":py print(1)") == shell.Action("python", ("print(1)",))
    assert p("exit") == p(":q") == shell.Action("exit")
    for bad in (":nope", ":put", ":get a b c", ":py"):
        with pytest.raises(UsageError):
            p(bad)


def test_remote_paths_stay_in_the_working_folder() -> None:
    assert shell.remote_path("/kaggle/working", "a.bin") == "a.bin"
    assert shell.remote_path("/kaggle/working/sub", "a.bin") == "sub/a.bin"
    assert shell.remote_path("/tmp", "/kaggle/working/x") == "x"
    with pytest.raises(UsageError):
        shell.remote_path("/tmp", "a.bin")


def test_jupyter_keeps_the_token_in_the_path_and_query() -> None:
    j = shell.Jupyter("https://proxy.example/k/123/SECRET/proxy?t=abc")
    assert j.url("/api/kernels") == "https://proxy.example/k/123/SECRET/proxy/api/kernels?t=abc"
    assert j.url("/x", websocket=True).startswith("wss://proxy.example/k/123/SECRET/proxy/x")


class FakeResponse:
    status_code = 200

    def json(self) -> Any:
        return {"id": "k1"}


def test_upload_is_chunked_above_the_single_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shell, "SINGLE_UPLOAD_MAX", 10)
    monkeypatch.setattr(shell, "UPLOAD_CHUNK", 4)
    bodies: list[dict[str, Any]] = []

    def fake_request(method: str, url: str, **kwargs: Any) -> FakeResponse:
        bodies.append(kwargs["json"])
        return FakeResponse()

    monkeypatch.setattr(shell.requests, "request", fake_request)
    data = bytes(range(11))
    (tmp_path / "f").write_bytes(data)
    shell.Jupyter("https://h/k/1/T").upload(tmp_path / "f", "dir/f")
    assert [b["chunk"] for b in bodies] == [1, 2, -1]
    assert b"".join(base64.b64decode(b["content"]) for b in bodies) == data
    bodies.clear()
    (tmp_path / "small").write_bytes(b"abc")
    shell.Jupyter("https://h/k/1/T").upload(tmp_path / "small", "small")
    assert "chunk" not in bodies[0] and base64.b64decode(bodies[0]["content"]) == b"abc"


class FakeSocket:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.replies: list[dict[str, Any]] = []

    def send(self, text: str) -> None:
        msg = json.loads(text)
        self.sent.append(msg)
        parent = {"msg_id": msg["header"]["msg_id"]}
        self.replies = [
            {"parent_header": {"msg_id": "other"}, "msg_type": "stream", "content": {"text": "not ours"}},
            {"parent_header": parent, "msg_type": "stream", "content": {"text": "hello\n"}},
            {"parent_header": parent, "msg_type": "error", "content": {"traceback": ["\x1b[31mValueError\x1b[0m: x"]}},
            {"parent_header": parent, "msg_type": "status", "content": {"execution_state": "idle"}},
        ]

    def recv(self) -> str:
        return json.dumps(self.replies.pop(0))


def test_execute_streams_its_own_output_and_reports_errors() -> None:
    j = shell.Jupyter("https://h/k/1/T")
    j._ws = FakeSocket()
    seen: list[str] = []
    assert j.execute("print('hello')", seen.append) is False
    assert "".join(seen) == "hello\nValueError: x\n"  # colour codes removed, other messages ignored


class FakeJupyter:
    def __init__(self) -> None:
        self.code: list[str] = []
        self.closed = 0

    def execute(self, code: str, out: Any) -> bool:
        self.code.append(code)
        out("/kaggle/working/sub\n" if "getcwd" in code else "")
        return True

    def close(self) -> None:
        self.closed += 1

    def interrupt(self) -> None: ...


def test_shell_loop_runs_commands_and_stops_once(capsys: pytest.CaptureFixture[str]) -> None:
    fake, stops = FakeJupyter(), []
    sh = shell.Shell(fake, "https://browser", False, lambda: stops.append(1), lambda _m: None, idle_s=3600)  # type: ignore[arg-type]
    lines = iter(["ls", "cd sub", ":bogus", ":url", "exit", "never"])
    sh.loop(read=lambda _prompt: next(lines))
    assert fake.code[0] == "get_ipython().system('ls')" and sh.cwd == "/kaggle/working/sub"
    out = capsys.readouterr().out
    assert "unknown command :bogus" in out and "https://browser" in out and "do not share" in out
    sh.stop()
    assert stops == [1] and fake.closed == 1  # stopped exactly once, even when asked twice


def test_shell_loop_stops_on_end_of_input() -> None:
    stops: list[int] = []
    sh = shell.Shell(FakeJupyter(), "", True, lambda: stops.append(1), lambda _m: None, idle_s=3600)  # type: ignore[arg-type]

    def eof(_prompt: str) -> str:
        raise EOFError

    sh.loop(read=eof)
    assert stops == [1]


def test_runtime_code_makes_kgpu_importable(tmp_path: Path) -> None:
    from kgpu.packing import runtime_sources
    from kgpu.protocol import JobPaths

    code = shell.runtime_code(runtime_sources()).replace(repr(JobPaths.RUNTIME_DIR), repr(str(tmp_path)))
    import os
    import sys

    saved_path, saved_env = list(sys.path), os.environ.get("PYTHONPATH")
    try:
        exec(code, {})
        assert (tmp_path / "kgpu" / "ckpt.py").is_file() and os.environ["PYTHONPATH"].startswith(str(tmp_path))
    finally:
        sys.path[:] = saved_path
        if saved_env is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = saved_env
