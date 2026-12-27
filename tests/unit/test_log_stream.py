"""Reading Kaggle's log responses: a live event stream while the session runs, a JSON list once it has ended."""

import io
import json
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import requests

from kgpu import cli, runs
from kgpu.auth import Credentials
from kgpu.config import Settings
from kgpu.errors import NetworkError, TooManyRequestsError
from kgpu.kaggle_client import Kaggle, KernelRef
from kgpu.kaggle_types import LogLine


def _response(content_type: str, body: bytes) -> requests.Response:
    resp = requests.Response()
    resp.status_code = 200
    resp.headers["Content-Type"] = content_type
    resp.raw = io.BytesIO(body)
    # what requests sets for a text/* type without a charset (Kaggle's live stream declares none)
    resp.encoding = "ISO-8859-1" if content_type.startswith("text/") else "utf-8"
    return resp


def _sse(*events: dict[str, str]) -> bytes:
    lines = [f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events] + ["data: END_OF_LOG\n\n"]
    return "".join(lines).encode("utf-8")


def test_live_stream_is_read_as_utf8() -> None:
    # tqdm bars, accents and CJK text, as a live run printed them (event streams are UTF-8 by definition)
    text = "100%|█████| é ü 中文 🚀"
    events = list(Kaggle._events(_response("text/event-stream", _sse({"stream_name": "stdout", "data": text}))))
    assert events == [{"stream_name": "stdout", "data": text}]


def test_finished_session_log_is_read_as_utf8() -> None:
    body = json.dumps([{"stream_name": "stdout", "data": "100%|█████|"}], ensure_ascii=False).encode("utf-8")
    assert [e["data"] for e in Kaggle._events(_response("application/json", body))] == ["100%|█████|"]


CANCELLED, RUNNING = "CANCEL_ACKNOWLEDGED", "RUNNING"
LOG = json.dumps([{"stream_name": "stdout", "data": "epoch 1"}]).encode()


def _kaggle(monkeypatch: pytest.MonkeyPatch, replies: list[bytes], states: list[str]) -> Kaggle:
    """A client whose log requests get `replies` and status requests get `states`, in order; the last one repeats.
    A JSON reply is parsed on arrival, as Kaggle's library does: an empty one (seen for a run cancelled while it was
    queued: HTTP 200, application/json, no body) fails right there."""

    def next_of(items: list[Any]) -> Any:
        return items.pop(0) if len(items) > 1 else items[0]

    def logs(_request: Any) -> requests.Response:
        reply = _response("application/json", next_of(replies))
        reply.json()
        return reply

    sdk = SimpleNamespace(
        kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(get_kernel_session_logs_stream=logs))
    )
    kaggle = Kaggle(Credentials("alice", "ACCESS_TOKEN", token="t"), sdk_client=sdk)
    monkeypatch.setattr(kaggle, "status", lambda ref, version: (next_of(states), ""))
    monkeypatch.setattr("kgpu.kaggle_client.time.sleep", lambda _s: None)
    return kaggle


def _lines(kaggle: Kaggle) -> list[str]:
    return [line.text for line in kaggle.stream_logs(KernelRef("alice", "kgpu-x"), 1)]


def test_a_run_cancelled_while_queued_has_an_empty_log(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _lines(_kaggle(monkeypatch, [b""], [CANCELLED])) == []


def test_an_empty_reply_does_not_end_a_run_that_is_still_going(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _lines(_kaggle(monkeypatch, [b"", b"", LOG], [RUNNING])) == ["epoch 1"]


def test_a_log_saved_just_after_an_empty_reply_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _lines(_kaggle(monkeypatch, [b"", LOG], ["COMPLETE"])) == ["epoch 1"]


def test_empty_replies_from_a_live_run_end_in_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(NetworkError, match="live log"):
        _lines(_kaggle(monkeypatch, [b""], [RUNNING]))


def test_a_garbled_reply_is_asked_for_again(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _lines(_kaggle(monkeypatch, [b"<html>busy</html>", LOG], [RUNNING])) == ["epoch 1"]


class _Logs:
    username = "a"

    def __init__(self, state: str, *lines: str) -> None:
        self.state, self.lines = state, lines

    def status(self, *_: object) -> tuple[str, str]:
        return self.state, ""

    def stream_logs(self, *_: object) -> Iterator[LogLine]:
        if self.state == "QUEUED":
            pytest.fail("Kaggle holds this request for two minutes and then refuses it")
        return iter([LogLine(i, "stdout", text, float(i)) for i, text in enumerate(self.lines)])

    log_so_far = stream_logs


def _logs(
    project: Path,
    monkeypatch: pytest.MonkeyPatch,
    kaggle: _Logs,
    *words: str,
    pushed: str = "2026-12-26T00:00:00+00:00",
) -> int:
    (project / "kgpu.toml").write_text("")
    record = runs.RunRecord(
        run_id="20261226-000000-aaaa", notebook="a/kgpu-b", version=3, entry="train.py", args=[], gpu=True,
        launch="python", nproc=1, launch_reason="", time_limit_s=1, bundle_sha256="", bundle_files={},
        history=[{"at": pushed, "what": "pushed"}],
    )  # fmt: skip
    runs.RunStore(project, Settings()).save(record)
    monkeypatch.chdir(project)
    monkeypatch.setattr(cli, "_connect", lambda rep: kaggle)
    return cli.main(["logs", "1", *words])


SAMPLE = 'KGPU {"v":1,"type":"sample","t":1.0,"gpus":[]}'
METRIC = 'KGPU {"v":1,"type":"metric","t":2.0,"step":7,"values":{"loss":0.5}}'


@pytest.mark.parametrize("words", [(), ("--plain",)])
def test_logs_show_the_program_and_not_kgpus_own_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], words: tuple[str, ...]
) -> None:
    kaggle = _Logs("RUNNING", SAMPLE, "Requirement already satisfied: x", f"50%{SAMPLE}\n{SAMPLE}\nepoch 1", METRIC)
    assert _logs(tmp_path, monkeypatch, kaggle, *words) == 0
    out = capsys.readouterr()
    assert out.out == "Requirement already satisfied: x\n50%\nepoch 1\n"
    assert "metric step=7 loss=0.5" in out.err and "KGPU" not in out.err


def test_logs_for_programs_leave_nothing_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _logs(tmp_path, monkeypatch, _Logs("RUNNING", SAMPLE, "epoch 1"), "--json") == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["text"] for line in lines if line["kind"] == "log"] == [SAMPLE, "epoch 1"]


def test_logs_of_a_run_that_waits_answer_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pushed = (datetime.now(UTC) - timedelta(minutes=34)).isoformat(timespec="seconds")
    assert _logs(tmp_path, monkeypatch, _Logs("QUEUED"), pushed=pushed) == 0
    said = capsys.readouterr().err
    assert "run 1 has not started: it has been waiting for a machine for 34 min" in said and "kgpu attach 1" in said


def test_logs_of_a_program_that_has_printed_nothing_yet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _logs(tmp_path, monkeypatch, _Logs("RUNNING", SAMPLE)) == 0
    assert "run 1 has printed nothing so far" in capsys.readouterr().err


def _live(monkeypatch: pytest.MonkeyPatch, *texts: str | None) -> tuple[Kaggle, threading.Event]:
    """A client whose run goes on: its log is opened at 100 s by Kaggle's clock, and None is where it stays silent."""
    silent = threading.Event()

    def stream(ref: KernelRef, version: int, *, on_open: Any = None, **_: Any) -> Iterator[LogLine]:
        on_open(100.0)
        for i, text in enumerate(texts):
            if text is None:
                silent.set()
                threading.Event().wait()
            yield LogLine(i, "stdout", str(text), None)

    kaggle = Kaggle(Credentials("alice", "ACCESS_TOKEN", token="t"), sdk_client=SimpleNamespace())
    monkeypatch.setattr(kaggle, "stream_logs", stream)
    return kaggle, silent


def _sample(t: float) -> str:
    return f'KGPU {{"v":1,"type":"sample","t":{t},"gpus":[]}}'


REF = KernelRef("alice", "kgpu-x")


def test_the_log_so_far_ends_where_the_present_begins(monkeypatch: pytest.MonkeyPatch) -> None:
    kaggle, _ = _live(monkeypatch, "a", _sample(98), "b", _sample(100.5), "printed after the question", None)
    assert [line.text for line in kaggle.log_so_far(REF, 1)] == ["a", _sample(98), "b", _sample(100.5)]


def test_the_log_so_far_of_a_silent_job_ends_too(monkeypatch: pytest.MonkeyPatch) -> None:
    kaggle, silent = _live(monkeypatch, "a", None)
    assert [line.text for line in kaggle.log_so_far(REF, 1, quiet_s=0.05)] == ["a"] and silent.is_set()


def test_an_error_while_reading_the_log_so_far_is_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    kaggle, _ = _live(monkeypatch)

    def broken(*_: Any, **__: Any) -> Iterator[LogLine]:
        yield LogLine(0, "stdout", "a", None)
        raise NetworkError("Lost the live log connection.")

    monkeypatch.setattr(kaggle, "stream_logs", broken)
    lines = kaggle.log_so_far(REF, 1)
    assert next(lines).text == "a"
    with pytest.raises(NetworkError):
        next(lines)


def test_kaggles_clock_comes_from_its_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    kaggle = _kaggle(monkeypatch, [LOG], [RUNNING])
    ask = kaggle._kernels.get_kernel_session_logs_stream

    def dated(request: Any) -> requests.Response:
        reply: requests.Response = ask(request)
        reply.headers["Date"] = "Thu, 01 Jan 1970 00:01:40 GMT"
        return reply

    monkeypatch.setattr(kaggle._kernels, "get_kernel_session_logs_stream", dated)
    opened: list[float] = []
    assert len(list(kaggle.stream_logs(REF, 1, on_open=opened.append))) == 1 and opened == [100.0]


def test_logs_of_a_running_job_say_how_to_follow_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _logs(tmp_path, monkeypatch, _Logs("RUNNING", "epoch 1")) == 0
    assert "that is all until now; kgpu attach 1 follows the run" in capsys.readouterr().err
    done = 'KGPU {"v":1,"type":"done","t":3.0,"exit":0,"seconds":2.0}'
    assert _logs(tmp_path, monkeypatch, _Logs("RUNNING", "epoch 1", done)) == 0
    assert "kgpu attach" not in capsys.readouterr().err
    assert _logs(tmp_path, monkeypatch, _Logs("COMPLETE", "epoch 1")) == 0
    assert "kgpu attach" not in capsys.readouterr().err


def test_logs_of_a_job_that_has_only_just_begun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _logs(tmp_path, monkeypatch, _Logs("RUNNING")) == 0
    assert "run 1 has printed nothing so far" in capsys.readouterr().err


@pytest.mark.parametrize(("header", "tries", "said"), [({"Retry-After": "120"}, 1, 120.0), ({}, 6, None)])
def test_too_many_requests_is_an_error_of_its_own(
    monkeypatch: pytest.MonkeyPatch, header: dict[str, str], tries: int, said: float | None
) -> None:
    asked: list[int] = []

    def refuse() -> None:
        asked.append(1)
        reply = _response("application/json", b'{"message": "Too many requests"}')
        reply.status_code = 429
        reply.headers.update(header)
        reply.raise_for_status()

    kaggle = _kaggle(monkeypatch, [LOG], [RUNNING])
    with pytest.raises(TooManyRequestsError, match="Too many requests") as refused:
        kaggle._call(refuse, retry=True)
    assert len(asked) == tries and refused.value.retry_after_s == said and refused.value.exit_code == 5
