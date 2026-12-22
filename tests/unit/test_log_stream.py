"""Reading Kaggle's log responses: a live event stream while the session runs, a JSON list once it has ended."""

import io
import json
from types import SimpleNamespace
from typing import Any

import pytest
import requests

from kgpu.auth import Credentials
from kgpu.errors import NetworkError
from kgpu.kaggle_client import Kaggle, KernelRef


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
