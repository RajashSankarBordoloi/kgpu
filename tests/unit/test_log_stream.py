"""Reading Kaggle's log responses: a live event stream while the session runs, a JSON list once it has ended."""

import io
import json

import requests

from kgpu.kaggle_client import Kaggle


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
