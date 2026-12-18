"""Every Kaggle behaviour kgpu relies on, checked against the real service (free CPU sessions)."""

from __future__ import annotations

import time
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from kgpu.kaggle_client import TERMINAL_STATES, Kaggle, KernelRef, PushSpec

pytestmark = pytest.mark.live

SCRIPT = """
import os, time
print("KGPU-LIVETEST start", os.environ.get("KAGGLE_CONTAINER_NAME", "").split("-")[-2], flush=True)
os.makedirs("/kaggle/working/sub", exist_ok=True)
open("/kaggle/working/sub/result.txt", "w").write("ok")
for i in range(5):
    print("tick", i, flush=True)
    time.sleep(1)
print("KGPU-LIVETEST end", flush=True)
"""


def wait_terminal(kaggle: Kaggle, ref: KernelRef, version: int, limit_s: float = 900) -> str:
    deadline = time.monotonic() + limit_s
    while time.monotonic() < deadline:
        state, _ = kaggle.status(ref, version)
        if state in TERMINAL_STATES:
            return state
        time.sleep(5)
    raise TimeoutError(f"{ref} v{version} did not finish in {limit_s} s")


@pytest.fixture(scope="module")
def finished_run(kaggle: Kaggle, livetest_ref: KernelRef) -> tuple[int, list[str]]:
    version = kaggle.push(PushSpec(ref=livetest_ref, code=SCRIPT, gpu=False, internet=False, timeout_s=600))
    lines = [line.text for line in kaggle.stream_logs(livetest_ref, version)]  # follows the live stream to the end
    assert wait_terminal(kaggle, livetest_ref, version) == "COMPLETE"
    return version, lines


def test_quota_is_exact_and_utc(kaggle: Kaggle) -> None:
    q = kaggle.quota()
    assert q.allowed >= timedelta(hours=1)
    assert q.refresh_at.tzinfo is not None and q.refresh_at.utcoffset() == timedelta(0)
    assert q.refresh_at > datetime.now(UTC) - timedelta(minutes=5)
    assert timedelta(0) <= q.used <= q.allowed + timedelta(hours=1)


def test_missing_notebook_has_no_version(kaggle: Kaggle) -> None:
    assert kaggle.current_version(KernelRef(kaggle.username, "kgpu-does-not-exist-7f3a9c")) is None


def test_push_stream_status(finished_run: tuple[int, list[str]], kaggle: Kaggle, livetest_ref: KernelRef) -> None:
    _, lines = finished_run
    assert kaggle.current_version(livetest_ref) is not None
    text = "\n".join(lines)
    assert "KGPU-LIVETEST start" in text and "KGPU-LIVETEST end" in text
    assert [line for line in lines if line.startswith("tick")] == [f"tick {i}" for i in range(5)]


def test_finished_log_replays_identically(
    finished_run: tuple[int, list[str]], kaggle: Kaggle, livetest_ref: KernelRef
) -> None:
    version, live_lines = finished_run
    replay = [line.text for line in kaggle.stream_logs(livetest_ref, version)]
    assert [x for x in replay if "KGPU-LIVETEST" in x or x.startswith("tick")] == [
        x for x in live_lines if "KGPU-LIVETEST" in x or x.startswith("tick")
    ]


def test_outputs_list_and_zip(
    finished_run: tuple[int, list[str]], kaggle: Kaggle, livetest_ref: KernelRef, tmp_path: Path
) -> None:
    version, lines = finished_run
    names = kaggle.list_outputs(livetest_ref, version)
    assert "sub/result.txt" in names
    session_id = int(next(x for x in lines if x.startswith("KGPU-LIVETEST start")).split()[-1])
    zpath = kaggle.download_outputs_zip(session_id, tmp_path / "out.zip")
    with zipfile.ZipFile(zpath) as zf:
        assert zf.read("sub/result.txt") == b"ok"
