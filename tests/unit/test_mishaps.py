"""Things that go wrong midway. A run on Kaggle must never be lost, started twice, or half downloaded in silence."""

from __future__ import annotations

import errno
import io
import json
import shutil
import zipfile
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest
import requests

from kgpu import cli, runs
from kgpu.config import Settings
from kgpu.errors import KgpuError, NetworkError, UsageError
from kgpu.kaggle_client import Kaggle
from kgpu.kaggle_types import LogLine
from kgpu.patience import Patience

RUN = "20261220-000000-aaaa"
GONE = NetworkError("Could not reach Kaggle.", "Check your internet connection, then run the command again.")


def _record(**fields: Any) -> runs.RunRecord:
    base: dict[str, Any] = dict(
        run_id=RUN, notebook="a/kgpu-b", version=3, entry="train.py", args=[], gpu=True, launch="python", nproc=1,
        launch_reason="", time_limit_s=1, bundle_sha256="", bundle_files={}, state="RUNNING", session_id=7,
    )  # fmt: skip
    return runs.RunRecord(**{**base, **fields})


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> runs.RunStore:
    (tmp_path / "kgpu.toml").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    store = runs.RunStore(tmp_path, Settings())
    store.save(_record())
    return store


def _event(kind: str, **data: Any) -> str:
    return "KGPU " + json.dumps({"v": 1, "type": kind, "t": 1.0, **data})


LINES = [_event("session", session_id=7, gpus=[]), "step 1", "step 2", _event("done", exit=0, seconds=60.0)]


class Shaky:
    """Kaggle over a connection that breaks: `breaks` says after how many lines, one number for each connection."""

    username = "a"

    def __init__(self, *breaks: int, files: bytes = b"weights") -> None:
        self.breaks = list(breaks)
        self.files = files

    def status(self, *_: Any) -> tuple[str, str]:
        return "COMPLETE", ""

    def quota(self) -> Any:
        raise GONE

    def list_output_urls(self, *_: Any) -> list[tuple[str, str]]:
        return []

    def stream_logs(self, *_: Any) -> Any:
        upto = self.breaks.pop(0) if self.breaks else len(LINES)
        for i, text in enumerate(LINES[:upto]):
            yield LogLine(i, "stdout", text, float(i))
        if upto < len(LINES):
            raise GONE

    def download_outputs_zip(self, _session: int, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr("model.pt", self.files)
        return dest


def _attach(monkeypatch: pytest.MonkeyPatch, kaggle: Any) -> int:
    monkeypatch.setattr(cli, "_client", lambda: kaggle)
    return cli.main(["attach", "--plain"])


def test_a_lost_connection_comes_back_and_every_line_is_shown_once(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _attach(monkeypatch, Shaky(2, 1, 3)) == 0
    out = capsys.readouterr()
    assert out.out.count("step 1") == 1 and out.out.count("step 2") == 1
    assert "no connection to Kaggle; the run goes on there" in out.err and "connected to Kaggle again" in out.err
    assert "Run 1 finished" in out.out and store.read_log(RUN).count("step 1") == 1


def test_giving_up_never_says_to_run_it_again(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Following that advice after `kgpu run` would start a second run and cost the GPU hours twice."""
    monkeypatch.setattr(runs, "Patience", lambda tell=None: Patience(tell, limit_s=0))
    assert _attach(monkeypatch, Shaky(2)) == 6
    err = capsys.readouterr().err
    assert "Run 1 goes on on Kaggle. Go on with: kgpu attach 1" in err and "again." not in err


def test_a_connection_that_only_repeats_old_lines_is_not_back(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    monkeypatch.setattr("time.sleep", lambda s: now.__setitem__(0, now[0] + s))
    told: list[float | None] = []
    with pytest.raises(NetworkError):
        for _ in runs._lines(Shaky(*[2] * 10_000), _record(), Patience(told.append)):  # type: ignore[arg-type]
            pass
    assert 3600 <= now[0] < 3700 and None not in told


def test_a_full_disk_is_named_and_the_results_can_be_fetched_later(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    kaggle = Shaky()
    record = store.find("1")
    record.output_files, record.output_bytes = 1, 5_000_000_000
    store.save(record)
    usage = namedtuple("usage", "total used free")
    with monkeypatch.context() as m:
        m.setattr(shutil, "disk_usage", lambda _p: usage(9, 9, 1_000_000_000))
        assert _attach(m, kaggle) == 1
    err = capsys.readouterr().err
    assert "The disk is full: the results need 5.00 GB, and 1.00 GB are free." in err
    assert "its results are safe on Kaggle. Go on with: kgpu attach 1" in err
    assert _attach(monkeypatch, kaggle) == 0


def test_ctrl_c_during_the_download_says_how_to_go_on(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def stopped(*_: Any) -> None:
        raise KeyboardInterrupt

    kaggle = Shaky()
    monkeypatch.setattr(kaggle, "download_outputs_zip", stopped)
    assert _attach(monkeypatch, kaggle) == 130
    assert "kgpu attach 1 fetches its results" in capsys.readouterr().err


class _Reply:
    def __init__(self, broken: bool) -> None:
        self.broken = broken

    def iter_content(self, chunk_size: int) -> Any:
        yield b"half"
        if self.broken:
            raise requests.exceptions.ChunkedEncodingError("IncompleteRead")
        yield b" and half"

    def close(self) -> None:
        pass


def _client(replies: list[bool]) -> Kaggle:
    class Kernels:
        def download_kernel_output_zip(self, _req: Any) -> _Reply:
            return _Reply(replies.pop(0))

    class Client(Kaggle):
        def __init__(self) -> None:
            pass

        _kernels = Kernels()  # type: ignore[assignment]

    return Client()


def test_a_download_that_breaks_off_begins_again(store: runs.RunStore) -> None:
    dest = store.dir / "x.zip"
    assert _client([True, True, False]).download_outputs_zip(7, dest).read_bytes() == b"half and half"
    with pytest.raises(NetworkError, match="broke off"):
        _client([True] * 6).download_outputs_zip(7, store.dir / "y.zip")
    assert not (store.dir / "y.zip").exists() and not list(store.dir.glob("*.part"))


def test_a_file_under_its_name_is_always_whole(tmp_path: Path) -> None:
    class Breaks(io.BytesIO):
        def read(self, *_: Any) -> bytes:
            raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.raises(OSError, match="No space"):
        runs._keep(_record(), tmp_path, "model.pt", Breaks())
    assert list(tmp_path.iterdir()) == []


def test_a_big_checkpoint_does_not_have_to_fit_into_memory(tmp_path: Path) -> None:
    asked: list[int] = []

    class Big(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            asked.append(size or -1)
            return super().read(size)

    assert runs._keep(_record(), tmp_path, "model.pt", Big(b"0" * 5_000_000)) is True
    assert (tmp_path / "model.pt").stat().st_size == 5_000_000 and set(asked) == {runs.COPY_BYTES}


def test_nothing_starts_when_it_could_not_be_noted_down(store: runs.RunStore, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*_: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(runs, "atomic_write_text", full)
    with pytest.raises(UsageError, match="cannot write") as stopped:
        store.check_writable()
    assert stopped.value.hint == "Nothing was started."


def test_a_field_from_a_newer_kgpu_is_kept_and_does_not_matter(store: runs.RunStore) -> None:
    path = store.record_path(RUN)
    path.write_text(json.dumps({**json.loads(path.read_text()), "from_the_future": [1, 2]}))
    record = store.find("1")
    record.note("seen")
    store.save(record)
    saved = json.loads(path.read_text())
    assert saved["from_the_future"] == [1, 2] and saved["history"][-1]["what"] == "seen"


def test_records_have_no_field_that_kgpu_0_6_cannot_read() -> None:
    """Up to 0.6.0, one unknown field made every command of that version fail in the whole project."""
    fields_of_0_6 = {
        "run_id", "notebook", "version", "entry", "args", "gpu", "launch", "nproc", "launch_reason", "time_limit_s",
        "bundle_sha256", "bundle_files", "client_version", "schema", "state", "failure", "session_id", "exit_code",
        "deadline_signal_sent", "time_limit_reached", "session_s", "quota_before_s", "quota_after_s", "quota_left_s",
        "inputs", "experiments", "rest_of", "outputs_dir", "chain_parent", "chain_index", "chain_total", "successor",
        "handoff", "gpu_attempt", "gpu_retries", "no_gpu", "image", "smoke", "log_read", "output_files",
        "output_bytes", "history",
    }  # fmt: skip
    assert fields_of_0_6 == runs.RECORD_FIELDS


def test_an_unknown_problem_after_the_end_is_not_hidden(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    kaggle = Shaky()
    monkeypatch.setattr(runs, "wait_terminal", lambda *_a, **_k: (_ for _ in ()).throw(KgpuError("Odd.")))
    assert _attach(monkeypatch, kaggle) == 1
    assert "Odd." in capsys.readouterr().err
