import hashlib
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from kgpu import runs
from kgpu.config import Settings
from kgpu.job import bootstrap
from kgpu.kaggle_client import KernelRef

FILES = {
    "kgpu_manifest.json": b"{}",
    "metrics.jsonl": b"",
    "model.pt": b"weights",
    "checkpoints/ckpt-000000010.pt": b"c10",
    "samples/a.png": b"png",
    "train.py": b"print(1)",  # the job's copy of the project file: skipped when unchanged
}


def test_wanted_patterns() -> None:
    names = list(FILES)
    keep = [n for n in names if runs.wanted(n, ("*.pt",), ())]
    assert keep == ["kgpu_manifest.json", "metrics.jsonl", "model.pt", "checkpoints/ckpt-000000010.pt"]
    keep = [n for n in names if runs.wanted(n, ("checkpoints/*",), ())]
    assert keep == ["kgpu_manifest.json", "metrics.jsonl", "checkpoints/ckpt-000000010.pt"]
    keep = [n for n in names if runs.wanted(n, (), ("*.png", "checkpoints/*", "*.jsonl"))]
    assert keep == ["kgpu_manifest.json", "metrics.jsonl", "model.pt", "train.py"]  # kgpu's own files stay


def test_pythons_cache_is_left_out(tmp_path: Path) -> None:
    _store, record, _settings = _setup(tmp_path)
    assert runs._keep(record, tmp_path, "experiments/a/__pycache__/model.cpython-313.pyc", io.BytesIO(b"x")) is False
    assert not (tmp_path / "experiments").exists()


def test_unsafe_names_are_refused() -> None:
    assert runs._safe("a/b.txt")
    assert not any(runs._safe(n) for n in ("../x", "/etc/x", "a/../../x", "a\\..\\x", ""))


class FakeKaggle:
    def __init__(self) -> None:
        self.fetched: list[str] = []
        self.zips = 0

    def list_output_urls(self, ref: KernelRef, version: int) -> list[tuple[str, str]]:
        return [(name, f"https://x/kf/77/{name}") for name in FILES]

    def download_url(self, url: str, dest: Path) -> None:
        name = url.split("/kf/77/", 1)[1]
        self.fetched.append(name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(FILES[name])

    def download_outputs_zip(self, session_id: int, dest: Path) -> Path:
        self.zips += 1
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name, data in FILES.items():
                zf.writestr(name, data)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(buf.getvalue())
        return dest


def _setup(tmp_path: Path, **settings: object) -> tuple[runs.RunStore, runs.RunRecord, Settings]:
    s = Settings(**settings)  # type: ignore[arg-type]
    store = runs.RunStore(tmp_path, s)
    record = runs.RunRecord(
        run_id="r1",
        notebook="alice/nb",
        version=1,
        gpu=False,
        entry="train.py",
        args=[],
        launch="python",
        nproc=1,
        launch_reason="",
        time_limit_s=600,
        bundle_sha256="",
        session_id=77,
        bundle_files={"train.py": hashlib.sha256(b"print(1)").hexdigest()},
        output_files=6,
        output_bytes=24,
    )
    return store, record, s


def test_pull_selection_goes_file_by_file(tmp_path: Path) -> None:
    store, record, settings = _setup(tmp_path, pull=("*.pt",), exclude=("checkpoints/*",))
    kaggle, said = FakeKaggle(), []
    dest, written, skipped = runs.pull(kaggle, store, record, tmp_path, settings, said.append)  # type: ignore[arg-type, misc]
    assert kaggle.zips == 0 and sorted(kaggle.fetched) == ["kgpu_manifest.json", "metrics.jsonl", "model.pt"]
    assert (dest / "model.pt").read_bytes() == b"weights" and written == 3 and skipped == 0
    assert said[0] == "downloading 6 files, 0.0 MB" and "3 of 6" in said[1]
    assert not (store.dir / "r1.files").exists()  # staging cleaned up
    assert dest == tmp_path / "outputs" / "1-train"
    assert (dest / "_kgpu" / "kgpu_manifest.json").is_file()  # kgpu's own files stay apart from the results
    assert not (dest / "kgpu_manifest.json").exists() and (dest / "metrics.jsonl").is_file()


def test_pull_big_selection_uses_the_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runs, "PER_FILE_MAX", 2)
    store, record, settings = _setup(tmp_path, exclude=("*.png",))
    kaggle = FakeKaggle()
    dest, written, skipped = runs.pull(kaggle, store, record, tmp_path, settings)  # type: ignore[arg-type, misc]
    assert kaggle.zips == 1 and kaggle.fetched == []
    assert not (dest / "samples").exists() and (dest / "checkpoints/ckpt-000000010.pt").is_file()
    assert (written, skipped) == (4, 1)


def test_pull_everything_is_one_zip(tmp_path: Path) -> None:
    store, record, settings = _setup(tmp_path)
    kaggle = FakeKaggle()
    _dest, written, skipped = runs.pull(kaggle, store, record, tmp_path, settings)  # type: ignore[arg-type, misc]
    assert kaggle.zips == 1 and (written, skipped) == (5, 1)


def test_output_sizes(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.bin").write_bytes(b"12345")
    (tmp_path / "sub" / "b.txt").write_bytes(b"xy")
    assert bootstrap.output_sizes(str(tmp_path)) == {"a.bin": 5, "sub/b.txt": 2}


def test_clean_scope_is_this_projects_notebook_and_uploads(tmp_path: Path) -> None:
    import json

    from kgpu.kaggle_client import OwnItem

    class Account:
        username = "alice"

        def own_notebooks(self, prefix: str) -> list[OwnItem]:
            return [OwnItem("notebook", f"alice/{s}", "", None) for s in ("kgpu-proj", "kgpu-proj-two", "kgpu-x")]

        def own_datasets(self, prefix: str) -> list[OwnItem]:
            return [OwnItem("dataset", f"alice/{s}", "", 1) for s in ("kgpu-proj-data", "kgpu-proj-two-data")]

    root = tmp_path / "proj"
    (root / ".kgpu").mkdir(parents=True)
    (root / ".kgpu" / runs.INPUTS_CACHE).write_text(json.dumps({"datasets": {"alice/kgpu-proj-data": {}}}))
    mine = runs.leftovers(Account(), root, Settings(), everything=False)  # type: ignore[arg-type]
    assert [i.ref for i in mine] == ["alice/kgpu-proj", "alice/kgpu-proj-data"]  # not kgpu-proj-two's
    assert len(runs.leftovers(Account(), root, Settings(), everything=True)) == 5  # type: ignore[arg-type]


def test_confirm_refuses_without_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from kgpu import cli
    from kgpu.errors import UsageError

    class FakeTty(io.StringIO):
        def isatty(self) -> bool:
            return True  # what a redirected NUL stdin claims on Windows

    monkeypatch.setattr(sys, "stdin", FakeTty(""))
    with pytest.raises(UsageError, match="without confirmation") as refused:
        cli._confirm("Delete?", "delete")
    assert "--yes" in (refused.value.hint or "")
    monkeypatch.setattr(sys, "stdin", FakeTty("y\n"))
    assert cli._confirm("Delete?", "delete")


def test_following_waits_while_queued_and_reports_now_and_then() -> None:
    from kgpu import runs

    states = iter(["QUEUED"] * 12 + ["RUNNING"])
    now = [0.0]

    class FakeKaggle:
        def status(self, ref: object, version: int) -> tuple[str, str]:
            return next(states), ""

    def sleep(s: float) -> None:
        now[0] += s

    record = SimpleNamespace(ref=None, version=1, history=[])
    notices: list[float] = []
    runs.wait_while_queued(FakeKaggle(), record, notices.append, poll_s=15, clock=lambda: now[0], sleep=sleep)  # type: ignore[arg-type]
    assert notices == [30.0, 150.0]  # first after 30 s (a normal start says nothing), then every 2 min
    assert now[0] == 12 * 15  # returned as soon as the run left the queue


def test_queue_time_counts_from_the_push() -> None:
    from datetime import UTC, datetime, timedelta

    from kgpu import runs

    states = iter(["QUEUED", "RUNNING"])

    class FakeKaggle:
        def status(self, ref: object, version: int) -> tuple[str, str]:
            return next(states), ""

    pushed = (datetime.now(UTC) - timedelta(minutes=40)).isoformat(timespec="seconds")
    record = SimpleNamespace(ref=None, version=1, history=[{"at": pushed, "what": "pushed"}])
    notices: list[float] = []
    runs.wait_while_queued(FakeKaggle(), record, notices.append, clock=lambda: 0.0, sleep=lambda _s: None)  # type: ignore[arg-type]
    assert len(notices) == 1 and 39 * 60 <= notices[0] <= 41 * 60  # re-attached after 40 min: says 40, not 0


def _sweep_record(tmp_path: Path) -> runs.RunRecord:
    _store, record, _s = _setup(tmp_path)
    record.launch = "sweep"
    return record


def test_sweep_copy_of_an_unchanged_project_file_is_skipped(tmp_path: Path) -> None:
    record = _sweep_record(tmp_path)
    dest = tmp_path / "out"
    assert runs._keep(record, dest, "experiments/a/train.py", io.BytesIO(b"print(1)")) is False
    assert not (dest / "experiments").exists()


def test_sweep_copy_of_a_changed_project_file_is_kept(tmp_path: Path) -> None:
    record = _sweep_record(tmp_path)
    dest = tmp_path / "out"
    assert runs._keep(record, dest, "experiments/a/train.py", io.BytesIO(b"print(2)")) is True
    assert (dest / "experiments" / "a" / "train.py").read_bytes() == b"print(2)"


def test_sweep_experiment_output_keeps_its_folder(tmp_path: Path) -> None:
    record = _sweep_record(tmp_path)
    dest = tmp_path / "out"
    assert runs._keep(record, dest, "experiments/b/metrics.jsonl", io.BytesIO(b"{}")) is True
    assert (dest / "experiments" / "b" / "metrics.jsonl").read_bytes() == b"{}"


def test_normal_run_does_not_map_nested_names_to_project_files(tmp_path: Path) -> None:
    _store, record, _s = _setup(tmp_path)  # launch "python"
    assert runs._keep(record, tmp_path / "out", "experiments/a/train.py", io.BytesIO(b"print(1)")) is True


def test_pull_patterns_apply_inside_experiment_folders() -> None:
    assert runs.wanted("experiments/a/model.pt", ("*.pt",), ())
    assert not runs.wanted("experiments/a/log.txt", ("*.pt",), ())
