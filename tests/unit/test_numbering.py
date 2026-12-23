"""Run numbers and the results folders named after them."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from kgpu import runs
from kgpu.config import Settings
from kgpu.errors import UsageError
from kgpu.numbering import KGPU_FOLDER, Numbers, folder_name

OLD, NEWER, NEWEST = "20261220-000000-aaaa", "20261221-000000-bbbb", "20261222-000000-cccc"


def _record(run_id: str, **fields: object) -> runs.RunRecord:
    base: dict[str, object] = dict(
        notebook="alice/nb", version=1, gpu=False, entry="train.py", args=[], launch="python", nproc=1,
        launch_reason="", time_limit_s=600, bundle_sha256="", bundle_files={},
    )  # fmt: skip
    return runs.RunRecord(run_id=run_id, **{**base, **fields})  # type: ignore[arg-type]


def _store(tmp_path: Path, *run_ids: str) -> runs.RunStore:
    store = runs.RunStore(tmp_path, Settings())
    for run_id in run_ids:
        store.save(_record(run_id))
    return store


def test_runs_from_before_numbers_get_them_oldest_first_and_keep_them(tmp_path: Path) -> None:
    store = _store(tmp_path, NEWER, OLD)
    before = store.record_path(OLD).read_bytes()
    assert store.numbers() == {OLD: 1, NEWER: 2}
    store.save(_record(NEWEST))
    assert _store(tmp_path).numbers() == {OLD: 1, NEWER: 2, NEWEST: 3}
    assert store.record_path(OLD).read_bytes() == before  # the record itself is not rewritten


def test_a_number_finds_its_run_and_never_the_start_of_an_id(tmp_path: Path) -> None:
    store = _store(tmp_path, OLD)
    assert store.find("1").run_id == OLD
    assert store.find(OLD).run_id == OLD and store.find("20261220").run_id == OLD
    for key in ("2", "20", "2026"):  # the id begins with these, but `kgpu stop 2` means run 2
        with pytest.raises(UsageError, match=f"no run {key} "):
            store.find(key)


def test_a_deleted_record_does_not_free_its_number(tmp_path: Path) -> None:
    store = _store(tmp_path, OLD, NEWER)
    store.numbers()
    store.record_path(NEWER).unlink()
    store.save(_record(NEWEST))
    assert store.number(NEWEST) == 3


def test_numbers_go_on_after_the_results_folders_when_the_records_are_gone(tmp_path: Path) -> None:
    (tmp_path / "outputs" / "7-train" / KGPU_FOLDER).mkdir(parents=True)
    (tmp_path / "outputs" / "2024-plots").mkdir()  # the user's own folder: not a run
    assert _store(tmp_path, OLD).number(OLD) == 8


def test_commands_that_start_at_the_same_moment_get_different_numbers(tmp_path: Path) -> None:
    code = (
        "import sys; from pathlib import Path; from kgpu.numbering import Numbers\n"
        "n = Numbers(Path(sys.argv[1]), Path(sys.argv[2]))\n"
        "for i in range(15): n.give([f'{sys.argv[3]}-{i}'])\n"
    )
    folder, outputs = tmp_path / "numbers", tmp_path / "outputs"
    jobs = [subprocess.Popen([sys.executable, "-c", code, str(folder), str(outputs), name]) for name in "abcd"]
    assert [job.wait(60) for job in jobs] == [0, 0, 0, 0]
    table = Numbers(folder, outputs).table()
    assert len(table) == 60 and sorted(table.values()) == list(range(1, 61))


def test_a_run_that_two_commands_numbered_has_one_number(tmp_path: Path) -> None:
    folder = tmp_path / "numbers"
    folder.mkdir()
    (folder / "4").write_text("same")
    (folder / "5").write_text("same")
    assert Numbers(folder, tmp_path / "outputs").table() == {"same": 4}


@pytest.mark.parametrize(
    ("program", "name"),
    [
        ("train.py", "12-train"),
        ("scripts/train.py", "12-train"),
        ("-m pkg.train", "12-train"),
        ("sweep", "12-sweep"),
        ("my script (new).py", "12-new"),
        ("été.py", "12-t"),
        ("日本.py", "12-run"),
    ],
)
def test_folder_names_are_safe_everywhere(program: str, name: str) -> None:
    assert folder_name(12, program) == name


def test_results_that_were_downloaded_before_stay_in_their_folder(tmp_path: Path) -> None:
    store = _store(tmp_path, OLD)
    record = store.find(OLD)
    assert store.results_dir(record) == tmp_path / "outputs" / "1-train"
    (tmp_path / "outputs" / OLD).mkdir(parents=True)
    assert store.results_dir(record) == tmp_path / "outputs" / OLD


def test_a_folder_elsewhere_is_not_written_to(tmp_path: Path) -> None:
    """A project that was copied: its records still name the first project's folder."""
    other = tmp_path / "first" / "outputs" / OLD
    other.mkdir(parents=True)
    store = runs.RunStore(tmp_path / "copy", Settings())
    record = _record(OLD, outputs_dir=str(other))
    store.save(record)
    assert store.results_dir(record) == tmp_path / "copy" / "outputs" / "1-train"
