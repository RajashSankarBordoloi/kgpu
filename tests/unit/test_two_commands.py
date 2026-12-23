"""Several kgpu commands on one run at once: `kgpu runs` or a second window while the first follows it."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from kgpu import runs
from kgpu.config import Settings
from kgpu.kaggle_client import LogLine

RUN = "20261220-000000-aaaa"


@pytest.fixture
def store(tmp_path: Path) -> runs.RunStore:
    store = runs.RunStore(tmp_path, Settings())
    store.save(
        runs.RunRecord(
            run_id=RUN, notebook="a/b", version=1, entry="train.py", args=[], gpu=True, launch="python", nproc=1,
            launch_reason="", time_limit_s=1, bundle_sha256="", bundle_files={},
        )
    )  # fmt: skip
    return store


def test_each_command_keeps_what_the_other_saved(store: runs.RunStore) -> None:
    first, second = store.find("1"), store.find("1")
    first.state, first.outputs_dir = "COMPLETE", "outputs/1-train"
    first.note("pulled")
    store.save(first)
    second.state, second.quota_after_s = "RUNNING", 5.0  # what it saw a moment earlier
    second.note("session")
    store.save(second)
    after = store.find("1")
    assert (after.state, after.outputs_dir, after.quota_after_s) == ("COMPLETE", "outputs/1-train", 5.0)
    assert [h["what"] for h in after.history] == ["pulled", "session"]
    assert second.outputs_dir == "outputs/1-train"  # the slower command knows it now, too
    second.note("later")
    store.save(second)
    assert [h["what"] for h in store.find("1").history] == ["pulled", "session", "later"]


def test_a_record_made_twice_keeps_the_first_ones_progress(store: runs.RunStore) -> None:
    """Two commands learn at the same time that a chain's job started the next run."""
    known = store.find("1")
    known.session_id = 7
    store.save(known)
    again = runs.replace(known, session_id=None)
    store.save(again)
    assert store.find("1").session_id == 7


def test_many_processes_lose_nothing(store: runs.RunStore) -> None:
    """Three that save and three that only look: Windows refuses to open a file that is just being replaced."""
    code = (
        "import sys; from pathlib import Path; from kgpu import runs; from kgpu.config import Settings\n"
        "store = runs.RunStore(Path(sys.argv[1]), Settings()); record = store.find('1')\n"
        "for i in range(40):\n"
        "    if sys.argv[2] in 'abc': record.note(sys.argv[2] + str(i)); store.save(record)\n"
        "    else: [store.find('1') for _ in range(20)]\n"
    )
    jobs = [subprocess.Popen([sys.executable, "-c", code, str(store.root), name]) for name in "abcxyz"]
    assert [job.wait(120) for job in jobs] == [0] * 6
    assert sorted(h["what"] for h in store.find("1").history) == sorted(f"{n}{i}" for n in "abc" for i in range(40))


class _Kaggle:
    def __init__(self, lines: int, meanwhile: Any = None) -> None:
        self.lines, self.meanwhile = lines, meanwhile

    def status(self, *_: Any) -> tuple[str, str]:
        return "RUNNING", ""

    def stream_logs(self, *_: Any) -> Any:
        for i in range(self.lines):
            yield LogLine(i, "stdout", f"line {i}", 1.0)
            if i == 5 and self.meanwhile:
                self.meanwhile()


def _follow(store: runs.RunStore, kaggle: Any) -> None:
    runs.follow(kaggle, store, store.find("1"), lambda _line: None, lambda _event: None)


def test_a_second_window_does_not_damage_the_log(store: runs.RunStore) -> None:
    whole = "".join(f"[stdout] line {i}\n" for i in range(30))
    seen: list[str] = []

    def second_window() -> None:
        _follow(store, _Kaggle(3))  # closed early
        seen.append(store.read_log(RUN))

    _follow(store, _Kaggle(30, second_window))
    assert store.read_log(RUN) == whole == store.log_path(RUN).read_text(encoding="utf-8")
    assert seen[0].startswith("[stdout] line 0\n")
    _follow(store, _Kaggle(3))  # looked at once more, and closed early: the whole log stays
    assert store.read_log(RUN) == whole
    assert not list(store.dir.glob("*.part"))


def test_a_run_that_is_watched_again_notes_each_event_once(store: runs.RunStore) -> None:
    class Started(_Kaggle):
        def stream_logs(self, *_: Any) -> Any:
            yield LogLine(0, "stdout", 'KGPU {"v":1,"type":"session","t":1766500000.0,"session_id":7}', 1.0)
            yield LogLine(1, "stderr", "\r 10%\r100%\n", 1.0)

    _follow(store, Started(0))
    _follow(store, Started(0))
    assert [(h["what"], h["at"]) for h in store.find("1").history] == [("session", "2025-12-23T14:26:40+00:00")]
    assert store.read_log(RUN).endswith("[stderr] \r 10%\r100%\n[stderr] \n")  # as the program wrote it


def test_what_a_killed_command_left_is_readable_and_cleaned_up_later(store: runs.RunStore) -> None:
    left = store.dir / f"{RUN}.log.x.part"
    left.write_text("[stdout] line 0\n", encoding="utf-8")
    assert store.read_log(RUN) == "[stdout] line 0\n"
    _follow(store, _Kaggle(4))
    assert left.is_file()  # it could belong to a command that still runs
    os.utime(left, (time.time() - 2 * runs.OLD_PART_S,) * 2)
    _follow(store, _Kaggle(4))
    assert not left.exists()
