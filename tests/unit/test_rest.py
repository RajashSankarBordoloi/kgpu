"""`kgpu sweep --rest` runs exactly what has no finished result, and never mixes results that do not belong together."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kgpu import cli, runs
from kgpu.config import Settings
from kgpu.rest import merged_rows
from kgpu.results import read_rows

FIRST, SECOND = "20261221-000000-aaaa", "20261221-010000-bbbb"


def sweep_toml(*names: str, extra: str = "", args: str = "") -> str:
    tables = [f'[[experiment]]\nname = "{n}"\nargs = ["--id", "{n}"{args}]\n' for n in names]
    return 'script = "train.py"\n' + extra + "".join(tables)


def log(names: str, ends: dict[str, dict[str, Any]], over: bool = True) -> str:
    events: list[dict[str, Any]] = [{"type": "phase", "name": "run", "experiments": list(names)}]
    for name, end in ends.items():
        if end.get("exit") is not None or end.get("cut"):
            events.append({"type": "start", "cmd": ["p", "train.py", "--id", name], "experiment": name})
        if "loss" in end:
            events.append({"type": "metric", "step": 1, "values": {"loss": end["loss"]}, "experiment": name})
        if not end.get("cut"):
            more = {k: v for k, v in end.items() if k in ("not_run", "time_limit")}
            events.append(
                {"type": "experiment_end", "experiment": name, "exit": end.get("exit"), "seconds": 60, **more}
            )
    if over:
        events.append({"type": "done", "exit": 1})
    return "".join("[stdout] KGPU " + json.dumps({"v": 1, "t": 1.0, **e}, separators=(",", ":")) + "\n" for e in events)


ENDS = {
    "a": {"exit": 0, "loss": 0.5},
    "b": {"exit": 1},
    "c": {"exit": 0, "time_limit": True, "loss": 0.4},  # saved and left cleanly, but it is not finished
    "d": {"exit": None, "not_run": "the time limit was reached"},
}


class Project:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root, self.store = root, runs.RunStore(root, Settings())
        self.states: dict[str, str] = {}
        self.pushed: list[runs.Prepared] = []
        (root / "train.py").write_text("print('x')\n", encoding="utf-8")
        (root / "sweep.toml").write_text(sweep_toml("a", "b", "c", "d"), encoding="utf-8")
        monkeypatch.chdir(root)
        monkeypatch.setattr(cli, "_connect", lambda rep: SimpleNamespace(username="alice"))
        monkeypatch.setattr(runs, "check_quota", lambda *a, **k: None)
        monkeypatch.setattr(runs, "stage", lambda kaggle, prepared, settings, info, on_bytes=None: prepared)
        monkeypatch.setattr(runs, "submit", self._submit)
        monkeypatch.setattr(cli, "_follow_to_end", self._follow)
        self.next_ends: dict[str, dict[str, Any]] = {}

    def _submit(self, kaggle: Any, store: Any, prepared: Any, settings: Any, parent: Any = None) -> runs.RunRecord:
        self.pushed.append(prepared)
        run_id = [FIRST, SECOND, "20261221-020000-cccc"][len(self.pushed) - 1]
        record = runs.RunRecord(
            run_id=run_id, notebook="alice/kgpu-x", version=1, entry=prepared.program, args=[], gpu=prepared.plan.gpu,
            launch="sweep", nproc=2, launch_reason="", time_limit_s=3600, bundle_sha256=prepared.bundle.sha256,
            bundle_files=prepared.bundle.file_hashes, inputs=[], rest_of=prepared.rest_of,
            experiments=prepared.config["sweep"]["experiments"],
        )  # fmt: skip
        store.save(record)
        return record

    def _follow(self, kaggle: Any, store: Any, record: Any, *rest: Any) -> tuple[int, None]:
        names = [e["name"] for e in record.experiments]
        store.log_path(record.run_id).write_text(log("".join(names), self.next_ends), encoding="utf-8")
        record.state = "ERROR"
        store.save(record)
        return 1, None

    def sweep(self, ends: dict[str, dict[str, Any]], *args: str) -> int:
        self.next_ends = ends
        return cli.main(["sweep", "--plain", *args])

    def names(self) -> list[str]:
        return [e["name"] for e in self.pushed[-1].config["sweep"]["experiments"]]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Project:
    made = Project(tmp_path, monkeypatch)
    made.sweep(ENDS)
    return made


def _table(text: str) -> list[list[str]]:
    lines = [line.split() for line in text.splitlines()]
    begin = next(i for i, line in enumerate(lines) if line[:1] == ["experiment"])
    return [line for line in lines[begin + 1 :] if len(line) > 1 and line[1] in "abcdef"]


def test_only_what_has_no_finished_result_runs(project: Project, capsys: pytest.CaptureFixture[str]) -> None:
    project.sweep({n: {"exit": 0, "loss": 0.1} for n in "bcd"}, "--rest")
    assert project.names() == ["b", "c", "d"] and project.pushed[-1].rest_of == FIRST
    out = capsys.readouterr()
    assert [tuple(row[:2]) for row in _table(out.out)] == [("✓", "a"), ("✓", "b"), ("✓", "c"), ("✓", "d")]
    assert "4 of 4 experiments worked" in out.out and "--rest" not in out.out
    pushed = len(project.pushed)
    assert project.sweep({}, "--rest") == 0 and len(project.pushed) == pushed  # nothing left: nothing pushed
    assert "nothing is left" in capsys.readouterr().err


def test_a_third_session_still_belongs_to_the_first(project: Project, capsys: pytest.CaptureFixture[str]) -> None:
    project.sweep({"b": {"exit": 0}, "c": {"exit": 1}, "d": {"exit": None, "not_run": "x"}}, "--rest")
    out = capsys.readouterr().out
    assert "2 of 4 experiments worked" in out and "kgpu sweep --rest runs only what has no result yet" in out
    project.sweep({}, "--rest")
    assert project.names() == ["c", "d"] and project.pushed[-1].rest_of == FIRST


def test_added_experiments_run_and_removed_ones_do_not(project: Project) -> None:
    (project.root / "sweep.toml").write_text(sweep_toml("a", "b", "e"), encoding="utf-8")
    project.sweep({}, "--rest")
    assert project.names() == ["b", "e"]


def _refused(project: Project, capsys: pytest.CaptureFixture[str], *args: str) -> str:
    capsys.readouterr()
    pushed = len(project.pushed)
    assert project.sweep({}, "--rest", *args) == 2
    assert len(project.pushed) == pushed
    return capsys.readouterr().err


def test_changed_code_is_refused_by_name(project: Project, capsys: pytest.CaptureFixture[str]) -> None:
    (project.root / "train.py").write_text("print('changed')\n", encoding="utf-8")
    (project.root / "notes.txt").write_text("", encoding="utf-8")
    assert "The project changed since the sweep that --rest continues: train.py." in _refused(project, capsys)


def test_a_fixed_bug_can_be_continued_on_request(project: Project, capsys: pytest.CaptureFixture[str]) -> None:
    (project.root / "train.py").write_text("print('fixed')\n", encoding="utf-8")
    assert "--allow-changes" in _refused(project, capsys)
    project.sweep({}, "--rest", "--allow-changes")
    assert project.names() == ["b", "c", "d"]
    assert "different versions of the project: train.py changed" in capsys.readouterr().err
    assert "GPU or CPU" in _refused(project, capsys, "--allow-changes", "--gpus", "0")  # it allows changed files only
    assert cli.main(["sweep", "--allow-changes", "--plain"]) == 2


def test_a_missing_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "data.csv").write_text("1", encoding="utf-8")
    project = Project(tmp_path, monkeypatch)
    project.sweep(ENDS)
    (tmp_path / "data.csv").unlink()
    assert "continues: data.csv." in _refused(project, capsys)


def test_new_notes_and_logs_do_not_stand_in_the_way(project: Project, capsys: pytest.CaptureFixture[str]) -> None:
    for name in ("notes.txt", "plot.png", "other.py"):
        (project.root / name).write_text("", encoding="utf-8")
    project.sweep({}, "--rest")
    assert project.names() == ["b", "c", "d"]
    assert "not used by the script as far as kgpu sees: notes.txt, other.py, plot.png" in capsys.readouterr().err


def test_a_new_file_the_script_uses_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The unchanged script imported an installed package; a new project file of that name now takes its place."""
    project = Project(tmp_path, monkeypatch)
    (tmp_path / "train.py").write_text("import helper\n", encoding="utf-8")
    project.sweep(ENDS)
    (tmp_path / "helper.py").write_text("x = 1\n", encoding="utf-8")
    assert "continues: helper.py." in _refused(project, capsys)


def test_the_sweep_file_itself_may_change(project: Project) -> None:
    ranked = '[result]\nname = "loss"\nbest = "min"\n'
    (project.root / "sweep.toml").write_text(sweep_toml("a", "b", "c", "d", extra=ranked), encoding="utf-8")
    project.sweep({}, "--rest")
    assert project.names() == ["b", "c", "d"]


def test_changed_arguments_are_refused(project: Project, capsys: pytest.CaptureFixture[str]) -> None:
    (project.root / "sweep.toml").write_text(sweep_toml("a", "b", args=', "--more"'), encoding="utf-8")
    text = _refused(project, capsys)
    assert "The arguments of a, b are not the same" in text and "new name" in text


def test_cpu_and_gpu_sessions_are_not_mixed(project: Project, capsys: pytest.CaptureFixture[str]) -> None:
    assert "GPU or CPU" in _refused(project, capsys, "--gpus", "0")


def test_other_data_is_refused(
    project: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def stage(kaggle: Any, prepared: Any, settings: Any, info: Any) -> Any:
        return replace(prepared, config={**prepared.config, "inputs": [{"kind": "local", "sha256": "new"}]})

    monkeypatch.setattr(runs, "stage", stage)
    assert "The data (--data) is not the same" in _refused(project, capsys)


def test_a_sweep_still_going_on_is_refused(
    project: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    record = project.store.find(FIRST)
    record.state = "RUNNING"
    project.store.record_path(FIRST).unlink()  # saving alone cannot make an ended run go on
    project.store.save(record)
    monkeypatch.setattr(runs, "refresh_state", lambda kaggle, store, r: r)
    assert "is still going on (RUNNING)" in _refused(project, capsys)


def test_without_a_usable_sweep_it_says_so(project: Project, capsys: pytest.CaptureFixture[str]) -> None:
    record = project.store.find(FIRST)
    record.experiments = None
    project.store.save(record)
    assert "older than 0.6.0" in _refused(project, capsys)
    project.store.record_path(FIRST).unlink()
    assert "no sweep to continue" in _refused(project, capsys)


def test_a_try_that_never_ran_does_not_hide_an_earlier_one(project: Project) -> None:
    project.sweep({n: {"exit": None, "not_run": "the time limit was reached"} for n in "bcd"}, "--rest")
    rows = {r.name: r for r in merged_rows(project.store, project.store.all(), None)}
    assert (rows["c"].ended, rows["c"].newest) == ("time limit", {"loss": 0.4}) and rows["b"].ended == "exit 1"


def test_a_sweep_cancelled_in_the_queue_leaves_everything_to_run(project: Project) -> None:
    project.store.log_path(FIRST).write_text("", encoding="utf-8")
    record = project.store.find(FIRST)
    record.state = "CANCEL_ACKNOWLEDGED"
    rows = merged_rows(project.store, [record], None)
    assert [(r.name, r.ended, r.args) for r in rows][:2] == [("a", "not run", "--id a"), ("b", "not run", "--id b")]
    assert len(rows) == 4


def test_one_cut_off_with_its_session_is_not_still_running(project: Project) -> None:
    cut = log("abcd", {"a": {"exit": 0}, "b": {"cut": True, "loss": 1.0}}, over=False)
    project.store.log_path(FIRST).write_text(cut, encoding="utf-8")
    record = project.store.find(FIRST)
    record.state = "CANCEL_ACKNOWLEDGED"
    ended = [r.ended for r in merged_rows(project.store, [record], None)]
    assert ended == ["done", "cut off when the session ended", "not run", "not run"]
    assert merged_rows(project.store, [record], None)[3].args == "--id d"


def test_stopped_by_the_time_limit_is_not_done() -> None:
    (row,) = [r for r in read_rows(log("c", {"c": ENDS["c"]}), "r", []) if r.name == "c"]
    assert row.ended == "time limit" and not row.ok
