"""The results table: what it reads from a log, what counts as best, and what it never claims."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from kgpu.errors import UsageError
from kgpu.results import ResultSpec, Row, as_csv, differing, hint, ranked, read_rows, settings, short_table, table
from kgpu.sweep import read_sweep_file

LOW, HIGH = ResultSpec("loss", "min"), ResultSpec("acc", "max")


def ev(kind: str, **data: Any) -> str:
    return "[stdout] KGPU " + json.dumps({"v": 1, "type": kind, "t": 1.0, **data})


def metric(name: str, step: int | None, **values: float) -> str:
    return ev("metric", step=step, values=values, experiment=name)


def log(*lines: str, names: tuple[str, ...] = ("a", "b", "c"), end: bool = True) -> str:
    starts = [ev("start", cmd=["python", "/x/train.py", "--id", n], experiment=n) for n in names]
    ends = [ev("experiment_end", experiment=n, exit=0, seconds=90, waiting=0) for n in names] if end else []
    return "\n".join([ev("phase", name="run", experiments=list(names)), *starts, *lines, *ends, ev("done", exit=0)])


def rows(text: str, spec: ResultSpec | None = None) -> list[Row]:
    return ranked(read_rows(text, "r1", [], spec), spec)


def test_the_best_value_counts_not_the_last() -> None:
    text = log(metric("a", 1, loss=3), metric("a", 2, loss=1), metric("a", 3, loss=2), metric("b", 1, loss=1.5))
    a, b, c = rows(text, LOW)
    assert (a.name, a.best, a.best_step, a.last) == ("a", 1, 2, 2)
    assert (b.name, b.best) == ("b", 1.5)
    assert (c.name, c.best, c.last) == ("c", None, None)  # nothing logged: last, and no made-up number


def test_higher_can_be_better() -> None:
    text = log(metric("a", 1, acc=0.5), metric("b", 1, acc=0.9), metric("c", 1, acc=-1))
    assert [r.name for r in rows(text, HIGH)] == ["b", "a", "c"]


def test_without_a_result_nothing_is_ranked() -> None:
    text = log(metric("c", 1, loss=0.1), metric("a", 1, loss=9, acc=0.5), metric("a", 2, loss=8))
    found = rows(text)
    assert [r.name for r in found] == ["a", "b", "c"]
    head, cells = table(found, None)
    assert head == ["experiment", "last loss", "last acc", "time", "ended", "args"]
    assert cells[0] == ["a", "8", "0.5", "2 min", "done", "--id a"]
    assert short_table(found, None)[0] == ["experiment", "loss", "acc"]
    assert "[result]" in (hint(found, None) or "")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_diverged_experiment_never_wins(bad: float) -> None:
    text = log(metric("a", 1, loss=bad), metric("b", 1, loss=5), metric("c", 1, loss=4), metric("c", 2, loss=bad))
    found = rows(text, LOW)
    assert [r.name for r in found] == ["c", "b", "a"] and found[0].best == 4 and found[2].best is None


def test_equal_results_keep_the_sweeps_order_and_the_first_step() -> None:
    text = log(metric("b", 1, loss=1), metric("a", 1, loss=1), metric("a", 2, loss=1))
    found = rows(text, LOW)
    assert [r.name for r in found] == ["a", "b", "c"] and found[0].best_step == 1


NANO = re.compile(r"step (?P<step>\d+): .*val loss (?P<value>[\d.]+)")


def test_reads_printed_lines_with_a_pattern() -> None:
    lines = ["[stdout] [a] step 0: train loss 4.2874, val loss 4.2823",
             "[stdout] [b] step 0: train loss 4.1, val loss 4.0",
             "[stdout] [a] iter 10: loss 0.0001, time 85ms", "[stdout] [a] step 250: train loss 1.0, val loss 1.4549",
             "[stdout] [a] step 500: train loss 0.5, val loss 1.6"]  # fmt: skip
    a, b, c = rows(log(*lines), ResultSpec("val loss", "min", NANO))
    assert (a.name, a.best, a.best_step, a.last) == ("a", 1.4549, "250", 1.6)
    assert (b.name, b.best, c.best) == ("b", 4.0, None)


def test_a_pattern_is_only_applied_to_the_experiments_own_lines() -> None:
    lines = ["[stdout] val loss 0.1", "[stdout] [zzz] val loss 0.2", "[stderr] [a] val loss 0.7", "[a] val loss 0.6"]
    a, *others = rows(log(*lines), ResultSpec("x", "min", re.compile(r"val loss ([\d.]+)")))
    assert (a.name, a.best) == ("a", 0.6) and all(r.best is None for r in others)


def test_a_match_that_is_no_number_is_skipped() -> None:
    spec = ResultSpec("x", "min", re.compile(r"loss (\S+)"))
    assert rows(log("[stdout] [a] loss oops", "[stdout] [a] loss 2e-3", "[stdout] [a] loss 1,5"), spec)[0].best == 0.002


def test_failed_and_missing_experiments_are_named() -> None:
    text = "\n".join([ev("phase", name="run", experiments=["a", "b", "c"]), ev("start", cmd=["p", "t"], experiment="a"),
                      metric("a", 1, loss=1), ev("experiment_end", experiment="a", exit=1, seconds=5),
                      ev("experiment_end", experiment="b", exit=None, seconds=0,
                         not_run="too little time left (58 s; the shortest experiment took 1 min 2 s)"),
                      ev("done", exit=1)])  # fmt: skip
    assert [(r.name, r.ended) for r in rows(text, LOW)] == [
        ("a", "exit 1"), ("b", "not run: too little time left (58 s; the shortest experiment took 1 min 2 s)"),
        ("c", "not run"),
    ]  # fmt: skip
    shown = as_csv(rows(text, LOW), LOW)
    assert "not run: too little time left" in shown and "shortest" not in shown  # said in full when it happened
    started = text.split("\n")[:3]
    assert rows("\n".join(started), LOW)[0].ended == "still running"


def test_a_sweep_made_with_an_older_kgpu_can_be_read() -> None:
    """0.5.0 named no experiments up front, reported no ends, and printed logged values behind the label."""
    text = "\n".join([ev("start", cmd=["p", "t", "--lr", "1"], experiment="a"),
                      ev("start", cmd=["p", "t"], experiment="b"),
                      '[stdout] [a] KGPU {"v":1,"type":"metric","t":1.0,"step":3,"values":{"loss":0.5}}',
                      ev("done", exit=0, seconds=9)])  # fmt: skip
    a, b = rows(text, LOW)
    assert (a.name, a.best, a.best_step, a.ended, a.args) == ("a", 0.5, 3, "done", "--lr 1") and b.best is None


def test_normal_runs_can_be_compared_too() -> None:
    def one(value: float) -> str:
        return "\n".join([ev("start", cmd=["p", "t"]), ev("metric", step=1, values={"loss": value}),
                          ev("done", exit=0, seconds=60)])  # fmt: skip

    both = [*read_rows(one(2.0), "r1", ["--lr", "1"], LOW), *read_rows(one(1.0), "r2", ["--lr", "2"], LOW)]
    found = ranked(both, LOW)
    assert [(r.run, r.best, r.args, r.ended) for r in found] == [
        ("r2", 1.0, "--lr 2", "done"),
        ("r1", 2.0, "--lr 1", "done"),
    ]
    assert "run" in table(found, LOW)[0]


def test_the_table_and_the_csv_agree() -> None:
    text = log(metric("a", 10, loss=0.123456), metric("b", 0, loss=0.1), names=("a", "b"))
    found = rows(text, LOW)
    head, cells = short_table(found, LOW)
    assert (head, cells) == (["experiment", "best loss", "at step"], [["b", "0.1", "0"], ["a", "0.12346", "10"]])
    assert as_csv(found, LOW).splitlines()[1] == "b,0.1,0,0.1,2 min,done,--id b,b"


@pytest.mark.parametrize(
    ("argv", "named", "unnamed"),
    [
        (
            ["--lr", "1e-3", "--batch-size=64", "model.depth=4"],
            {"lr": "1e-3", "batch-size": "64", "model.depth": "4"},
            "",
        ),
        (["--amp", "--shift", "-0.5", "-e", "3"], {"amp": "yes", "shift": "-0.5", "e": "3"}, ""),
        (["--betas", "0.9", "0.99", "--tag", "a", "--tag", "b"], {"betas": "0.9 0.99", "tag": "a b"}, ""),
        (
            ["config/small.py", "--prompt", "two words", "--note="],
            {"prompt": "two words", "note": "yes"},
            "config/small.py",
        ),
        (["--filter", "lr=3", "-"], {"filter": "lr=3 -"}, ""),
        ([], {}, ""),
    ],
)
def test_settings_are_read_from_the_arguments_as_typed(argv: list[str], named: dict[str, str], unnamed: str) -> None:
    assert settings(argv) == (named, unnamed)


def test_only_what_differs_counts() -> None:
    a, b = Row("a", argv=["c.py", "--lr", "1", "--epochs", "3"]), Row("b", argv=["c.py", "--epochs", "3", "--amp"])
    assert differing([a, b]) == (["lr", "amp"], [["1", "-"], ["-", "yes"]])
    assert differing([a]) == ([], [[]])
    b.argv[0] = "d.py"
    assert differing([a, b]) == (["lr", "amp", "arguments"], [["1", "-", "c.py"], ["-", "yes", "d.py"]])


def test_a_setting_named_like_a_column_stays_apart_in_the_csv() -> None:
    found = [Row("a", argv=["--time", "1"]), Row("b", argv=["--time", "2"])]
    assert as_csv(found, None).splitlines()[:2] == ["experiment,time,ended,args,--time", "a,-,still running,--time 1,1"]


def test_says_when_the_result_was_not_found() -> None:
    text = log(metric("a", 1, train_loss=1))
    assert "no value called 'loss' was logged (logged: train_loss)" in (hint(rows(text, LOW), LOW) or "")
    spec = ResultSpec("x", "min", re.compile("(nope)"))
    assert "no printed line matches" in (hint(rows(text, spec), spec) or "")
    assert hint(rows(log(metric("a", 1, loss=1)), LOW), LOW) is None


GOOD = 'script = "t.py"\n[[experiment]]\nname = "a"\n[[experiment]]\nname = "b"\n'


def _read(tmp_path: Path, result: str) -> ResultSpec | None:
    (tmp_path / "sweep.toml").write_text(GOOD + "[result]\n" + result, encoding="utf-8")
    return read_sweep_file(tmp_path / "sweep.toml").result


def test_result_table_is_read(tmp_path: Path) -> None:
    assert _read(tmp_path, 'name = "loss"\nbest = "min"') == LOW
    spec = _read(tmp_path, 'name = "v"\nbest = "max"\npattern = \'step (?P<step>\\d+) acc (?P<value>\\S+)\'')
    assert spec is not None and spec.pattern is not None and spec.pattern.groups == 2


@pytest.mark.parametrize(
    ("result", "said"),
    [
        ('name = "loss"', "min"), ('name = "loss"\nbest = "lowest"', "lowest"), ('best = "min"', "needs a name"),
        ('name = "loss"\nbest = "min"\ngoal = 1', "goal"),
        ("name = \"l\"\nbest = \"min\"\npattern = '('", "not a valid"),
        ("name = \"l\"\nbest = \"min\"\npattern = 'loss'", "one pair of brackets"),
        ("name = \"l\"\nbest = \"min\"\npattern = '(a)(b)'", "one pair of brackets"),
        ("name = \"l\"\nbest = \"min\"\npattern = '(?P<step>a)'", "one pair of brackets"),
        ('name = "l"\nbest = "min"\npattern = 5', "one pair of brackets"),
    ],
)  # fmt: skip
def test_a_wrong_result_table_is_explained(tmp_path: Path, result: str, said: str) -> None:
    with pytest.raises(UsageError, match=re.escape(said)):
        _read(tmp_path, result)


def test_values_behind_a_progress_line_are_read() -> None:
    """Also from the logs of older versions, whose sweeps left the event behind the experiment's output."""
    old = '[stdout] [a] step 1\rKGPU {"v":1,"type":"metric","t":1.0,"step":1,"values":{"loss":0.5}}'
    found = rows(log(old, names=("a", "b")), LOW)
    assert [(r.name, r.best) for r in found] == [("a", 0.5), ("b", None)]
    single = 'loss 0.4\rloss 0.3KGPU {"v":1,"type":"done","t":1.0,"exit":0,"seconds":9}'
    row = read_rows("[stdout] " + single, "r1", [], ResultSpec("loss", "min", re.compile("^loss ([0-9.]+)")))[0]
    assert row.best == 0.3 and row.ok
