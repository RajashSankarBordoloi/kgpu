"""What a run says when it starts, ends or is left alone: the cost, the results and the next step, and never more
than is known."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from test_overview import CRASH, IDS, METRICS, _add, _event, _text

from kgpu import overview, runs, screens, style
from kgpu.config import Settings
from kgpu.launch import LaunchPlan
from kgpu.results import ResultSpec, Row

DDP = LaunchPlan(True, "torchrun", 2, "torchrun on both GPUs: the code calls init_process_group")


@pytest.fixture
def store(tmp_path: Path) -> runs.RunStore:
    return runs.RunStore(tmp_path, Settings())


def _end(store: runs.RunStore, log: str = "", files: dict[str, int] | None = None, **fields: Any) -> str:
    record = _add(store, IDS[0], log, **fields)
    if files is not None:
        folder = store.results_dir(record)
        for name, size in {**files, "_kgpu/kgpu.log": 9}.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(b"0" * size)
        record.outputs_dir = str(folder)
    return _text(screens.end(store, record, style.SYMBOLS, 80))


def test_the_start_says_what_where_and_the_most_it_can_cost(store: runs.RunStore) -> None:
    record = _add(store, IDS[0], args=["--lr", "1e-3"], time_limit_s=43200, quota_left_s=91656.0)
    text = _text(
        screens.start(record, 12, DDP, "", "9 files, 2 KB, privately", "requirements.txt", "outputs/12-train/", 80, 600)
    )
    assert text.splitlines()[1:] == [
        "Run 12   train.py --lr 1e-3",
        "  GPUs      both: the code calls init_process_group",
        "  Cost      at most 12 h of your 25.5 GPU hours left",
        "  Time      12 h at most; your script is asked to stop after 11 h 49 min",
        "  Sends     9 files, 2 KB, privately",
        "  Installs  requirements.txt",
        "  Results   outputs/12-train/ when it ends",
        "  Online    https://www.kaggle.com/code/alice/nb",
    ]
    free = _add(store, IDS[1], gpu=False, smoke=True, time_limit_s=300)
    text = _text(screens.start(free, 13, LaunchPlan(False, "python", 1, ""), "", "", "", "outputs/13-train/", 80))
    assert "free test" in text and "free, at most 5 min" in text and "without a GPU" in text
    chain = _add(store, IDS[2], chain_total=3, time_limit_s=43200, quota_left_s=None)
    assert screens.limit(chain) == "at most 3 runs of 12 h"  # the hours left are not known: not claimed


@pytest.mark.parametrize(
    ("limit", "margin", "fields", "said"),
    [
        (7200, 600, {}, "2 h at most; your script is asked to stop after 1 h 49 min"),  # 109 min 30 s
        (3000, 500, {}, "50 min at most; your script is asked to stop after 41 min 10 s"),
        (300, 50, {"smoke": True}, "5 min at most; your script is asked to stop after 3 min 40 s"),
        (
            7200,
            600,
            {"launch": "sweep"},
            "2 h at most; experiments are asked to stop after 1 h 49 min",
        ),
        (7200, 600, {"chain_total": 3}, "2 h at most each; your script is asked to stop after 1 h 49 min"),
        (60, 45, {}, ""),  # nothing true to say
    ],
)
def test_the_start_says_how_long_the_program_really_has(
    store: runs.RunStore, limit: int, margin: int, fields: dict[str, Any], said: str
) -> None:
    assert screens.time_to_work(_add(store, IDS[0], time_limit_s=limit, **fields), margin) == said


def test_success_shows_cost_values_and_the_biggest_files(store: runs.RunStore) -> None:
    files = {"model.pt": 26_000_000, "metrics.jsonl": 4000, "a.txt": 1, "b.txt": 2, "sub/c.txt": 3}
    text = _end(store, METRICS, files)
    assert "✓ Run 1 finished in 3 min 20 s · 0.06 GPU hours" in text
    assert "loss 0.5432   acc 0.9   lr 0.1  (step 1)\n" in text and "outputs/1-train/" in text
    assert "model.pt       26 MB" in text and "and 1 more file" in text
    assert "_kgpu" not in text and "Next" not in text and "Full log" not in text


def _listed(store: runs.RunStore, files: dict[str, int]) -> list[str]:
    """What the end of the run lists below the folder with the results."""
    lines = _end(store, "", files).splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("  Results"))
    return [" ".join(line.split()) for line in lines[first + 1 :] if line.strip()]


def test_the_result_is_not_hidden_behind_hundreds_of_pictures(store: runs.RunStore) -> None:
    """The first run on a lent GPU: 277 files, and of the 4 it named none was measured.json."""
    pictures = {f"games/g{i % 9}/{i:03}.jpg": 5000 + i for i in range(270)}
    files = {**pictures, "measured.json": 800, "metrics.jsonl": 130, "logs/a.txt": 10, "logs/b.txt": 20}
    assert _listed(store, files) == [
        "measured.json 800 bytes",
        "metrics.jsonl 130 bytes",
        "games/ 270 files, 1 MB",
        "logs/ 2 files, 30 bytes",
    ]


@pytest.mark.parametrize(
    ("files", "listed"),
    [
        # Everything in one folder: that says nothing, its files do.
        ({"out/ckpt.pt": 5000, "out/log.txt": 3}, ["out/ckpt.pt 5 KB", "out/log.txt 3 bytes"]),
        (
            {"a/b/x.bin": 9, "a/b/c/1": 1, "a/b/c/2": 1, "a/b/cd/1": 4, "a/b/cd/2": 4},
            ["a/b/x.bin 9 bytes", "a/b/cd/ 2 files, 8 bytes", "a/b/c/ 2 files, 2 bytes"],
        ),
        # A folder with one file is shorter as that file, with the name that counts.
        ({"best/model.pt": 5000, "metrics.jsonl": 40}, ["best/model.pt 5 KB", "metrics.jsonl 40 bytes"]),
        ({"deep/er/model.pt": 7}, ["deep/er/model.pt 7 bytes"]),
        # Many small files next to the program do not hide the folder with the models.
        (
            {**{f"{i}.csv": 100 - i for i in range(9)}, "ckpt/1.pt": 4000, "ckpt/2.pt": 5000},
            [*(f"{i}.csv {100 - i} bytes" for i in range(4)), "ckpt/ 2 files, 9 KB", "and 5 more files"],
        ),
        # More folders than there is room for: the biggest, and the rest is counted, not dropped.
        (
            {f"{name}/{i}": size for size, name in enumerate("abcde", 1) for i in range(2)},
            ["e/ 2 files, 10 bytes", "d/ 2 files, 8 bytes", "c/ 2 files, 6 bytes", "and 4 more files"],
        ),
        ({**{f"{i}.csv": 9 for i in range(5)}}, [*(f"{i}.csv 9 bytes" for i in range(4)), "and 1 more file"]),
    ],
)
def test_results_are_listed_files_first_then_folders(
    store: runs.RunStore, files: dict[str, int], listed: list[str]
) -> None:
    assert _listed(store, files) == listed


@pytest.mark.parametrize(
    ("logged", "said"),
    [
        # One value per item: the last one is not the result, and the step says so.
        (
            [{"step": 12, "total_steps": 13, "score": 0.14}, {"step": 13, "total_steps": 13, "score": 0.0}],
            "score 0  (step 13 of 13)",
        ),
        ([{"loss": 0.5}], "loss 0.5"),  # no step was given: none is made up
        ([{"step": 0, "loss": 0.5}], "loss 0.5  (step 0)"),
        # Not the same step: each value with its own.
        (
            [{"step": 90, "v": 0.7, "lr": 0.1}, {"step": 100, "loss": 0.5}],
            "v 0.7  (step 90)   loss 0.5  (step 100)   lr 0.1  (step 90)",
        ),
        ([{"step": 5, "total_steps": 9, "a": 1.0}, {"a": 2.0}], "a 2"),  # the newer value came without a step
    ],
)
def test_the_last_values_say_from_which_step_they_are(
    store: runs.RunStore, logged: list[dict[str, Any]], said: str
) -> None:
    given = ("step", "total_steps")
    log = "".join(
        _event("metric", **{k: d[k] for k in given if k in d}, values={k: v for k, v in d.items() if k not in given})
        for d in logged
    )
    (line,) = [line for line in _end(store, log).splitlines() if "Last values" in line]
    assert line.split("Last values", 1)[1].strip() == said
    details = _text(overview.details(store, store.all()[0], style.SYMBOLS, datetime.now(UTC)))
    (line,) = [line for line in details.splitlines() if line.startswith("  Values")]
    assert line.split("Values", 1)[1].strip() == said


def test_a_failure_ends_with_its_cause_and_the_next_step(store: runs.RunStore) -> None:
    text = _end(store, METRICS + CRASH, {"model.pt": 5, "a.txt": 1}, state="ERROR", exit_code=1)
    assert "✗ Run 1 failed after 3 min 20 s" in text
    assert "  KeyError: 'x'\n  train.py, line 3\n    x\n" in text
    assert "fix it, then run the same command again" in text and "kgpu logs 1" in text
    assert "Last values" not in text
    assert "outputs/1-train/" in text and "model.pt" not in text  # the files would push the cause away from the end
    last = [line for line in text.splitlines() if line.strip()][-6:]
    assert "KeyError" in last[0] and "Next" in text.splitlines()[-2]  # all of it in one glance


def test_a_known_error_gets_its_fix(store: runs.RunStore) -> None:
    crash = CRASH.replace("KeyError: 'x'", "ImportError: Found an incompatible version of torchao")
    assert "torchao>=0.16" in _end(store, crash, state="ERROR", exit_code=1)


def test_when_the_cause_is_not_known_the_last_lines_are_shown(store: runs.RunStore) -> None:
    log = "".join(f"[stdout] loading shard {i}\n" for i in range(9))
    text = _end(store, log, state="ERROR", exit_code=-9)
    assert "Run 1 was killed" in text and "Often this means" in text and "RAM" in text
    assert "loading shard 8" in text and "loading shard 4" not in text and "fix it" not in text


def test_an_exit_code_of_the_scripts_own_is_not_called_a_failure(store: runs.RunStore) -> None:
    log = METRICS + "".join(f"[stdout] NOT STARTED {i}\n" for i in range(9))
    text = _end(store, log, {"model.pt": 5}, state="ERROR", exit_code=10)
    assert "! Run 1 ended with exit code 10 after 3 min 20 s" in text
    assert "What 10 means is up to your program" in text and "no Python error" in text
    assert "NOT STARTED 8" in text and "NOT STARTED 4" not in text  # its last words may say what it means
    assert "model.pt" in text and "loss 0.5432" in text and "kgpu logs 1" in text
    for wrong in ("failed", "time limit", "--time", "--chain", "fix it"):
        assert wrong not in text, text


def test_an_exit_code_that_comes_with_failed_programs_is_a_failure(store: runs.RunStore) -> None:
    started = {"count": 4, "failed": 2, "errors": [{"program": "one.py", "error": "ValueError: no", "times": 2}]}
    fields: dict[str, Any] = dict(state="ERROR", exit_code=10, history=[{"what": "done", "started": started}])
    text = _end(store, "", **fields)
    assert "✗ Run 1 failed" in text and "2 of the 4 Python programs it started failed:" in text
    assert "one.py: ValueError: no (2 times)" in text and "no Python error" not in text
    text = _end(store, "", **fields, smoke=True, gpu=False)
    assert "✗ Run 1 failed" in text and "one.py: ValueError: no (2 times)" in text


def test_a_free_test_with_an_exit_code_of_its_own(store: runs.RunStore) -> None:
    text = _end(store, state="ERROR", exit_code=7, smoke=True, gpu=False)
    assert "! Run 1 ended with exit code 7" in text and "before a run with a GPU" in text
    assert "failed" not in text and "time limit" not in text


@pytest.mark.parametrize(
    ("fields", "words"),
    [
        ({"state": "CANCEL_ACKNOWLEDGED", "failure": "Canceled by request."}, "- Run 1 was cancelled"),
        ({"state": "CANCEL_ACKNOWLEDGED", "failure": "Disk quota exceeded"}, "Disk quota exceeded"),
        ({"state": "ERROR", "exit_code": -15, "time_limit_reached": True}, "! Run 1 reached its time limit"),
        ({"state": "ERROR", "exit_code": -15, "time_limit_reached": True}, "--chain"),
        ({"state": "ERROR", "no_gpu": {"action": "stop"}, "exit_code": 1}, "got no GPUs from Kaggle"),
        ({"state": "ERROR", "exit_code": 0}, "ended, but Kaggle could not finish the session"),
        ({"state": "ERROR", "exit_code": None, "history": [{"at": "2026-12-01T00:00:00+00:00", "what": "x"},
          {"what": "bootstrap_error", "message": "pip failed"}]}, "Run 1 could not start"),
        ({"state": "CANCEL_ACKNOWLEDGED", "session_id": None, "session_s": None}, "no GPU time used"),
    ],
)  # fmt: skip
def test_other_ends(store: runs.RunStore, fields: dict[str, Any], words: str) -> None:
    assert words in _end(store, **fields)


def test_a_passed_free_test_claims_no_more_than_it_showed(store: runs.RunStore) -> None:
    typed = "kgpu run train.py --smoke --time 2m -- --time 3"
    pushed = {"at": "2026-12-01T12:00:00+00:00", "what": "pushed", "command": typed}
    text = _end(store, METRICS, gpu=False, smoke=True, history=[pushed, {"what": "done", "seconds": 200}])
    assert "✓ Run 1: no errors in 3 min 20 s · free test, no GPU used" in text
    assert "kgpu run train.py -- --time 3\n" in text  # the script's own --time stays
    assert "GPU speed and GPU memory were not tested" in text


def test_a_free_test_that_was_cut_off_says_so_first(store: runs.RunStore) -> None:
    text = _end(store, gpu=False, smoke=True, time_limit_reached=True, history=[{"what": "done", "seconds": 600}])
    assert "✓ Run 1: no errors in 10 min, not finished · free test" in text


def test_the_next_step_after_a_free_test_names_the_free_way(store: runs.RunStore) -> None:
    """A program that needs no GPU was tested, and the command below "Next" would have used GPU hours."""
    hint = "add --gpus 0 if your script needs no GPU: that is free"
    assert hint in _end(store, gpu=False, smoke=True)
    crash = "RuntimeError: Torch not compiled with CUDA enabled"  # it does need one
    text = _end(store, crash + "\n", gpu=False, smoke=True, state="ERROR", exit_code=1)
    assert "Next" in text and hint not in text


def test_advice_is_repeated_at_the_end_only_if_it_lasted() -> None:
    def log(idle: int, busy: int) -> str:
        lines = [_event("session", gpus=[{"index": 0, "mem_total_mib": 15360.0}]), _event("start")]
        for i in range(idle + busy):
            gpus = [{"index": 0, "util": 95.0}, {"index": 1, "util": 0.0 if i < idle else 95.0}]
            lines.append(_event("sample", gpus=gpus).replace('"t": 1.0', f'"t": {i * 10}.0'))
        return "".join(lines)

    assert [text[:15] for text in screens.lasting_advice(log(20, 0))] == ["One GPU is idle"]
    assert screens.lasting_advice(log(20, 10)) == []  # the program did use both in the end
    assert screens.lasting_advice(log(5, 40)) == []


def test_leaving_a_run_alone(store: runs.RunStore) -> None:
    record = _add(store, IDS[0], state="PUSHED", session_id=None)
    text = _text(screens.without_you(record, 1, 80))
    assert "Run 1 stays in Kaggle's queue. Waiting is free." in text and "kgpu attach 1" in text
    began = (datetime.now(UTC) - timedelta(minutes=12)).isoformat()
    record.history.append({"at": began, "what": "session"})
    assert "Run 1 goes on without you. 12 min of GPU time so far." in _text(screens.without_you(record, 1, 80))


@pytest.mark.parametrize(
    ("seconds", "words"),
    [(0.4, "1 s"), (22.4, "22 s"), (59.7, "1 min"), (202, "3 min 22 s"), (3599.6, "1 h"), (4140, "1 h 9 min")],
)
def test_exact_times(seconds: float, words: str) -> None:
    assert screens.exact(seconds) == words


def test_every_screen_fits_a_normal_window(store: runs.RunStore) -> None:
    long = "[stderr] " + "x" * 300 + "\n"
    crash = CRASH.replace("     x\n", f"     {'y' * 300}\n").replace("KeyError: 'x'", "KeyError: " + "word " * 60)
    for log, code in ((crash, 1), (long * 5, -9)):
        text = _end(store, log, state="ERROR", exit_code=code)
        assert max(map(len, text.splitlines())) <= 80, text


def _row(name: str, args: str, best: float | None = 0.5, **fields: Any) -> Row:
    ended = {"ended": "done", "ok": True} if best is not None else {"ended": "exit 1"}
    return Row(
        name, argv=args.split(), best=best, best_step=None if best is None else 60, seconds=120, **{**ended, **fields}
    )


def _table(store: runs.RunStore, rows: list[Row], width: int | None = 80) -> tuple[list[str], dict[str, str], bool]:
    table = screens.experiments(store, rows, ResultSpec("loss", "min"), style.SYMBOLS, width)
    return _text(table.lines).splitlines(), dict(table.facts), table.settings_left_out


MANY = "--batch-size {} --dropout 0.{} --model resnet{} --warmup-steps {}00 --optimizer adam{}"


def test_settings_that_differ_get_columns(store: runs.RunStore) -> None:
    rows = [_row("a", "--lr 1e-3 --epochs 5"), _row("b", "--lr 1e-4 --epochs 5"), _row("c", "--epochs 5", None)]
    lines, facts, left_out = _table(store, rows)
    assert [" ".join(line.split()) for line in lines] == [
        "experiment lr best loss at step time", "1 a 1e-3 0.5 60 2 min", "2 b 1e-4 0.5 60 2 min", "✗ c - - - 2 min",
    ]  # fmt: skip
    assert facts["Failed"] == "c: exit 1" and not facts["Best settings"] and not left_out


def test_all_settings_are_shown_or_none(store: runs.RunStore) -> None:
    """With some of them hidden, two experiments could look the same."""
    rows = [_row(f"trial-{i}", MANY.format(i, i, i, i, i)) for i in (1, 2)]
    lines, facts, left_out = _table(store, rows)
    assert lines[0].split() == ["experiment", "best", "loss", "at", "step", "time"] and left_out
    best = facts["Best settings"].replace(style.NO_BREAK, " ")
    assert best == "batch-size 1, dropout 0.1, model resnet1, warmup-steps 100, optimizer adam1"
    shown = _text(style.facts(list(facts.items()), 60))
    assert "warmup-steps 100" in shown and style.NO_BREAK not in shown  # a name and its value stay on one line
    widest = max(map(len, _table(store, rows, None)[0]))
    assert "optimizer" in _table(store, rows, widest + 1)[0][0] and "optimizer" not in _table(store, rows, widest)[0][0]


def test_a_reason_is_said_once_for_all_it_stopped(store: runs.RunStore) -> None:
    rows = [_row("a", ""), _row("b", "", None), _row("c", "", None), _row("d", "", None, ended="time limit")]
    facts = _table(store, rows)[1]
    assert facts["Failed"] == "b, c: exit 1" and facts["Not finished"] == "d: time limit"


def test_compared_runs_keep_their_arguments_when_columns_do_not_fit(store: runs.RunStore) -> None:
    for i in (0, 1):
        _add(store, IDS[i], "")
    rows = [_row(IDS[i], MANY.format(i, i, i, i, i), run=IDS[i]) for i in (0, 1)]
    lines, facts, _ = _table(store, rows)
    assert "--batch-size 0" in lines[1] and lines[1].endswith("...") and max(map(len, lines)) < 80
    assert facts["Best settings"]
