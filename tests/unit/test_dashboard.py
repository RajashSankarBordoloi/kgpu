import io
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from kgpu.dashboard import JsonReporter, PlainReporter, RichReporter, sparkline
from kgpu.diagnose import Diagnoser
from kgpu.events import parse_event
from kgpu.kaggle_client import LogLine

# Shapes as recorded from a real 2x T4 run (2026-12-18).
SESSION = {"v": 1, "type": "session", "session_id": 1, "gpus": [
    {"index": i, "name": "Tesla T4", "mem_total_mib": 15360.0, "clk_max_mhz": 1590.0} for i in (0, 1)
]}  # fmt: skip


def sample(
    util0: float,
    util1: float,
    t: float = 0.0,
    cpu: float = 35.0,
    mem: float = 614.0,
    throttle1: str = "0x0000000000000000",
) -> dict[str, object]:
    gpu = {"mem_used_mib": mem, "power_w": 63.0, "power_limit_w": 70.0, "temp_c": 61.0, "clk_mhz": 1560.0}
    return {"v": 1, "type": "sample", "t": t, "cpu": cpu, "ram_used_mib": 4096.0, "ram_total_mib": 32768.0,
            "gpus": [
        {"index": 0, "util": util0, "throttle": "0x0000000000000004", **gpu},
        {"index": 1, "util": util1, "throttle": throttle1, **gpu},
    ]}  # fmt: skip


START = {"v": 1, "type": "start", "cmd": ["python", "train.py"]}


def render(rep: RichReporter) -> str:
    console = Console(file=io.StringIO(), width=120, force_terminal=False, color_system=None)
    console.print(rep._render())
    return console.file.getvalue()  # type: ignore[attr-defined]


def feed(rep: RichReporter, *events: dict[str, object]) -> None:
    for e in events:
        parsed = parse_event("KGPU " + json.dumps(e))
        assert parsed is not None
        if parsed.type == "session":  # avoid starting a live display inside the test
            rep._memory = {g["index"]: g["mem_total_mib"] for g in e["gpus"]}  # type: ignore[index, union-attr]
            rep._diagnoser.session(e["gpus"])  # type: ignore[arg-type]
        else:
            rep.event(parsed)


def test_the_panel_says_how_far_what_it_costs_and_what_the_gpus_do(monkeypatch: Any) -> None:
    rep, _printed = _quiet_live_view(monkeypatch)
    rep._number = 12
    began = {**SESSION, "t": 1000.0}
    phase = {"v": 1, "type": "phase", "name": "run", "t": 1000.0, "time_limit_s": 900, "warn_at": 1900.0}
    for e in (began, phase, START):
        parsed = parse_event("KGPU " + json.dumps(e))
        assert parsed is not None
        rep.event(parsed)
    steps = [
        {"v": 1, "type": "metric", "t": 1000.0 + 10 * i, "step": i, "total_steps": 20, "values": {"loss": v}}
        for i, v in enumerate([0.9, 0.5, 0.33, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3])
    ]
    feed(rep, *steps, sample(99, 48, t=1090.0))
    assert [line.rstrip() for line in render(rep).splitlines()] == [
        "",
        "● Run 12 is running   ━━━━━━━━━───────────  45%, about 2 min left",
        "  GPU time  1:30 of at most 15 min",
        "  GPU 0     99% busy, 0.6 of 15 GB",
        "  GPU 1     48% busy, 0.6 of 15 GB",
        "  loss      0.3        ▆▃▁▁▁▁▁▁▁▁",
        "Ctrl-C leaves it running · kgpu stop cancels it",
    ]


def test_ram_is_shown_only_when_it_is_nearly_full() -> None:
    rep = RichReporter()
    feed(rep, SESSION, sample(99, 98))
    assert "RAM" not in render(rep)
    feed(rep, {**sample(99, 98), "ram_used_mib": 30000.0})
    assert "RAM" in render(rep) and "29.3 of 32 GB" in render(rep)


def test_without_symbols_the_panel_uses_words() -> None:
    from kgpu import style

    rep = RichReporter()
    rep.marks = style.WORDS
    feed(rep, SESSION, sample(70, 0), {"v": 1, "type": "metric", "step": 1, "values": {"loss": 0.5}})
    text = render(rep)
    assert "70% busy" in text and "loss   0.5" in text and text.isascii()
    assert rep._bar(0.7).plain == "#######..."


def test_idle_second_gpu_is_pointed_out_after_a_while() -> None:
    rep = RichReporter()
    feed(rep, SESSION, START, sample(97, 0, t=100))
    assert "One GPU is idle" not in render(rep)
    feed(rep, sample(97, 0, t=111))
    assert "One GPU is idle" in render(rep)
    feed(rep, sample(97, 97, t=113))  # it went away: so does the message
    assert "One GPU is idle" not in render(rep)


def test_sparkline() -> None:
    assert sparkline([1, 2, 3, 4, 5, 6]) == "▁▂▃▄▅▆"
    assert sparkline([5, 5]) == "▁▁" and sparkline([]) == ""


def test_sparkline_leaves_a_gap_for_non_finite_values() -> None:
    # fp16 training logs grad_norm=inf while the loss scaler settles (seen in a real Hugging Face Trainer run)
    inf, nan = float("inf"), float("nan")
    assert sparkline([0.0, inf, 7.0, nan]) == "▁ ▆ "
    assert sparkline([inf, nan]) == "  "


def test_panel_shows_an_infinite_metric() -> None:
    rep = RichReporter()
    metric = {"v": 1, "type": "metric", "step": 25}
    feed(rep, SESSION, *[{**metric, "values": {"grad_norm": v}} for v in (1.5, float("inf"))])
    assert "grad_norm  inf        ▁" in render(rep)


def test_a_failing_panel_degrades_to_a_status_line_and_warns_once(monkeypatch: Any) -> None:
    import kgpu.dashboard as dashboard

    def broken(values: list[float]) -> str:
        raise ValueError("boom")

    monkeypatch.setattr(dashboard, "sparkline", broken)
    rep = RichReporter()
    err = io.StringIO()
    rep.err = Console(file=err, width=200, color_system=None)
    feed(rep, SESSION, {"v": 1, "type": "metric", "step": 1, "values": {"loss": 1.0}})
    first, second = render(rep), render(rep)
    assert "live view failed (ValueError: boom)" in first and "kgpu stop cancels it" in first
    assert second == first
    rep.close()  # the warning outlives the (transient) panel
    rep.close()
    assert err.getvalue().count("live view failed") == 1


def test_json_output_stays_valid_json_for_non_finite_metrics() -> None:
    out = io.StringIO()
    rep = JsonReporter(out)
    parsed = parse_event("KGPU " + json.dumps({"v": 1, "type": "metric", "step": 25, "values": {"g": float("inf")}}))
    assert parsed is not None
    rep.event(parsed)

    def strict(constant: str) -> None:
        raise AssertionError(f"not valid JSON: {constant}")

    record = json.loads(out.getvalue(), parse_constant=strict)
    assert record["values"] == {"g": None}


def _diagnose(*samples: dict[str, object], running: bool = True) -> set[str]:
    d = Diagnoser()
    d.session(SESSION["gpus"])  # type: ignore[arg-type]
    d.running = running
    found: set[str] = set()
    for s in samples:
        found = {x.key for x in d.update(s)}
    return found


def test_diagnoses() -> None:
    assert _diagnose(sample(0, 0, t=0), sample(0, 0, t=200)) == {"no_gpu_use"}
    assert _diagnose(sample(0, 0, t=0), sample(0, 0, t=200), running=False) == set()  # e.g. still installing
    assert _diagnose(sample(20, 25, t=0, cpu=99), sample(20, 25, t=40, cpu=99)) == {"input_bound"}
    assert _diagnose(sample(99, 99, t=0, mem=15000), sample(99, 99, t=10, mem=15000)) == {"memory_full"}
    assert _diagnose(sample(99, 99, t=0), sample(99, 99, t=40)) == set()  # at the power cap: normal for a T4
    # a break in the condition restarts its clock
    assert _diagnose(sample(0, 0, t=0), sample(50, 0, t=100), sample(0, 0, t=101), sample(0, 0, t=250)) == set()


def test_two_programs_of_different_length_are_no_unused_gpu() -> None:
    """One program on each GPU, and one ends first: both are used, so DistributedDataParallel is no advice."""
    both, alone = [sample(90, 95, t=t) for t in (0, 5)], [sample(0, 98, t=t) for t in range(10, 100, 5)]
    assert _diagnose(*both, *alone) == set()
    assert _diagnose(sample(90, 0, t=0), sample(0, 95, t=5), *alone) == set()  # never busy at the same moment
    assert _diagnose(*alone) == {"one_gpu_idle"}


def test_plain_reports_each_diagnosis_once() -> None:
    err = io.StringIO()
    rep = PlainReporter(out=io.StringIO(), err=err)
    for e in (SESSION, START, *[sample(97, 0, t=t) for t in range(0, 40, 2)]):
        parsed = parse_event("KGPU " + json.dumps(e))
        assert parsed is not None
        rep.event(parsed)
    assert err.getvalue().count("One GPU is idle") == 1


def test_json_reporter_redacts(tmp_path: Path) -> None:
    out = io.StringIO()
    JsonReporter(out).line(LogLine(0, "stdout", "token KGAT_abcdefghijklmnop0123", 0.0))
    assert "KGAT_abcdefghijklmnop0123" not in out.getvalue()


BAR = "\rTraining:  10%|#         | 31/313\rTraining:  50%|#####     | 157/313\rTraining: 100%|##########| 313/313\r"


def test_plain_output_shows_a_progress_bar_as_a_terminal_would() -> None:
    out, err = io.StringIO(), io.StringIO()
    rep = PlainReporter(out=out, err=err)
    rep.line(LogLine(index=0, stream="stderr", text=BAR, time=None))
    assert err.getvalue() == "Training: 100%|##########| 313/313\n"


def test_live_view_shows_a_progress_bar_as_a_terminal_would() -> None:
    rep = RichReporter()
    err = io.StringIO()
    rep.err = Console(file=err, width=200, color_system=None)
    rep.line(LogLine(index=0, stream="stderr", text=BAR, time=None))
    assert err.getvalue() == "Training: 100%|##########| 313/313\n"


def test_json_output_keeps_the_line_as_the_program_wrote_it() -> None:
    out = io.StringIO()
    rep = JsonReporter(out=out)
    rep.line(LogLine(index=0, stream="stderr", text=BAR, time=None))
    assert json.loads(out.getvalue())["text"] == BAR


NESTED = "  5%|#         | 2/40 [00:00<00:02, 14.94it/s]\x1b[A"  # a second tqdm bar: redrawn in place, then erased


def test_plain_output_skips_redraws_of_a_nested_progress_bar() -> None:
    out, err = io.StringIO(), io.StringIO()
    rep = PlainReporter(out=out, err=err)
    rep.line(LogLine(index=0, stream="stderr", text=NESTED, time=None))
    assert err.getvalue() == ""


def test_live_view_skips_redraws_of_a_nested_progress_bar() -> None:
    rep = RichReporter()
    err = io.StringIO()
    rep.err = Console(file=err, width=200, color_system=None)
    rep.line(LogLine(index=0, stream="stderr", text=NESTED, time=None))
    assert err.getvalue() == ""


def test_live_view_applies_colour_codes_instead_of_passing_them_through() -> None:
    rep = RichReporter()
    out = io.StringIO()
    rep.console = Console(file=out, width=200, color_system=None)
    rep.line(LogLine(index=0, stream="stdout", text="\x1b[1mLOAD REPORT\x1b[0m from: distilbert", time=None))
    assert out.getvalue() == "LOAD REPORT from: distilbert\n"


def test_a_chunk_of_several_lines_keeps_every_line() -> None:
    out, err = io.StringIO(), io.StringIO()
    rep = PlainReporter(out=out, err=err)
    text = "epoch 1\nTraining:  50%|#####\rTraining: 100%|##########\n" + NESTED + "\nepoch 2"
    rep.line(LogLine(index=0, stream="stdout", text=text, time=None))
    assert out.getvalue() == "epoch 1\nTraining: 100%|##########\nepoch 2\n"


def _quiet_live_view(monkeypatch: Any) -> tuple[RichReporter, io.StringIO]:
    """A RichReporter whose printed lines are captured and whose live panel is not started (render() draws it)."""
    rep = RichReporter()
    printed = io.StringIO()
    rep.console = rep.err = Console(file=printed, width=200, color_system=None)
    monkeypatch.setattr(rep, "_start_live", lambda: None)
    return rep, printed


def test_live_view_shows_the_queue_wait_as_one_updating_line(monkeypatch: Any) -> None:
    rep, printed = _quiet_live_view(monkeypatch)
    for seconds in (30.0, 150.0, 270.0):  # the notices of a 4.5 min wait
        rep.queued(seconds)
    assert printed.getvalue() == ""  # nothing scrolls: one line in the panel instead of a line per notice
    text = render(rep)
    assert "waits for a Kaggle machine   4:3" in text and "free" in text
    assert "Ctrl-C leaves it waiting" in text


def test_live_view_queue_line_gives_way_to_the_running_status(monkeypatch: Any) -> None:
    rep, _printed = _quiet_live_view(monkeypatch)
    rep.queued(150.0)
    parsed = parse_event("KGPU " + json.dumps(SESSION))
    assert parsed is not None
    rep.event(parsed)
    text = render(rep)
    assert "is starting" in text and "waits" not in text


def test_plain_and_json_output_keep_one_line_per_queue_notice() -> None:
    err, out = io.StringIO(), io.StringIO()
    PlainReporter(out=io.StringIO(), err=err).queued(150.0)
    JsonReporter(out=out).queued(150.0)
    assert err.getvalue().startswith("kgpu: waiting for a Kaggle machine for 2 min")
    assert json.loads(out.getvalue())["message"].startswith("waiting for a Kaggle machine for 2 min")


def test_no_gpu_notices() -> None:
    from kgpu.dashboard import chain_notices
    from kgpu.events import Event

    def ev(kind: str, **data: object) -> Event:
        return Event(kind, {"v": 1, "type": kind, **data})

    stop = ev("no_gpu", needed=2, found=0, action="stop", attempt=1, max=2)
    assert chain_notices(stop) == [("warn", "Kaggle started this session without a GPU (needed 2, found 0)")]
    warn = ev("no_gpu", needed=1, found=1, action="warn", attempt=1, max=2)
    assert chain_notices(warn) == [("warn", "this session has 1 of its 2 GPUs; the run continues on one")]
    ok = ev("handoff", ok=True, retry=True, attempt=2, max=2, version=6)
    assert chain_notices(ok) == [("info", "queued again: attempt 2 of 3 (version 6)")]
    refused = ev("handoff", ok=False, retry=True, attempt=4, max=2, reason="RuntimeError: retries used up (2)")
    assert chain_notices(refused) == [("warn", "not queued again: RuntimeError: retries used up (2)")]


def test_a_run_stopped_for_no_gpu_does_not_claim_the_program_exited() -> None:
    out, err = io.StringIO(), io.StringIO()
    feed(PlainReporter(out=out, err=err), SESSION, {"v": 1, "type": "done", "exit": 1, "seconds": 3.6, "no_gpu": True})
    text = err.getvalue() + out.getvalue()
    assert "program not started: this session does not have the GPUs it needs" in text and "exited" not in text


def test_the_programs_stderr_is_not_shown_as_an_error() -> None:
    """Progress bars and harmless warnings go to stderr. Only a failed run is red, in its ending."""
    rep = RichReporter()
    err = io.StringIO()
    rep.err = Console(file=err, width=200, force_terminal=True, color_system="standard")
    rep.line(LogLine(index=0, stream="stderr", text="UserWarning: something", time=None))
    assert err.getvalue() == "UserWarning: something\n"


def test_empty_lines_of_a_sweeps_experiments_are_left_out() -> None:
    out = io.StringIO()
    rep = PlainReporter(out=out, err=io.StringIO())
    feed(rep, {"v": 1, "type": "phase", "name": "run", "experiments": ["lr-1"]})  # type: ignore[arg-type]
    for text in ("[lr-1] ", "[lr-1] loss 0.5", "[0.1]", ""):
        rep.line(LogLine(index=0, stream="stdout", text=text, time=None))
    assert out.getvalue() == "[lr-1] loss 0.5\n[0.1]\n\n"


def test_an_error_closes_the_panel_first(monkeypatch: Any, capsys: Any) -> None:
    from kgpu import cli
    from kgpu.errors import UsageError

    rep = RichReporter()

    def command(_args: object) -> int:
        rep.busy("packing")
        raise UsageError("no such file")

    monkeypatch.setattr(cli, "cmd_quota", command)
    assert cli.main(["quota"]) == 2
    assert RichReporter.open is None and rep._live is None
    assert "no such file" in capsys.readouterr().err


def test_a_value_without_a_step_does_not_name_one() -> None:
    """Such as the test accuracy, once at the end."""
    events = [
        {"type": "metric", "step": 23, "values": {"val_acc": 0.9}},
        {"type": "metric", "step": None, "values": {"test_acc": 0.8}},
    ]
    out = io.StringIO()
    plain, live = PlainReporter(out, out), RichReporter()
    for event in events:
        parsed = parse_event("KGPU " + json.dumps({"v": 1, "t": 1.0, **event}))
        assert parsed is not None
        plain.event(parsed)
        live.event(parsed)
    assert "metric step=23 val_acc=0.9" in out.getvalue() and "metric test_acc=0.8" in out.getvalue()
    assert "step 23" in render(live) and "test_acc" in render(live)


@pytest.mark.parametrize(
    ("given", "said"),
    [
        ({"step": 1, "total_steps": 6}, "kgpu: step 1 of 6\n"),
        ({"step": 0, "total_steps": 6}, "kgpu: step 0 of 6\n"),
        ({"step": 7}, "kgpu: step 7\n"),
        ({"step": 1, "total_steps": 6, "values": {}, "experiment": "lr=0.1"}, "kgpu: [lr=0.1] step 1 of 6\n"),
        ({"step": 1, "total_steps": 6, "values": {"loss": 0.5}}, "kgpu: metric step=1 loss=0.5\n"),
        ({"values": {}}, ""),
    ],
)
def test_a_step_without_a_value_is_no_empty_metric(given: dict[str, Any], said: str) -> None:
    """Some programs give steps only so that kgpu can show the time left."""
    parsed = parse_event("KGPU " + json.dumps({"v": 1, "t": 1.0, "type": "metric", **given}))
    assert parsed is not None
    out = io.StringIO()
    PlainReporter(out, out).event(parsed)
    assert out.getvalue() == said


def _install(exit: int, *lines: str) -> str:
    out = io.StringIO()
    rep = PlainReporter(out, out)
    for data in ({"type": "phase", "name": "install"}, *lines, {"type": "installed", "exit": exit, "seconds": 35.0}):
        if isinstance(data, str):
            rep.line(LogLine(0, "stdout", data, 1.0))
        else:
            event = parse_event("KGPU " + json.dumps({"v": 1, "t": 1.0, **data}))
            assert event is not None
            rep.event(event)
    rep.line(LogLine(0, "stdout", "epoch 1", 1.0))
    return out.getvalue()


def test_pips_output_is_shown_only_when_it_failed() -> None:
    good = _install(0, "Requirement already satisfied: numpy", "Downloading x")
    assert "packages installed in 35 s" in good and "numpy" not in good and "epoch 1" in good
    bad = _install(1, "Downloading x", "ERROR: No matching distribution found for nope")
    assert "No matching distribution found for nope" in bad and "packages installed" not in bad
    mixed = _install(0, "ERROR: pip's dependency resolver does not currently take into account", "a needs b")
    assert "version conflicts" in mixed and "a needs b" not in mixed


def test_a_redrawn_line_of_a_sweep_keeps_its_experiments_name() -> None:
    out = io.StringIO()
    rep = PlainReporter(out, out)
    event = parse_event('KGPU {"v":1,"type":"phase","t":1.0,"name":"run","experiments":["lr-1"]}')
    assert event is not None
    rep.event(event)
    for text in ("[lr-1] 10%\r[x] 20%\r", "[lr-1] ", "[INFO] a\rb"):
        rep.line(LogLine(0, "stdout", text, 1.0))
    assert out.getvalue().splitlines()[-2:] == ["[lr-1] [x] 20%", "b"]


def _values(*events: dict[str, object]) -> list[str]:
    out = io.StringIO()
    rep = PlainReporter(out, out)
    rep.begin(7, queued=False)
    for data in events:
        event = parse_event("KGPU " + json.dumps({"v": 1, **data}))
        assert event is not None
        rep.event(event)
    return [line for line in out.getvalue().splitlines() if "metric" in line or "kgpu logs" in line]


def _step(i: int, every_s: float = 1.0, **more: object) -> dict[str, object]:
    return {"type": "metric", "t": 1000.0 + i * every_s, "step": i, "values": {"loss": 0.5}, **more}


def test_plain_output_is_not_filled_by_a_script_that_logs_every_step() -> None:
    lines = _values(*(_step(i) for i in range(600)), {"type": "done", "t": 1600.0, "exit": 0, "seconds": 600.0})
    steps = [int(line.split("step=")[1].split()[0]) for line in lines if "metric" in line]
    assert steps == [*range(20), *range(49, 600, 30), 599]  # the last one in any case
    assert [line for line in lines if "metric" not in line] == [
        "kgpu: from here on a line of values every 30 s; kgpu logs 7 prints all of them"
    ]


def test_plain_output_shows_every_epoch_and_every_rare_value() -> None:
    assert len(_values(*(_step(i, 5.0) for i in range(20)))) == 20
    assert len(_values(*(_step(i, 31.0) for i in range(60)))) == 60  # and says nothing about left-out lines
    rare = _step(100, values={"val_acc": 0.9})
    assert any("val_acc=0.9" in line for line in _values(*(_step(i) for i in range(100)), rare))


def test_a_value_held_back_is_shown_when_the_program_goes_quiet() -> None:
    quiet = {"type": "sample", "t": 1080.0, "gpus": []}
    assert "step=30 " in _values(*(_step(i) for i in range(31)), quiet)[-1]


def test_an_experiment_ends_with_its_own_last_values() -> None:
    both = [_step(i, experiment=name) for i in range(35) for name in ("a", "b")]
    lines = _values(*both, {"type": "experiment_end", "t": 1035.0, "experiment": "a", "exit": 0, "seconds": 40.0})
    assert "[a] step=34 " in lines[-1] and not any("[b] step=34 " in line for line in lines)


def test_no_answer_from_kaggle_is_said_once_and_with_its_reason() -> None:
    out = io.StringIO()
    rep = PlainReporter(out, out)
    for seconds, limited in ((0.0, False), (5.0, False), (9.0, True), (40.0, True), (None, True)):
        rep.offline(seconds, limited)
    said = out.getvalue().splitlines()
    assert ["no connection" in said[0], "too many requests" in said[1], said[2:]] == [
        True, True, ["kgpu: Kaggle answers again"]
    ]  # fmt: skip
    live = RichReporter()
    live.busy = lambda doing: None  # type: ignore[method-assign]
    live._busy = "Kaggle is saving the files"
    live.offline(65.0, limited=True)
    assert "Too many requests to Kaggle   1:05   nothing is lost; trying again" in render(live)
    live.offline(None)
    assert "Kaggle is saving the files" in render(live)
