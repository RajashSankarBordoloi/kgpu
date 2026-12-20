import io
import json
from pathlib import Path
from typing import Any

from rich.console import Console

from kgpu.dashboard import JsonReporter, PlainReporter, RichReporter, sparkline, throttle_words
from kgpu.diagnose import Diagnoser
from kgpu.events import parse_event
from kgpu.kaggle_client import LogLine

# Shapes as recorded from a real 2x T4 run (FINDINGS_LOG, build stage 2).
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
            rep._static = {g["index"]: g for g in e["gpus"]}  # type: ignore[index, union-attr]
            rep._diagnoser.session(e["gpus"])  # type: ignore[arg-type]
        else:
            rep.event(parsed)


def test_panel_shows_ratios_and_limiter_in_words() -> None:
    rep = RichReporter()
    metric = {"v": 1, "type": "metric", "step": 500}
    feed(rep, SESSION, sample(99, 98), *[{**metric, "values": {"loss": v}} for v in (0.9, 0.5, 0.33)])
    text = render(rep)
    assert "0.6/15.0 GiB" in text and "63/70 W" in text and "1560/1590 MHz" in text
    assert "power cap" in text and "step 500" in text and "loss  █▃▁  0.33" in text
    assert "idle" not in text


def test_idle_second_gpu_is_pointed_out_after_a_while() -> None:
    rep = RichReporter()
    feed(rep, SESSION, START, sample(97, 0, t=100))
    assert "one GPU is idle" not in render(rep)
    feed(rep, sample(97, 0, t=111))
    assert "one GPU is idle" in render(rep)
    feed(rep, sample(97, 97, t=113))  # it went away: so does the message
    assert "one GPU is idle" not in render(rep)


def test_sparkline() -> None:
    assert sparkline([1, 2, 3, 4, 5, 6, 7, 8]) == "▁▂▃▄▅▆▇█"
    assert sparkline([5, 5]) == "▁▁" and sparkline([]) == ""


def test_sparkline_leaves_a_gap_for_non_finite_values() -> None:
    # fp16 training logs grad_norm=inf while the loss scaler settles (seen in a real Hugging Face Trainer run)
    inf, nan = float("inf"), float("nan")
    assert sparkline([0.0, inf, 7.0, nan]) == "▁ █ "
    assert sparkline([inf, nan]) == "  "


def test_panel_shows_an_infinite_metric() -> None:
    rep = RichReporter()
    metric = {"v": 1, "type": "metric", "step": 25}
    feed(rep, SESSION, *[{**metric, "values": {"grad_norm": v}} for v in (1.5, float("inf"))])
    assert "grad_norm  ▁   inf" in render(rep)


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
    capped = "0x0000000000000004"
    assert _diagnose(sample(99, 99, t=0, throttle1=capped), sample(99, 99, t=40, throttle1=capped)) == {"power_capped"}
    # a break in the condition restarts its clock
    assert _diagnose(sample(0, 0, t=0), sample(50, 0, t=100), sample(0, 0, t=101), sample(0, 0, t=250)) == set()


def test_plain_reports_each_diagnosis_once() -> None:
    err = io.StringIO()
    rep = PlainReporter(out=io.StringIO(), err=err)
    for e in (SESSION, START, *[sample(97, 0, t=t) for t in range(0, 40, 2)]):
        parsed = parse_event("KGPU " + json.dumps(e))
        assert parsed is not None
        rep.event(parsed)
    assert err.getvalue().count("one GPU is idle") == 1


def test_throttle_words() -> None:
    assert throttle_words("0x0000000000000004") == "power cap"
    assert throttle_words("0x0000000000000001") == ""  # idle is not a limit worth showing
    assert throttle_words("0x24") == "power cap, thermal (software)"
    assert throttle_words("[N/A]") == ""


def test_json_reporter_redacts(tmp_path: Path) -> None:
    out = io.StringIO()
    JsonReporter(out).line(LogLine(0, "stdout", "token KGAT_abcdefghijklmnop0123", 0.0))
    assert "KGAT_abcdefghijklmnop0123" not in out.getvalue()


def test_last_metrics_stay_on_screen_when_the_panel_closes() -> None:
    rep = RichReporter()
    err = io.StringIO()
    rep.err = Console(file=err, width=200, color_system=None)
    metric = {"v": 1, "type": "metric"}
    feed(
        rep,
        SESSION,
        {**metric, "step": 290, "values": {"loss": 0.52, "learning_rate": 2.5e-6}},
        {**metric, "step": 313, "values": {"eval_loss": 0.4622, "eval_accuracy": 0.9112}},
        {**metric, "step": 300, "values": {"loss": 0.4816}},
        {"v": 1, "type": "done", "exit": 0, "seconds": 134.3},
    )
    out = err.getvalue()
    assert "last metrics (step 300): loss 0.4816, learning_rate 2.5e-06, eval_loss 0.4622, eval_accuracy 0.9112" in out
    assert out.index("last metrics") < out.index("program exited")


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
    assert "waiting for a Kaggle machine: queued 0:04:3" in text and "no quota" in text
    assert "the run stays in the queue" in text  # what Ctrl-C does while queued


def test_live_view_queue_line_gives_way_to_the_running_status(monkeypatch: Any) -> None:
    rep, _printed = _quiet_live_view(monkeypatch)
    rep.queued(150.0)
    parsed = parse_event("KGPU " + json.dumps(SESSION))
    assert parsed is not None
    rep.event(parsed)
    text = render(rep)
    assert "running (session 1)" in text and "queued" not in text


def test_plain_and_json_output_keep_one_line_per_queue_notice() -> None:
    err, out = io.StringIO(), io.StringIO()
    PlainReporter(out=io.StringIO(), err=err).queued(150.0)
    JsonReporter(out=out).queued(150.0)
    assert err.getvalue().startswith("kgpu: waiting for a Kaggle machine: queued 2 min")
    assert json.loads(out.getvalue())["message"].startswith("waiting for a Kaggle machine: queued 2 min")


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
    done = {"v": 1, "type": "done", "exit": 1, "seconds": 3.6, "no_gpu": True}
    out, err = io.StringIO(), io.StringIO()
    feed(PlainReporter(out=out, err=err), SESSION, done)
    live = RichReporter()
    live_err = io.StringIO()
    live.err = Console(file=live_err, width=200, color_system=None)
    feed(live, SESSION, done)
    for text in (err.getvalue() + out.getvalue(), live_err.getvalue()):
        assert "program not started: no GPU in this session" in text and "exited" not in text, text
