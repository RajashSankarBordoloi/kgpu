import io
import json
from pathlib import Path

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
