import io
import json
from pathlib import Path

from rich.console import Console

from kgpu.dashboard import IDLE_SAMPLES, JsonReporter, RichReporter, throttle_words
from kgpu.events import parse_event
from kgpu.kaggle_client import LogLine

# Shapes as recorded from a real 2x T4 run (FINDINGS_LOG, build stage 2).
SESSION = {"v": 1, "type": "session", "session_id": 1, "gpus": [
    {"index": i, "name": "Tesla T4", "mem_total_mib": 15360.0, "clk_max_mhz": 1590.0} for i in (0, 1)
]}  # fmt: skip


def sample(util0: float, util1: float) -> dict[str, object]:
    gpu = {"mem_used_mib": 614.0, "power_w": 63.0, "power_limit_w": 70.0, "temp_c": 61.0, "clk_mhz": 1560.0}
    return {"v": 1, "type": "sample", "cpu": 35.0, "ram_used_mib": 4096.0, "ram_total_mib": 32768.0, "gpus": [
        {"index": 0, "util": util0, "throttle": "0x0000000000000004", **gpu},
        {"index": 1, "util": util1, "throttle": "0x0000000000000000", **gpu},
    ]}  # fmt: skip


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
        else:
            rep.event(parsed)


def test_panel_shows_ratios_and_limiter_in_words() -> None:
    rep = RichReporter()
    feed(rep, SESSION, sample(99, 98), {"v": 1, "type": "metric", "step": 500, "values": {"loss": 0.33}})
    text = render(rep)
    assert "0.6/15.0 GiB" in text and "63/70 W" in text and "1560/1590 MHz" in text
    assert "power cap" in text and "step 500" in text and "loss 0.33" in text
    assert "idle" not in text


def test_idle_second_gpu_is_pointed_out_after_a_while() -> None:
    rep = RichReporter()
    feed(rep, SESSION, *[sample(97, 0) for _ in range(IDLE_SAMPLES)])
    assert "One GPU is idle" in render(rep)


def test_throttle_words() -> None:
    assert throttle_words("0x0000000000000004") == "power cap"
    assert throttle_words("0x0000000000000001") == ""  # idle is not a limit worth showing
    assert throttle_words("0x24") == "power cap, thermal (software)"
    assert throttle_words("[N/A]") == ""


def test_json_reporter_redacts(tmp_path: Path) -> None:
    out = io.StringIO()
    JsonReporter(out).line(LogLine(0, "stdout", "token KGAT_abcdefghijklmnop0123", 0.0))
    assert "KGAT_abcdefghijklmnop0123" not in out.getvalue()
