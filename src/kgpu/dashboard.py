"""How a run is shown: plain lines (any terminal, pipes, CI) or JSON lines (scripts). The Rich live view builds
on the same Reporter interface.

Program output goes to stdout; kgpu's own messages go to stderr (clig.dev), so either can be piped on its own.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any, Protocol, TextIO

from kgpu.events import Event
from kgpu.kaggle_client import LogLine
from kgpu.protocol import EventType
from kgpu.redact import redact

# NVML clock-event reasons (bit values from NVIDIA's nvml.h), in words a user can act on.
THROTTLE_REASONS = {
    0x1: "idle",
    0x2: "app clock setting",
    0x4: "power cap",
    0x8: "hardware slowdown",
    0x10: "sync boost",
    0x20: "thermal (software)",
    0x40: "thermal (hardware)",
    0x80: "power brake",
    0x100: "display clock",
    0x200: "board limit",
    0x400: "reliability",
}

PLAIN_SAMPLE_EVERY_S = 30.0  # plain mode prints one GPU summary line this often (live view shows every sample)


def throttle_words(mask: str | int | None) -> str:
    try:
        value = int(mask, 16) if isinstance(mask, str) else int(mask or 0)
    except ValueError:
        return ""
    return ", ".join(name for bit, name in THROTTLE_REASONS.items() if value & bit and bit != 0x1)


class Reporter(Protocol):
    def info(self, message: str) -> None: ...
    def warn(self, message: str) -> None: ...
    def line(self, line: LogLine) -> None: ...
    def event(self, event: Event) -> None: ...
    def result(self, data: dict[str, Any]) -> None: ...


def _gpu_summary(gpus: list[dict[str, Any]]) -> str:
    parts = []
    for g in gpus:
        thr = throttle_words(g.get("throttle"))
        parts.append(
            f"GPU{g.get('index')} {g.get('util') or 0:.0f}% {(g.get('mem_used_mib') or 0) / 1024:.1f}GiB "
            f"{g.get('power_w') or 0:.0f}/{g.get('power_limit_w') or 0:.0f}W {g.get('clk_mhz') or 0:.0f}MHz"
            + (f" [{thr}]" if thr else "")
        )
    return " | ".join(parts)


class PlainReporter:
    def __init__(self, out: TextIO | None = None, err: TextIO | None = None) -> None:
        self.out = out or sys.stdout
        self.err = err or sys.stderr
        self._last_sample = 0.0

    def info(self, message: str) -> None:
        print(f"kgpu: {redact(message)}", file=self.err, flush=True)

    def warn(self, message: str) -> None:
        print(f"kgpu: warning: {redact(message)}", file=self.err, flush=True)

    def line(self, line: LogLine) -> None:
        print(line.text, file=self.out if line.stream != "stderr" else self.err, flush=True)

    def event(self, event: Event) -> None:
        d = event.data
        if event.type == EventType.SESSION:
            gpus = d.get("gpus") or []
            hw = ", ".join(str(g.get("name")) for g in gpus) or "CPU only"
            self.info(f"running: session {d.get('session_id')} on {hw}")
        elif event.type == EventType.PHASE and d.get("name") == "install":
            self.info("installing requirements.txt")
        elif event.type == EventType.START:
            self.info("started: " + " ".join(str(c) for c in d.get("cmd", [])))
        elif event.type == EventType.SAMPLE:
            now = time.monotonic()
            if d.get("gpus") and now - self._last_sample >= PLAIN_SAMPLE_EVERY_S:
                self._last_sample = now
                self.info(_gpu_summary(d["gpus"]))
        elif event.type == EventType.METRIC:
            values = " ".join(f"{k}={v:.4g}" for k, v in (d.get("values") or {}).items())
            self.info(f"metric step={d.get('step')} {values}")
        elif event.type == EventType.DEADLINE:
            self.warn(f"time limit near: sent {d.get('action')} to your program")
        elif event.type == EventType.ERROR:
            self.warn(f"job setup failed: {d.get('message')}")
        elif event.type == EventType.DONE:
            self.info(f"program exited with code {d.get('exit')} after {d.get('seconds')} s")

    def result(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            if value is not None:
                print(f"{key}: {value}", file=self.out, flush=True)


class JsonReporter:
    """One JSON object per line on stdout: {"kind": "info"|"warn"|"log"|"event"|"result", ...}."""

    def __init__(self, out: TextIO | None = None) -> None:
        self.out = out or sys.stdout

    def _emit(self, record: dict[str, Any]) -> None:
        print(redact(json.dumps(record, default=str)), file=self.out, flush=True)

    def info(self, message: str) -> None:
        self._emit({"kind": "info", "message": message})

    def warn(self, message: str) -> None:
        self._emit({"kind": "warn", "message": message})

    def line(self, line: LogLine) -> None:
        self._emit({"kind": "log", "stream": line.stream, "text": line.text})

    def event(self, event: Event) -> None:
        self._emit({"kind": "event", **event.data})

    def result(self, data: dict[str, Any]) -> None:
        self._emit({"kind": "result", **data})
