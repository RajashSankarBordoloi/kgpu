"""`kgpu.log(...)`: report training metrics to the kgpu dashboard. Standard library only.

Inside a kgpu job each call prints one event line (shown live as a chart) and appends to metrics.jsonl in the
outputs. Anywhere else it only prints the line, harmlessly. Under multi-process training only rank 0 reports.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

from kgpu.protocol import EVENT_PREFIX, SCHEMA_VERSION, Env, EventType, JobPaths


def _plain(value: Any) -> int | float | None:
    """A step count as a plain number (NumPy numbers and one-element tensors count too), or None if it is not one."""
    if value is None or type(value) in (int, float):
        return value  # type: ignore[no-any-return]
    try:
        number = float(value)
        return int(number) if number.is_integer() else number
    except (TypeError, ValueError, OverflowError, RuntimeError):
        return None


def log(step: Any = None, total_steps: Any = None, **values: Any) -> None:
    """Record metric values, e.g. `kgpu.log(step=100, loss=0.42, lr=3e-4)`. With `total_steps`, the number of steps the
    whole training has, kgpu also shows when it will finish: `kgpu.log(step=100, total_steps=5000, loss=0.42)`."""
    if os.environ.get("RANK", "0") != "0":
        return
    record = {
        "v": SCHEMA_VERSION,
        "type": EventType.METRIC,
        "t": round(time.time(), 3),
        "step": _plain(step),
        "values": {k: float(v) for k, v in values.items()},
    }
    if (total := _plain(total_steps)) is not None:
        record["total_steps"] = total
    line = json.dumps(record, separators=(",", ":"))
    sys.stdout.write(EVENT_PREFIX + line + "\n")
    sys.stdout.flush()
    out_dir = os.environ.get(Env.OUTPUT_DIR)
    if out_dir:
        with open(os.path.join(out_dir, JobPaths.METRICS), "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
