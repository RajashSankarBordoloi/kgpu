"""`kgpu.log(...)`: report training metrics to the kgpu dashboard. Standard library only.

Inside a kgpu job each call prints one event line (shown live as a chart) and appends to metrics.jsonl in the
outputs. Anywhere else it only prints the line, harmlessly. Under multi-process training only rank 0 reports.
"""

from __future__ import annotations

import json
import os
import sys
import time

from kgpu.protocol import EVENT_PREFIX, SCHEMA_VERSION, Env, EventType, JobPaths


def log(step: int | None = None, **values: float) -> None:
    """Record metric values, e.g. `kgpu.log(step=100, loss=0.42, lr=3e-4)`."""
    if os.environ.get("RANK", "0") != "0":
        return
    record = {
        "v": SCHEMA_VERSION,
        "type": EventType.METRIC,
        "t": round(time.time(), 3),
        "step": step,
        "values": {k: float(v) for k, v in values.items()},
    }
    line = json.dumps(record, separators=(",", ":"))
    sys.stdout.write(EVENT_PREFIX + line + "\n")
    sys.stdout.flush()
    out_dir = os.environ.get(Env.OUTPUT_DIR)
    if out_dir:
        with open(os.path.join(out_dir, JobPaths.METRICS), "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
