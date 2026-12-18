"""Turn log lines from a running job into typed kgpu events (format defined in protocol.py)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from kgpu.protocol import EVENT_PREFIX


@dataclass(frozen=True)
class Event:
    type: str
    data: dict[str, Any]


def parse_event(line: str) -> Event | None:
    """Return the event on this line, or None when the line is ordinary program output.

    Events from a newer schema are still accepted (new fields only add information); a line that starts with the
    prefix but is not a valid event is treated as program output rather than dropped.
    """
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        data = json.loads(line[len(EVENT_PREFIX) :])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("type"), str) or not isinstance(data.get("v"), int):
        return None
    return Event(type=data["type"], data=data)
