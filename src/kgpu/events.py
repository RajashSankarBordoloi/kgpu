"""Turn log lines from a running job into typed kgpu events (format defined in protocol.py)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from kgpu.protocol import split_event


@dataclass(frozen=True)
class Event:
    type: str
    data: dict[str, Any]


def machine_words(gpus: list[dict[str, Any]]) -> str:
    """The machine that a `session` event describes: "2 Tesla T4 GPUs"."""
    if not gpus:
        return "a CPU machine"
    return f"{len(gpus)} {gpus[0].get('name')} GPU{'s' if len(gpus) > 1 else ''}"


def parse_event(line: str) -> Event | None:
    """The event on this line, or None when the line is ordinary program output."""
    return read_line(line)[1]


def read_line(line: str) -> tuple[str, Event | None]:
    """(what the program printed, the event or None): a line can hold both, see protocol.split_event.

    Events from a newer schema are still accepted (new fields only add information); a line that starts with the
    prefix but is not a valid event is treated as program output rather than dropped.
    """
    printed, found = split_event(line)
    if not found:
        return line, None
    try:
        data = json.loads(found)
    except json.JSONDecodeError:
        return line, None
    if not isinstance(data, dict) or not isinstance(data.get("type"), str) or not isinstance(data.get("v"), int):
        return line, None
    return printed, Event(type=data["type"], data=data)
