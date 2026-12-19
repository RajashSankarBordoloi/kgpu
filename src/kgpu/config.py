"""Settings, and where each value comes from.

Precedence, highest first (clig.dev): command-line flags > KGPU_* environment variables > project file
(kgpu.toml, or [tool.kgpu] in pyproject.toml) > built-in defaults. Every default lives here, with its reason.
List settings (`data`) come from flags or the project file only: KGPU_DATA is the variable a job reads its input
path from, so the same name must not also configure the client.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from kgpu.errors import UsageError

KAGGLE_MAX_SESSION_S = 12 * 3600  # Kaggle's documented limit for CPU and GPU sessions


@dataclass(frozen=True)
class Settings:
    time_limit_s: int = KAGGLE_MAX_SESSION_S  # Kaggle-side timeout; guards the weekly quota against a hung script
    # SIGTERM to the program this long before the time limit, so it can save. Unset: derived from the limit.
    warn_margin_s: int | None = None
    sample_interval_s: float = 2.0  # GPU sampling period (btop/k9s guidance; cheap in research measurements)
    internet: bool = True  # needed for pip installs and Hugging Face downloads; needs a phone-verified account
    install_requirements: bool = True  # pip install -r requirements.txt when the project has one
    outputs_dir: str = "outputs"  # downloaded results: <project>/<outputs_dir>/<run id>/
    state_dir: str = ".kgpu"  # run records for this project
    notebook: str | None = None  # Kaggle notebook slug; default kgpu-<project folder name>
    min_quota_s: int = 600  # refuse a GPU run when less than this remains (nothing useful fits)
    lint: bool = True  # warn before a GPU run about bf16, DataParallel and missing mixed precision (kgpu/lint.py)
    data: tuple[str, ...] = ()  # --data inputs: folders, owner/dataset, competition:<slug>, model:<...>
    pull: tuple[str, ...] = ()  # output files to download (glob patterns); empty = all
    exclude: tuple[str, ...] = ()  # output files not to download (glob patterns)


_ENV_PREFIX = "KGPU_"


def _coerce(name: str, raw: Any, kind: type) -> Any:
    if kind is tuple:
        items = [raw] if isinstance(raw, str) else raw
        if not isinstance(items, list | tuple) or not all(isinstance(x, str) for x in items):
            raise UsageError(f"Setting {name!r} must be a list of strings, got {raw!r}.")
        return tuple(items)
    try:
        if kind is bool:
            if isinstance(raw, bool):
                return raw
            text = str(raw).strip().lower()
            if text in ("1", "true", "yes", "on"):
                return True
            if text in ("0", "false", "no", "off"):
                return False
            raise ValueError(raw)
        return kind(raw)
    except (TypeError, ValueError):
        raise UsageError(f"Setting {name!r} has an invalid value: {raw!r} (expected {kind.__name__}).") from None


def _field_types() -> dict[str, type]:
    types = {
        "int": int,
        "float": float,
        "bool": bool,
        "str": str,
        "str | None": str,
        "int | None": int,
        "tuple[str, ...]": tuple,
    }
    return {f.name: types[str(f.type)] for f in fields(Settings)}


MAX_WARN_MARGIN_S = 600  # 10 min is enough to write a checkpoint of a model that fits on a T4


def default_warn_margin(time_limit_s: int) -> int:
    """10 min for long runs, a sixth of the limit for short ones (a 10 min test run is warned at 8 m 20 s)."""
    return min(MAX_WARN_MARGIN_S, time_limit_s // 6)


def read_project_file(root: Path) -> dict[str, Any]:
    kgpu_toml = root / "kgpu.toml"
    if kgpu_toml.is_file():
        with kgpu_toml.open("rb") as fh:
            return tomllib.load(fh)
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        with pyproject.open("rb") as fh:
            data = tomllib.load(fh)
        section = data.get("tool", {}).get("kgpu", {})
        return section if isinstance(section, dict) else {}
    return {}


def load_settings(root: Path, overrides: dict[str, Any] | None = None) -> Settings:
    types = _field_types()
    values: dict[str, Any] = {}
    for key, raw in read_project_file(root).items():
        if key not in types:
            raise UsageError(f"Unknown setting {key!r} in the project's kgpu settings.", f"Known: {', '.join(types)}")
        values[key] = _coerce(key, raw, types[key])
    for key, kind in types.items():
        if kind is tuple:
            continue  # see the module docstring
        raw = os.environ.get(_ENV_PREFIX + key.upper())
        if raw is not None:
            values[key] = _coerce(_ENV_PREFIX + key.upper(), raw, kind)
    for key, raw in (overrides or {}).items():
        if raw is not None:
            values[key] = _coerce(key, raw, types[key])
    settings = replace(Settings(), **values)
    if not 60 <= settings.time_limit_s <= KAGGLE_MAX_SESSION_S:
        raise UsageError("time limit must be between 1 minute and 12 hours (Kaggle's maximum).")
    if settings.warn_margin_s is None:
        settings = replace(settings, warn_margin_s=default_warn_margin(settings.time_limit_s))
    if not 0 <= (settings.warn_margin_s or 0) < settings.time_limit_s:
        raise UsageError("warn margin must be shorter than the time limit.")
    return settings


def parse_duration(text: str) -> int:
    """'90s', '45m', '2h', '1h30m' or plain seconds -> seconds."""
    total, number = 0, ""
    units = {"s": 1, "m": 60, "h": 3600}
    for ch in text.strip().lower():
        if ch.isdigit():
            number += ch
        elif ch in units and number:
            total += int(number) * units[ch]
            number = ""
        else:
            raise UsageError(f"Cannot read duration {text!r}.", "Examples: 90s, 45m, 2h, 1h30m.")
    if number:
        total += int(number)
    if total <= 0:
        raise UsageError(f"Duration {text!r} must be positive.")
    return total
