"""Settings, and where each value comes from.

Precedence, highest first (clig.dev): command-line flags > KGPU_* environment variables > project file
(kgpu.toml, or [tool.kgpu] in pyproject.toml) > built-in defaults. Every default lives here, with its reason.
List settings (`data`) come from flags or the project file only: KGPU_DATA is the variable a job reads its input
path from, so the same name must not also configure the client.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from kgpu.errors import UsageError

KAGGLE_MAX_SESSION_S = 12 * 3600  # Kaggle's documented limit for CPU and GPU sessions


def _setting(default: Any, doc: str, example: Any = None) -> Any:
    """A setting with its one-line description (and, when it has no default, an example value): shown in the
    kgpu.toml that `kgpu init` writes."""
    return field(default=default, metadata={"doc": doc, "example": example})


@dataclass(frozen=True)
class Settings:
    # Reasons for defaults that are not obvious: sample_interval_s follows btop/k9s practice and cost little in the
    # measurements on Kaggle; min_quota_s is about the shortest run that does useful work after start-up.
    time_limit_s: int = _setting(KAGGLE_MAX_SESSION_S, "seconds before Kaggle stops the run (at most 43200, 12 h); "
                                 "guards the weekly quota against a hung script")  # fmt: skip
    warn_margin_s: int | None = _setting(None, "seconds the program gets to save and stop, from the signal (SIGTERM) "
                                         "until kgpu ends it; unset: a sixth of the limit, at most "
                                         "600", 300)  # fmt: skip
    sample_interval_s: float = _setting(2.0, "seconds between GPU/CPU samples for the dashboard")
    internet: bool = _setting(True, "internet in the job (pip installs, Hugging Face downloads); needs a "
                              "phone-verified Kaggle account")  # fmt: skip
    accelerator: str | None = _setting(None, "a GPU that a competition lends you, by Kaggle's name for it; needs the "
                                       "competition in `data` (unset: Kaggle's two T4s)",
                                       "NvidiaRtxPro6000")  # fmt: skip
    install_requirements: bool = _setting(True, "install the project's requirements.txt and the dependencies "
                                          "pyproject.toml lists, in the job before the program starts")  # fmt: skip
    send: tuple[str, ...] = _setting((), 'what goes to Kaggle, if not the whole project: folders, files and patterns; '
                                     'a "!" leaves something out, e.g. ["!notes"]; `kgpu files` shows the '
                                     "result")  # fmt: skip
    outputs_dir: str = _setting("outputs", "where results are downloaded: a folder of the project; each run gets its "
                               "own in it, e.g. outputs/12-train/")  # fmt: skip
    state_dir: str = _setting(".kgpu", "this project's run records and upload cache")
    notebook: str | None = _setting(None, "Kaggle notebook name; unset: kgpu-<project folder name>", "kgpu-my-model")
    min_quota_s: int = _setting(600, "refuse a GPU run when less GPU quota than this (seconds) is left")
    gpu_retries: int = _setting(2, "times a GPU run re-queues itself when Kaggle starts it without its GPUs "
                                "(0: stop and report)")  # fmt: skip
    lint: bool = _setting(True, "warn about files that are not sent and code that is slow on a T4, before a run "
                          "and (in PyTorch programs) while it trains; say when programs that your script "
                          "started have failed")  # fmt: skip
    data: tuple[str, ...] = _setting((), "inputs, like --data: local folders, owner/dataset, competition:<slug>, "
                                     "model:<owner>/<model>/<framework>/<variation>[/<version>]")  # fmt: skip
    pull: tuple[str, ...] = _setting((), 'output files to download, like --pull (glob patterns, e.g. "*.pt"); '
                                     "empty: all")  # fmt: skip
    exclude: tuple[str, ...] = _setting((), "output files not to download, like --exclude (glob patterns)")
    secrets: tuple[str, ...] = _setting((), "names of Kaggle Secrets (e.g. HF_TOKEN) to pass to the program as "
                                        "environment variables; attach each to the notebook on kaggle.com")  # fmt: skip
    shell_idle_s: int = _setting(1200, "kgpu shell stops its session after this many seconds without input (an "
                                 "open session uses quota)")  # fmt: skip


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


MAX_GPU_RETRIES = 5  # a bound, so a setting can never make a run re-queue itself for long
MAX_WARN_MARGIN_S = 600  # 10 min is enough to write a checkpoint of a model that fits on a T4


def default_warn_margin(time_limit_s: int) -> int:
    """10 min for long runs, a sixth of the limit for short ones (a 10 min test run is warned at 8 m 20 s)."""
    return min(MAX_WARN_MARGIN_S, time_limit_s // 6)


_T4 = re.compile(r"(nvidia)?(tesla)?t4(x2)?", re.IGNORECASE)


def lent_gpu(name: str | None) -> str | None:
    """The --accelerator as Kaggle calls it, or None if it means the T4s of every normal run. Kaggle has no list of
    valid names to compare with, and takes any: the job checks what it got."""
    name = (name or "").strip()
    if not name or _T4.fullmatch(name):
        return None
    if name.lower().startswith("tpu"):
        raise UsageError(f"kgpu runs on GPUs, not on a TPU ({name}).")
    if not re.fullmatch(r"[A-Za-z0-9]+", name):
        raise UsageError(f"{name!r} is not a name that Kaggle uses for a GPU.", "They look like this: NvidiaRtxPro6000")
    return name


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
    if not 0 <= settings.gpu_retries <= MAX_GPU_RETRIES:
        raise UsageError(f"gpu_retries must be between 0 and {MAX_GPU_RETRIES}.")
    return replace(settings, accelerator=lent_gpu(settings.accelerator))


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, tuple):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return repr(value)


def settings_template() -> str:
    """A kgpu.toml listing every setting, commented out at its default, with its description (`kgpu init`)."""
    lines = [
        "# kgpu settings for this project. All optional: uncomment a line to change a default.",
        "# Precedence: command-line flags > KGPU_* environment variables > this file > defaults.",
    ]
    for f in fields(Settings):
        lines += ["", f"# {f.metadata['doc']}"]
        value = f.default if f.default is not None else f.metadata["example"]
        lines.append(f"# {f.name} = {_toml_value(value)}")
    return "\n".join(lines) + "\n"


_PART = re.compile(r"(\d+(?:\.\d+)?)\s*(h|hrs?|hours?|m|mins?|minutes?|s|secs?|seconds?)(?![a-z])\s*")
_SECONDS = {"h": 3600, "m": 60, "s": 1}


def parse_duration(text: str) -> int:
    """'2h', '45m', '1h30m', '1.5 hours', '1:30:00' -> seconds. A bare number is refused: 90 could be meant as
    minutes, and taken as seconds it would stop the run after a minute and a half."""
    given = text.strip().lower()
    examples = "Examples: 45m, 2h, 1h30m."
    if re.fullmatch(r"\d+(\.\d+)?", given):
        raise UsageError(f"{given} what? Write {given}m for minutes, or {given}s for seconds.", examples)
    if clock := re.fullmatch(r"(\d+):([0-5]\d):([0-5]\d)", given):
        total = float(int(clock[1]) * 3600 + int(clock[2]) * 60 + int(clock[3]))
    else:
        total, at = 0.0, 0
        while part := _PART.match(given, at):
            total, at = total + float(part[1]) * _SECONDS[part[2][0]], part.end()
        if at != len(given) or not at:
            raise UsageError(f"Cannot read the time {text!r}.", examples)
    if total < 1:
        raise UsageError(f"The time {text!r} must be longer than nothing.", examples)
    return round(total)
