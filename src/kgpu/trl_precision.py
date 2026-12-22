"""TRL 1.15 and newer stop at the first training step on a T4 with their default settings.

TRL's configs switch bf16 on unless fp16 is set, and its loss code then uses a multiplication that PyTorch only has for
newer GPUs: "gemm input type at::BFloat16 ... only supported for CUDA devices with compute capability 8.0 or higher"
(https://github.com/huggingface/trl/issues/7889, open on 2026-12-22). Measured on Kaggle's T4 with TRL 1.20.0
(research/raw/trl-precision-2026-12-22): SFT, DPO, KTO, GRPO and RLOO stop, the reward trainer trains, and TRL 1.14.2
trains. fp16=True trains when TRL loads the model or it is loaded in 4-bit. A model that the script loads itself, in
bf16 or fp16, also needs dtype=torch.float32: GradScaler refuses its gradients otherwise.

When the settings cannot be read from the code, nothing is reported.
"""

from __future__ import annotations

import contextlib
import re
import tomllib
from collections.abc import Iterable
from pathlib import Path

from kgpu.packing import pyproject_dependencies
from kgpu.reach import reach

TRAINERS = ("SFTTrainer", "DPOTrainer", "KTOTrainer", "GRPOTrainer", "RLOOTrainer")
FIRST_AFFECTED = (1, 15)
_PIN = re.compile(r"^\s*trl\s*(?:\[[^\]]*\])?\s*(==|~=|<=|<)\s*(\d+)\.(\d+)(\.\d+)?", re.IGNORECASE)
_IN_FILE = re.compile(r"^\s*[\"']?(fp16|bf16)[\"']?\s*[:=]\s*(\w+)", re.IGNORECASE | re.MULTILINE)
_OFF = {"false", "0", "no", "off", "none", "null"}


def _older_version(root: Path) -> bool:
    """Whether the project asks for a TRL release from before the problem."""
    lines: list[str] = []
    with contextlib.suppress(OSError, UnicodeDecodeError):
        lines += (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    with contextlib.suppress(OSError, tomllib.TOMLDecodeError):
        lines += pyproject_dependencies(root) or []
    for line in lines:
        pin = _PIN.match(line)
        if not pin:
            continue
        operator, version = pin[1], (int(pin[2]), int(pin[3]))
        if operator == "<" and version <= FIRST_AFFECTED:
            return True
        if operator in ("==", "<=") and version < FIRST_AFFECTED:
            return True
        if operator == "~=" and pin[4] and version < FIRST_AFFECTED:  # ~=1.14 allows 1.20, ~=1.14.0 does not
            return True
    return False


def _from_arguments(root: Path, args: list[str]) -> dict[str, bool]:
    """fp16 and bf16 as given on the command line, or in a config file that is named there."""
    found: dict[str, bool] = {}
    for position, arg in enumerate(args):
        name, equals, value = arg.partition("=")
        path = value or arg
        if path.endswith((".yaml", ".yml", ".json")):
            try:
                text = (root / path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            for key, setting in _IN_FILE.findall(text):
                found.setdefault(key.lower(), setting.lower() not in _OFF)
        elif name in ("--fp16", "--bf16"):
            following = args[position + 1] if position + 1 < len(args) else ""
            if not equals and not following.startswith("-"):
                value = following
            found[name[2:]] = value.lower() not in _OFF
    return found


def crash_warning(root: Path, files: Iterable[str], entry: str, args: list[str]) -> str | None:
    """What to tell the user when the script `entry` would train with bf16 in TRL, else None."""
    code = reach(root, files, entry)
    trainers = sorted(
        t for t in TRAINERS if any(c.startswith("trl.") and c.rsplit(".", 1)[-1] == t for c in code.calls)
    )
    if not trainers or any(c.startswith("unsloth.") for c in code.calls):
        return None
    chosen: dict[str, set[bool | None]] = {"fp16": set(), "bf16": set()}
    for name, value in code.switches:
        if name in chosen:
            chosen[name].add(value)
    for name, value in _from_arguments(root, args).items():
        chosen[name] = {value}
    if chosen["fp16"] - {False} or chosen["bf16"] - {True} or _older_version(root):
        return None
    config = trainers[0].replace("Trainer", "Config")
    return (
        f"TRL's {trainers[0]} uses bf16 by default, which stops with an error on a T4 (TRL 1.15 and newer, checked up "
        f"to 1.20): set fp16=True in {config}. If you load the model yourself and not in 4-bit, also load it with "
        "dtype=torch.float32"
    )
