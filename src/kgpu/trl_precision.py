"""TRL 1.15 and newer stop at the first training step on a T4 with their default settings.

TRL's configs switch bf16 on unless fp16 is set, and its loss code then uses a multiplication that PyTorch only has for
newer GPUs: "gemm input type at::BFloat16 ... only supported for CUDA devices with compute capability 8.0 or higher"
(https://github.com/huggingface/trl/issues/7889, open on 2026-12-22). Measured on Kaggle's T4 with TRL 1.20.0
(research/raw/trl-precision-2026-12-22): SFT (vision models too), DPO, KTO, GRPO, RLOO and Distillation stop, the reward
trainer trains, and TRL 1.14.2 trains. What decides is the type of the model's output layer:
- fp16=True trains when TRL loads the model, or with LoRA or 4-bit. A model that the script loads itself and trains in
  full must be float32, because GradScaler refuses bf16 and fp16 gradients.
- Distillation with fp16=True trains on 1.20.0; the issue reports that it did not on 1.17.
- bf16=False on its own is not enough for a model in bf16, also with LoRA or 4-bit.

When the settings cannot be read from the code, nothing is reported.
"""

from __future__ import annotations

import contextlib
import re
import tomllib
from collections.abc import Iterable
from pathlib import Path

from kgpu.packing import pyproject_dependencies
from kgpu.reach import Reach, reach

TRAINERS = ("SFTTrainer", "DPOTrainer", "KTOTrainer", "GRPOTrainer", "RLOOTrainer", "DistillationTrainer")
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
    if _older_version(root):
        return None
    config = trainers[0].replace("Trainer", "Config")
    loaded = _loaded_type(code)
    full = not _trains_adapters(code)
    if not (chosen["fp16"] - {False} or chosen["bf16"] - {True}):
        load = " and load the model with dtype=torch.float32" if loaded and full else ""
        return (
            f"TRL's {trainers[0]} uses bf16 by default, which stops with an error on a T4 (TRL 1.15 and newer, checked "
            f"up to 1.20): set fp16=True in {config}{load}"
        )
    if None in chosen["fp16"] | chosen["bf16"]:
        return None
    fp16 = True in chosen["fp16"]
    if loaded == "bf16" and not fp16 and not full:
        return (
            "the model is loaded in bf16, and with bf16=False alone TRL still stops with an error on a T4: also set "
            f"fp16=True in {config}"
        )
    if full and (loaded == "bf16" or (loaded == "fp16" and fp16)):
        also = "" if fp16 else f", and set fp16=True in {config}"
        return (
            f"the model is loaded in {loaded}, and training all of it then stops with an error on a T4: load it with "
            f"dtype=torch.float32{also} (with LoRA or 4-bit this is not needed)"
        )
    return None


def _trains_adapters(code: Reach) -> bool:
    """LoRA and similar, also on a quantized model: the trained weights are float32 whatever the model is."""
    named = {name for name, _ in code.switches}
    adapters = {"peft_config", "quantization_config", "load_in_4bit", "load_in_8bit"}
    return bool(named & adapters) or any(c.startswith("peft.") for c in code.calls)


def _loaded_type(code: Reach) -> str:
    """ "bf16" or "fp16" when the script loads a model and names that type, else ""."""
    if not any(c.startswith("transformers.AutoModel") and c.endswith(".from_pretrained") for c in code.calls):
        return ""
    types = {value.rsplit(".", 1)[-1] for name, value in code.options if name in ("dtype", "torch_dtype")}
    return {"bfloat16": "bf16", "float16": "fp16", "half": "fp16"}.get(types.pop(), "") if len(types) == 1 else ""
