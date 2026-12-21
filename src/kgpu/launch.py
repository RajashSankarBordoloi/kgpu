"""Decide how to start the user's program on Kaggle's 2x T4, by reading the code (never running it).

Rules (design decision 2, each checked against the framework's own source):
- the script sets up DistributedDataParallel itself (init_process_group)       -> torchrun, 2 processes
- Hugging Face Trainer or Accelerate: launched with plain python on 2 visible GPUs, Trainer wraps the model in
  nn.DataParallel (transformers trainer.py), measured 6-41% slower than DDP on Kaggle -> torchrun, 2 processes
- PyTorch Lightning: starts its own DDP worker processes (default strategy "ddp") -> plain python
- anything else: plain python; it sees both GPUs but likely uses one (the dashboard points this out)
`--gpus` overrides: 0 = CPU session, 1 = one process, 2 = torchrun only when the code is DDP-capable.
A notebook (.ipynb) runs its code cells in order with IPython, one process, so `!pip ...` and `%magic` lines work
as they do in Jupyter, and output streams live (job/bootstrap.py converts it).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from kgpu.errors import UsageError

GPUS_PER_SESSION = 2  # Kaggle's "GPU T4 x2"

_LIGHTNING = re.compile(r"^\s*(?:import|from)\s+(?:lightning|pytorch_lightning)\b", re.MULTILINE)
_DDP = re.compile(r"\binit_process_group\s*\(")
_HF_TRAINER = re.compile(r"\b(?:Seq2Seq)?Trainer\s*\(")
_TRANSFORMERS = re.compile(r"^\s*(?:import|from)\s+(?:transformers|trl)\b", re.MULTILINE)
_ACCELERATE = re.compile(r"\bAccelerator\s*\(")


@dataclass(frozen=True)
class LaunchPlan:
    gpu: bool
    launch: str  # "python" | "torchrun" | "ipython" (notebooks)
    nproc: int
    reason: str


def _sources(root: Path, files: tuple[str, ...]) -> str:
    texts = []
    for rel in files:
        if rel.endswith(".py"):
            try:
                texts.append((root / rel).read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
    return "\n".join(texts)


def plan_launch(root: Path, files: tuple[str, ...], gpus: int | None, entry: str = "") -> LaunchPlan:
    if gpus is not None and gpus not in (0, 1, 2):
        raise UsageError("--gpus must be 0 (CPU), 1 or 2.")
    if entry.endswith(".ipynb"):
        if gpus == 2:
            raise UsageError("A notebook runs as one process; for both GPUs, move the training code into a script.")
        cells = "its code cells run in order with IPython (`!` and `%` lines work)"
        return LaunchPlan(gpus != 0, "ipython", 1, f"notebook: {cells}" + (", CPU session" if gpus == 0 else ""))
    if gpus == 0:
        return LaunchPlan(False, "python", 1, "--gpus 0: CPU session (uses no GPU quota)")
    code = _sources(root, files)
    if _LIGHTNING.search(code):
        return LaunchPlan(True, "python", 1, "PyTorch Lightning starts its own multi-GPU workers")
    if _DDP.search(code):
        kind = "the code calls init_process_group (DistributedDataParallel)"
    elif _TRANSFORMERS.search(code) and _HF_TRAINER.search(code):
        kind = "Hugging Face Trainer (launched this way it uses DDP instead of the slower DataParallel)"
    elif _ACCELERATE.search(code):
        kind = "Hugging Face Accelerate"
    else:
        kind = ""
    if kind and gpus != 1:
        return LaunchPlan(True, "torchrun", GPUS_PER_SESSION, f"torchrun on both GPUs: {kind}")
    if kind:
        return LaunchPlan(True, "python", 1, f"--gpus 1: one process although {kind}")
    if gpus == 2:
        return LaunchPlan(
            True, "python", 1, "--gpus 2, but the code has no multi-GPU setup: running it once (both GPUs visible)"
        )
    return LaunchPlan(True, "python", 1, "single process; add DistributedDataParallel to use both GPUs")


def plan_sweep(root: Path, files: tuple[str, ...], gpu: bool) -> LaunchPlan:
    """Two experiments in one session: each is one process on its own T4 (or on CPU with --gpus 0). Never torchrun."""
    if not gpu:
        return LaunchPlan(False, "sweep", 2, "sweep, --gpus 0: two experiments on CPU (uses no GPU quota)")
    return LaunchPlan(True, "sweep", GPUS_PER_SESSION, "sweep: two single-GPU experiments, one T4 each")
