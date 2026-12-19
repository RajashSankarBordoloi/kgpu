"""Warnings before a GPU run, from reading the code (never running it). They never block a run.

Each check is a measured effect on Kaggle's T4s (research 03, 2026-12-18):
- bf16: Turing has no bfloat16 tensor cores; bf16 matmul ran at ~2 TFLOPS vs ~21 for fp16, and bf16 autocast
  training ran at 0.5-0.7x the speed of plain fp32.
- nn.DataParallel: 87% scaling on two GPUs vs 92-96% for DistributedDataParallel (and DataParallel is slower
  still on models with more Python overhead: 6-41% behind DDP across our tests).
- no mixed precision: fp16 autocast trained 2.5-3.9x faster than fp32 on one T4.
"""

from __future__ import annotations

import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path

_BF16 = re.compile(r"\bbfloat16\b|\bbf16\b")
_DATA_PARALLEL = re.compile(r"(?<!Distributed)DataParallel\s*\(")
_TRAINS = re.compile(r"\.backward\s*\(|\bTrainer\s*\(|\.fit\s*\(")
BF16_MESSAGE = "bfloat16 is emulated on T4 (slower than fp32); use fp16 autocast with GradScaler"
DATA_PARALLEL_MESSAGE = (
    "nn.DataParallel scales worse than DistributedDataParallel; call init_process_group and kgpu launches torchrun"
)
NO_AMP_MESSAGE = (
    "no mixed precision found: fp16 autocast trained 2.5-3.9x faster than fp32 on a T4 "
    "(torch.autocast('cuda', torch.float16) + GradScaler)"
)
_MIXED_PRECISION = re.compile(
    r"autocast|GradScaler|\bfp16\s*=\s*True|precision\s*=\s*[\"']?16|16-mixed|mixed_precision|\bfloat16\b|\.half\s*\("
)


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: {self.message}" if self.line else f"{self.file}: {self.message}"


def code_lines(source: str) -> list[str]:
    """The source with comments blanked out (string contents kept: "bf16" in a config string counts)."""
    lines = source.splitlines()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                row, col = tok.start
                lines[row - 1] = lines[row - 1][:col]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass  # not valid Python: check it as plain text
    return lines


def lint(root: Path, files: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    trains = mixed = False
    first_training_file = ""
    for rel in files:
        if not rel.endswith(".py"):
            continue
        try:
            lines = code_lines((root / rel).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(lines, start=1):
            if _BF16.search(line):
                findings.append(Finding(rel, number, BF16_MESSAGE))
            if _DATA_PARALLEL.search(line):
                findings.append(Finding(rel, number, DATA_PARALLEL_MESSAGE))
            if _TRAINS.search(line) and not trains:
                trains, first_training_file = True, rel
            mixed = mixed or bool(_MIXED_PRECISION.search(line))
    if trains and not mixed:
        findings.append(Finding(first_training_file, 0, NO_AMP_MESSAGE))
    return findings
