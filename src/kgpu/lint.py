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
BF16_MESSAGE = (
    "bfloat16 is emulated on T4 (slower than fp32); if this run trains in it, use fp16 autocast with GradScaler"
)
DATA_PARALLEL_MESSAGE = (
    "nn.DataParallel scales worse than DistributedDataParallel; call init_process_group and kgpu launches torchrun"
)
NO_AMP_MESSAGE = (
    "no mixed precision found: fp16 autocast trained 2.5-3.9x faster than fp32 on a T4 "
    "(torch.autocast('cuda', torch.float16) + GradScaler)"
)
_MIXED_PRECISION = re.compile(
    r"autocast|GradScaler|\bfp16\s*=\s*(?!False\b)|precision\s*=\s*[\"']?16|16-mixed|mixed_precision|\bfloat16\b|\.half\s*\("
)


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    message: str
    cell: int = 0  # notebooks: the code cell, counted from 1 like Jupyter's own cell order

    def __str__(self) -> str:
        where = f" (cell {self.cell})" if self.cell else f":{self.line}" if self.line else ""
        return f"{self.file}{where}: {self.message}"


_STATEMENT_START = {tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT}


def _blank(lines: list[str], start: tuple[int, int], end: tuple[int, int]) -> None:
    for row in range(start[0], end[0] + 1):
        line = lines[row - 1]
        left = start[1] if row == start[0] else 0
        right = end[1] if row == end[0] else len(line)
        lines[row - 1] = line[:left] + " " * (right - left) + line[right:]


def code_lines(source: str) -> list[str]:
    """The source with comments and docstrings (strings standing alone as a statement) blanked out. Other strings
    are kept: "bfloat16" in torch_dtype="bfloat16" counts, prose about it does not."""
    lines = source.splitlines()
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return lines  # not valid Python: check it as plain text
    previous = tokenize.NEWLINE
    for i, tok in enumerate(tokens):
        if tok.type == tokenize.COMMENT:
            _blank(lines, tok.start, (tok.start[0], len(lines[tok.start[0] - 1])))
            continue
        if tok.type == tokenize.STRING and previous in _STATEMENT_START:
            following = next((t.type for t in tokens[i + 1 :] if t.type != tokenize.COMMENT), tokenize.NEWLINE)
            if following in (tokenize.NEWLINE, tokenize.ENDMARKER):
                _blank(lines, tok.start, tok.end)
        if tok.type not in (tokenize.NL, tokenize.COMMENT):
            previous = tok.type
    return lines


def _source(path: Path) -> tuple[str, bool]:
    """-> (Python source, is a notebook). A notebook's code cells are joined with a marker line per cell."""
    text = path.read_text(encoding="utf-8")
    if path.suffix != ".ipynb":
        return text, False
    from kgpu.job.bootstrap import notebook_script  # one conversion, shared with the job

    return notebook_script(text), True


_CELL_MARK = re.compile(r"^# --- cell (\d+) ---$")


def lint(root: Path, files: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    trains = mixed = False
    first_training_file = ""
    for rel in files:
        if not rel.endswith((".py", ".ipynb")):
            continue
        try:
            source, notebook = _source(root / rel)
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        raw, lines, cell = source.splitlines(), code_lines(source), 0
        for number, line in enumerate(lines, start=1):
            mark = _CELL_MARK.match(raw[number - 1]) if notebook else None
            cell = int(mark.group(1)) if mark else cell
            where = {"line": 0, "cell": cell} if notebook else {"line": number}
            if _BF16.search(line):
                findings.append(Finding(rel, message=BF16_MESSAGE, **where))
            if _DATA_PARALLEL.search(line):
                findings.append(Finding(rel, message=DATA_PARALLEL_MESSAGE, **where))
            if _TRAINS.search(line) and not trains:
                trains, first_training_file = True, rel
            mixed = mixed or bool(_MIXED_PRECISION.search(line))
    if trains and not mixed:
        findings.append(Finding(first_training_file, 0, NO_AMP_MESSAGE))
    return findings
