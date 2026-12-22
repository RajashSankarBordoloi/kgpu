"""What to change when a run stopped on an error that Kaggle's machines cause for many projects.

Looked up in the program's own output after it failed, so it cannot be a false alarm the way a warning before the run
can, and it stays silent once Kaggle or the library fixes the cause. Each entry was seen on Kaggle and its fix was run
there (research/raw/trl-precision-2026-12-22).
"""

from __future__ import annotations

FLOAT32 = "load the model with dtype=torch.float32: fp16=True keeps the weights in float32 and computes in fp16"
KNOWN_ERRORS = (
    (
        "Found an incompatible version of torchao",
        "Kaggle's machines come with a torchao that is too old for their peft (seen 2026-12-23), which stops LoRA: add "
        "the line torchao>=0.16 to requirements.txt",
    ),
    (
        "gemm input type at::BFloat16",
        "TRL's bf16 does not work on a T4: set fp16=True in the trainer's config, and if you load the model yourself "
        "without LoRA or 4-bit, load it with dtype=torch.float32",
    ),
    ("\"_amp_foreach_non_finite_check_and_unscale_cuda\" not implemented for 'BFloat16'", FLOAT32),
    ("Attempting to unscale FP16 gradients", FLOAT32),
)
TAIL = 20_000  # characters: the error that ended the program is at the end of its output


def advice(log_text: str) -> str | None:
    """What to change, for the last known error in the output of a program that failed."""
    end = log_text[-TAIL:]
    found = [(end.rfind(text), fix) for text, fix in KNOWN_ERRORS if text in end]
    return max(found)[1] if found else None
