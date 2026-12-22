import pytest

from kgpu.known_errors import advice

TORCHAO = "ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0"
UNSCALE = "NotImplementedError: \"_amp_foreach_non_finite_check_and_unscale_cuda\" not implemented for 'BFloat16'"
GEMM = "RuntimeError: gemm input type at::BFloat16 and output type float is only supported for CUDA devices with"


@pytest.mark.parametrize(
    ("error", "fix"),
    [
        (TORCHAO, "torchao>=0.16 to requirements.txt"),
        (GEMM, "fp16=True"),
        (UNSCALE, "dtype=torch.float32"),
        ("ValueError: Attempting to unscale FP16 gradients.", "dtype=torch.float32"),
    ],
)
def test_errors_seen_on_kaggle(error: str, fix: str) -> None:
    assert fix in (advice(f"step 1\nTraceback (most recent call last):\n{error}\n") or "")


def test_other_errors_get_no_advice() -> None:
    assert advice("KeyError: 'x'\n") is None
    assert advice(f"{TORCHAO}\n" + "training\n" * 5000 + "KeyError: 'x'\n") is None  # handled long before the end


def test_the_last_error_counts() -> None:
    assert "requirements.txt" in (advice(f"{GEMM}\nretrying\n{TORCHAO}\n") or "")
