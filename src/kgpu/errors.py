"""Error types. Each carries a plain message, an optional next step, and the process exit code."""

from __future__ import annotations


class KgpuError(Exception):
    """Base class for every error kgpu reports to the user."""

    exit_code = 1

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class JobFailedError(KgpuError):
    """The user's code ran on Kaggle and exited with an error."""

    exit_code = 1


class UsageError(KgpuError):
    """The command line or project setup is invalid."""

    exit_code = 2


class AuthError(KgpuError):
    """No usable Kaggle login."""

    exit_code = 3


class QuotaError(KgpuError):
    """Not enough GPU quota left for the request."""

    exit_code = 4


class KaggleRefusedError(KgpuError):
    """Kaggle refused the request (rate limit, concurrency limit, size limit, permissions)."""

    exit_code = 5

    def __init__(self, message: str, hint: str | None = None, status: int | None = None) -> None:
        super().__init__(message, hint)
        self.status = status  # HTTP status, when the refusal came as one


class TooManyRequestsError(KaggleRefusedError):
    """Kaggle limits how often an account may ask, over all its programs, and refuses the rest for some minutes."""

    def __init__(self, message: str, hint: str | None = None, retry_after_s: float | None = None) -> None:
        super().__init__(message, hint, status=429)
        self.retry_after_s = retry_after_s  # when Kaggle says how long to wait


class GpuSlotsBusyError(KaggleRefusedError):
    """Kaggle already runs the account's maximum of GPU batch sessions (2); it refuses, it does not queue."""


class NetworkError(KgpuError):
    """Kaggle could not be reached after retrying."""

    exit_code = 6


EXIT_NO_GPU = KaggleRefusedError.exit_code
"""Exit code when Kaggle started every attempt of a GPU run without its GPUs (documented with code 5)."""

EXIT_DETACHED = 130
"""Exit code after the user pressed Ctrl-C to detach from a running job (128 + SIGINT, shell convention)."""

EXIT_CUT_SHORT = 141
"""Exit code when the program that read the output ended first, as in `kgpu logs | head` (128 + SIGPIPE, shell
convention). The command did not get to its end: `kgpu run` may not have sent the run yet."""
