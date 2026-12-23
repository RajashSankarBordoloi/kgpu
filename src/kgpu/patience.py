"""A run on Kaggle goes on when the connection to it is lost: the laptop slept, the Wi-Fi changed. So a command that
follows one waits for the connection instead of giving up."""

from __future__ import annotations

import time
from collections.abc import Callable

from kgpu.errors import NetworkError

LIMIT_S = 3600.0  # after an hour without a connection, stop and say how to come back
LONGEST_WAIT_S = 30.0


class Patience:
    def __init__(self, tell: Callable[[float | None], None] | None = None, limit_s: float = LIMIT_S) -> None:
        """`tell` gets the seconds without a connection each time it is tried in vain, and None when it is back."""
        self._tell = tell or (lambda _seconds: None)
        self._limit_s = limit_s
        self._since: float | None = None
        self._wait_s = 1.0

    def lost(self, error: NetworkError) -> None:
        """Wait a little before the next try, or raise the error when it has taken too long."""
        now = time.monotonic()
        if self._since is None:
            self._since, self._wait_s = now, 1.0
        if now - self._since >= self._limit_s:
            raise error
        self._tell(now - self._since)
        time.sleep(self._wait_s)
        self._wait_s = min(LONGEST_WAIT_S, 2 * self._wait_s)

    def back(self) -> None:
        if self._since is not None:
            self._since = None
            self._tell(None)
