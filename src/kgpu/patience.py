"""A run on Kaggle goes on when kgpu cannot ask about it: the laptop slept, the Wi-Fi changed, or Kaggle got too many
requests from the account. So a command that follows one waits and asks again instead of giving up."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

from kgpu.errors import KgpuError, NetworkError, TooManyRequestsError

T = TypeVar("T")

LIMIT_S = 3600.0  # after an hour without an answer, stop and say how to come back
LONGEST_WAIT_S = 30.0
# Asking often is what Kaggle refuses then, so ask rarely.
LIMITED_FIRST_WAIT_S = 30.0
LIMITED_LONGEST_WAIT_S = 300.0


class Patience:
    def __init__(self, tell: Callable[[float | None, bool], None] | None = None, limit_s: float = LIMIT_S) -> None:
        """`tell` gets the seconds without an answer each time Kaggle is asked in vain, and None when it answers
        again; and whether the reason is (or was) too many requests, not the connection."""
        self._tell = tell or (lambda _seconds, _limited: None)
        self._limit_s = limit_s
        self._since: float | None = None
        self._wait_s = 1.0
        self._limited = False

    def lost(self, error: NetworkError | TooManyRequestsError) -> None:
        """Wait a little before the next try, or raise the error when it has taken too long."""
        now = time.monotonic()
        if self._since is None:
            self._since, self._wait_s = now, 1.0
        if now - self._since >= self._limit_s:
            raise error
        self._limited = isinstance(error, TooManyRequestsError)
        self._tell(now - self._since, self._limited)
        wait_s = min(LONGEST_WAIT_S, self._wait_s)
        if isinstance(error, TooManyRequestsError):
            wait_s = min(LIMITED_LONGEST_WAIT_S, max(LIMITED_FIRST_WAIT_S, self._wait_s))
            wait_s = min(LIMIT_S, max(wait_s, error.retry_after_s or 0.0))
        time.sleep(wait_s)
        self._wait_s = 2 * wait_s

    def back(self) -> None:
        if self._since is not None:
            self._since = None
            self._tell(None, self._limited)

    def ask(
        self, question: Callable[[], T], waits_for: tuple[type[KgpuError], ...] = (NetworkError, TooManyRequestsError)
    ) -> T:
        """The answer to `question`, asked again until there is one."""
        while True:
            try:
                answer = question()
            except (NetworkError, TooManyRequestsError) as exc:
                if not isinstance(exc, waits_for):
                    raise
                self.lost(exc)
                continue
            self.back()
            return answer
