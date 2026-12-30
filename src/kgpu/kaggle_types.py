"""What Kaggle's answers become in kgpu. Apart from kaggle_client.py, so that commands which only show saved runs do not
load the network libraries: they take longer to load than everything else together."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from kgpu.protocol import DEFAULT_ACCELERATOR

TERMINAL_STATES = frozenset({"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"})


@dataclass(frozen=True)
class Quota:
    used: timedelta
    allowed: timedelta
    reserved: timedelta  # held by currently running sessions
    refresh_at: datetime  # timezone-aware, UTC

    @property
    def remaining(self) -> timedelta:
        return max(timedelta(0), self.allowed - self.used)


@dataclass(frozen=True)
class KernelRef:
    owner: str
    slug: str

    def __str__(self) -> str:
        return f"{self.owner}/{self.slug}"

    @property
    def url(self) -> str:
        return f"https://www.kaggle.com/code/{self.owner}/{self.slug}"


@dataclass(frozen=True)
class PushSpec:
    """Everything needed to save and run one version of a script notebook."""

    ref: KernelRef
    code: str
    gpu: bool
    internet: bool = True
    timeout_s: int | None = None
    dataset_sources: list[str] = field(default_factory=list)
    kernel_sources: list[str] = field(default_factory=list)
    competition_sources: list[str] = field(default_factory=list)
    model_sources: list[str] = field(default_factory=list)
    accelerator: str = DEFAULT_ACCELERATOR  # Kaggle's name of the GPU; it does not reject one that it does not honour
    docker_image: str | None = None  # pin an exact image (used within a chain)


@dataclass(frozen=True)
class LogLine:
    index: int  # position in the session's log stream, starting at 0
    stream: str  # "stdout" or "stderr"
    text: str
    time: float | None  # seconds since session start, when Kaggle provides it


@dataclass(frozen=True)
class OwnItem:
    kind: str  # "notebook" | "dataset"
    ref: str  # owner/slug
    updated: str  # YYYY-MM-DD, or "" when Kaggle did not say
    size_bytes: int | None  # datasets only
