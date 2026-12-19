"""Turn the job's GPU/CPU samples into diagnoses a user can act on, shared by every reporter.

Each rule is a condition that must hold without a break for a while, timed by the samples' own clock (so the
sampling interval does not matter). The effects behind them were measured on Kaggle's 2x T4 (research 03):
- one GPU busy, the other idle: the code runs one process; DDP on both GPUs trained about 1.8x faster;
- both GPUs idle while the program runs: the model or data never reached the GPU;
- low GPU use with the 4 CPUs saturated: the input pipeline is the limit (CPU image decoding topped out at about
  547 images/s, below what two T4s consume on ResNet-50);
- GPU memory almost full;
- the clock held down by the power cap: normal on T4 (98% of busy samples) and worth knowing once, not fixing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

IDLE_UTIL = 2.0  # % at or below which a GPU counts as idle
BUSY_UTIL = 30.0  # % at or above which a GPU counts as busy
STARVED_UTIL = 50.0  # mean GPU use below this, with the CPUs saturated, means the GPUs wait for data
SATURATED_CPU = 90.0  # % host CPU (all cores) counted as saturated
FULL_MEMORY = 0.95  # fraction of a GPU's memory in use
POWER_CAP_BIT = 0x4  # NVML clock-event reason: SW power cap (nvml.h)


@dataclass(frozen=True)
class Rule:
    key: str
    hold_s: float  # how long the condition must hold before it is reported
    level: str  # "warn": worth changing the code; "note": good to know


RULES = {
    r.key: r
    for r in (
        Rule("one_gpu_idle", 10, "warn"),
        Rule("no_gpu_use", 180, "warn"),
        Rule("input_bound", 30, "warn"),
        Rule("memory_full", 6, "warn"),
        Rule("power_capped", 30, "note"),
    )
}


@dataclass(frozen=True)
class Diagnosis:
    key: str
    level: str
    message: str


def _throttled(mask: Any, bit: int) -> bool:
    try:
        return bool((int(mask, 16) if isinstance(mask, str) else int(mask or 0)) & bit)
    except ValueError:
        return False


class Diagnoser:
    """Feed it every sample; it says which diagnoses hold now and which just started."""

    def __init__(self) -> None:
        self.mem_total: dict[int, float] = {}  # GPU index -> MiB, from the session event
        self.running = False  # between the program's start and its end: idle GPUs before that are expected
        self._since: dict[str, float] = {}  # key -> sample time the condition started holding
        self._messages: dict[str, str] = {}
        self._reported: set[str] = set()

    def session(self, gpus: list[dict[str, Any]]) -> None:
        self.mem_total = {int(g["index"]): float(g["mem_total_mib"]) for g in gpus if g.get("mem_total_mib")}

    def _conditions(self, sample: dict[str, Any]) -> dict[str, str]:
        gpus = sample.get("gpus") or []
        utils = [float(g.get("util") or 0.0) for g in gpus]
        found: dict[str, str] = {}
        if not utils:
            return found
        if len(utils) == 2 and max(utils) >= BUSY_UTIL and min(utils) <= IDLE_UTIL:
            found["one_gpu_idle"] = (
                "one GPU is idle: the program uses a single GPU (DistributedDataParallel would use both)"
            )
        if self.running and max(utils) <= IDLE_UTIL:
            found["no_gpu_use"] = (
                "neither GPU has been used for 3 minutes: is the model and data moved to the GPU (.to('cuda'))?"
            )
        cpu = sample.get("cpu")
        mean_util = sum(utils) / len(utils)
        if self.running and cpu is not None and cpu >= SATURATED_CPU and mean_util < STARVED_UTIL:
            found["input_bound"] = (
                f"GPUs are waiting for data (GPU use {mean_util:.0f}%, CPU {cpu:.0f}%): try DataLoader "
                "num_workers=4 and pin_memory=True, decode on the GPU, or pre-process the data once"
            )
        for g in gpus:
            total = self.mem_total.get(int(g.get("index", -1)))
            used = g.get("mem_used_mib")
            if total and used is not None and used / total >= FULL_MEMORY:
                found["memory_full"] = (
                    f"GPU {g.get('index')} memory is {used / total:.0%} full; PyTorch keeps freed memory cached, so "
                    "this may be fine, but on 'CUDA out of memory' lower the batch size or use fp16"
                )
                break
        busy = [g for g in gpus if float(g.get("util") or 0.0) >= BUSY_UTIL]
        if busy and all(_throttled(g.get("throttle"), POWER_CAP_BIT) for g in busy):
            found["power_capped"] = "the GPUs run at their 70 W power cap, which lowers clocks: normal for T4"
        return found

    def update(self, sample: dict[str, Any]) -> list[Diagnosis]:
        """-> the diagnoses that hold now (each has held for its rule's time)."""
        now = float(sample.get("t") or 0.0)
        conditions = self._conditions(sample)
        for key in list(self._since):
            if key not in conditions:
                del self._since[key]
        for key, message in conditions.items():
            self._since.setdefault(key, now)
            self._messages[key] = message
        return [
            Diagnosis(key, RULES[key].level, self._messages[key])
            for key, start in self._since.items()
            if now - start >= RULES[key].hold_s
        ]

    def new(self, sample: dict[str, Any]) -> list[Diagnosis]:
        """-> the diagnoses that hold now and were not reported before (each is reported once per run)."""
        fresh = [d for d in self.update(sample) if d.key not in self._reported]
        self._reported.update(d.key for d in fresh)
        return fresh
