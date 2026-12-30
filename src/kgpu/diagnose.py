"""Turn the job's GPU/CPU samples into diagnoses a user can act on, shared by every reporter.

Each rule is a condition that must hold without a break for a while, timed by the samples' own clock (so the
sampling interval does not matter). The effects behind them were measured on Kaggle's 2x T4:
- one GPU busy, the other never used: the code runs one process; DDP on both GPUs trained about 1.8x faster. A GPU that
  was busy before has only finished its part, as with one program on each GPU: in 6 of 9 recorded runs with an idle
  GPU it was so, always before the 10 s were over;
- both GPUs idle while the program runs: the model or data never reached the GPU;
- low GPU use with the 4 CPUs saturated: the input pipeline is the limit (CPU image decoding topped out at about
  547 images/s, below what two T4s consume on ResNet-50);
- the program's own counts (job/usage.py): it trains in bf16 (slow on a T4, not on newer GPUs), or waits for data while
  the GPUs are mostly idle;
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
WAITING_SHARE = 0.5  # part of the time a program spends waiting for its next batch that counts as waiting for data
WAIT_WINDOW_S = 15.0  # the shortest stretch of data loading judged: starting the workers alone takes seconds
MIN_AUTOCASTS = 10  # fewer uses of a number format are a check at startup, not training
FULL_MEMORY = 0.95  # fraction of a GPU's memory in use


@dataclass(frozen=True)
class Rule:
    key: str
    hold_s: float  # how long the condition must hold before it is reported
    level: str  # "warn": worth changing the code


RULES = {
    r.key: r
    for r in (
        Rule("slow_format", 0, "warn"),  # counted by the program itself: nothing to wait for
        Rule("waits_for_data", 0, "warn"),  # already judged over a stretch of time
        Rule("one_gpu_idle", 10, "warn"),
        Rule("no_gpu_use", 180, "warn"),
        Rule("input_bound", 30, "warn"),
        Rule("memory_full", 6, "warn"),
    )
}


@dataclass(frozen=True)
class Diagnosis:
    key: str
    level: str
    message: str


def trains_in_bf16(usage: dict[str, Any]) -> bool:
    """From the counts of one program: is most of its training done in bf16? Autocast decides the format where the
    program uses it; otherwise the format of the trained parameters does."""
    autocast = {k: n for k, n in (usage.get("autocast") or {}).items() if k.startswith("cuda:")}
    if sum(autocast.values()) >= MIN_AUTOCASTS:
        return bool(2 * autocast.get("cuda:bfloat16", 0) > sum(autocast.values()))
    params = usage.get("params") or {}
    bf16: int = sum(n for k, n in params.items() if k.endswith(":bfloat16"))
    return not autocast and 2 * bf16 > sum(params.values())


class Diagnoser:
    """Feed it every sample; it says which diagnoses hold now and which just started."""

    def __init__(self) -> None:
        self.mem_total: dict[int, float] = {}  # GPU index -> MiB, from the session event
        self.t4 = True  # what a run has unless its session names other GPUs
        self.sweep = False  # an idle GPU is then one without an experiment left, not a program that uses only one
        self.running = False  # between the program's start and its end: idle GPUs before that are expected
        self.used: set[int] = set()  # the GPUs that have been busy at least once
        self._since: dict[str, float] = {}  # key -> sample time the condition started holding
        self._messages: dict[str, str] = {}
        self._reported: set[str] = set()
        self._bf16: list[str] = []  # who trains in bf16: "The program", or a sweep's experiments
        self._waiting = ""  # the message, while the program spends its time waiting for data
        self._loaded: dict[str, tuple[float, float]] = {}  # program -> (wait_s, span_s) when last judged
        self._busiest: list[float] = []  # per sample since the last counts: the use of the busier GPU

    def session(self, gpus: list[dict[str, Any]]) -> None:
        self.mem_total = {int(g["index"]): float(g["mem_total_mib"]) for g in gpus if g.get("mem_total_mib")}
        self.t4 = all("T4" in str(g.get("name") or "T4") for g in gpus)

    @property
    def _workers(self) -> str:
        """The machine with the T4s has 4 CPUs; others can have many more."""
        return "num_workers=4" if self.t4 else "with more num_workers"

    def _usage(self, records: list[dict[str, Any]]) -> None:
        """Judge what the programs counted since the last time (job/usage.py)."""
        for r in records:
            who = f"Experiment {r['experiment']}" if r.get("experiment") else "The program"
            if who not in self._bf16 and trains_in_bf16(r):
                self._bf16.append(who)
        shares = []
        for r in records:
            name = str(r.get("experiment") or "")
            wait, span = float(r.get("wait_s") or 0.0), float(r.get("span_s") or 0.0)
            if not span:
                continue
            if name not in self._loaded:  # training has started: judge from here on, not the idle start-up before it
                self._loaded[name] = (wait, span)
                self._busiest = []
                continue
            old_wait, old_span = self._loaded[name]
            if span - old_span < WAIT_WINDOW_S:
                continue
            self._loaded[name] = (wait, span)
            shares.append((wait - old_wait) / (span - old_span))
        if not shares:
            return
        use = sum(self._busiest) / len(self._busiest) if self._busiest else 100.0
        self._busiest = []
        self._waiting = ""
        if min(shares) >= WAITING_SHARE and use < STARVED_UTIL:
            self._waiting = (
                f"The program spends {min(shares):.0%} of its time waiting for data while the GPU is mostly idle "
                f"(GPU use {use:.0f}%): try DataLoader {self._workers} and pin_memory=True, decode on the GPU, or "
                "pre-process the data once"
            )

    def _conditions(self, sample: dict[str, Any]) -> dict[str, str]:
        gpus = sample.get("gpus") or []
        utils = [float(g.get("util") or 0.0) for g in gpus]
        found: dict[str, str] = {}
        if sample.get("usage"):
            self._usage(sample["usage"])
        if self._bf16 and self.t4:
            found["slow_format"] = (
                f"{' and '.join(self._bf16)} trained in bf16, which is slow on a T4: fp16 is several "
                "times faster (torch.autocast('cuda', torch.float16) with a GradScaler, or fp16=True in a Hugging Face "
                "Trainer)"
            )
        if self._waiting:
            found["waits_for_data"] = self._waiting
        if not utils:
            return found
        if self.running and not sample.get("usage"):  # the last sample with counts comes after the program's end
            self._busiest.append(max(utils))
        self.used.update(i for i, util in enumerate(utils) if util >= BUSY_UTIL)
        idle = sum(util <= IDLE_UTIL for util in utils)
        one_works = len(utils) > 1 and idle == len(utils) - 1 and max(utils) >= BUSY_UTIL
        if one_works and len(self.used) == 1 and not self.sweep:
            which, both = ("One GPU is", "both") if len(utils) == 2 else (f"{idle} of the {len(utils)} GPUs are", "all")
            found["one_gpu_idle"] = (
                f"{which} idle: the program uses a single GPU. To use {both}, train with DistributedDataParallel, "
                "or split the work into experiments for kgpu sweep"
            )
        if self.running and max(utils) <= IDLE_UTIL:
            none = {1: "The GPU has not", 2: "Neither GPU has"}.get(len(utils), f"None of the {len(utils)} GPUs has")
            found["no_gpu_use"] = (
                f"{none} been used for 3 minutes: is the model and data moved to the GPU (.to('cuda'))?"
            )
        cpu = sample.get("cpu")
        mean_util = sum(utils) / len(utils)
        starved = self.running and cpu is not None and cpu >= SATURATED_CPU and mean_util < STARVED_UTIL
        if starved and not self._waiting:  # the counts say it better
            found["input_bound"] = (
                f"GPUs are waiting for data (GPU use {mean_util:.0f}%, CPU {cpu:.0f}%): try DataLoader "
                f"{self._workers} and pin_memory=True, decode on the GPU, or pre-process the data once"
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
