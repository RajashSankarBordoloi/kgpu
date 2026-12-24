"""`kgpu.Checkpointer`: save training state safely and resume it, inside or outside a kgpu job.

    ckpt = kgpu.Checkpointer(every="30m")
    start = ckpt.load_latest(model=model, optimizer=opt, scaler=scaler)  # 0 when there is nothing to resume
    for step in range(start, total):
        ...
        if ckpt.due(step):                      # every 30 min, and as soon as the time limit is near
            ckpt.save(step, model=model, optimizer=opt, scaler=scaler)
        if ckpt.should_stop():                  # time limit near: stop cleanly after the save above
            break

- Saves are atomic (temporary file, fsync, rename): a session killed mid-save never leaves a broken checkpoint.
- Only rank 0 writes; under DistributedDataParallel every rank must call due()/should_stop() at the same point,
  because they agree across ranks through one small all-reduce.
- Model wrappers (DistributedDataParallel, DataParallel, torch.compile) are unwrapped, so checkpoints load into a
  plain model too. RNG states (Python, NumPy, torch CPU and CUDA) are saved and restored.
- Inside a kgpu job checkpoints go to the run's outputs, so Kaggle keeps them even when the session is killed;
  `load_latest` also looks in the previous run's outputs when a chained run sets KGPU_RESUME_DIR.

torch is imported only when a checkpoint is saved or loaded; standard library otherwise.
"""

from __future__ import annotations

import contextlib
import os
import random
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any

from kgpu.protocol import CHECKPOINT_DIRNAME, CHECKPOINT_NAME, Env, checkpoint_name, list_checkpoints

_UNITS = {"s": 1, "m": 60, "h": 3600}


def _seconds(every: str | float) -> float:
    if isinstance(every, (int, float)):
        return float(every)
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*", every.lower())
    if not match:
        raise ValueError(f"cannot read interval {every!r}; examples: 600, '30m', '1h'")
    return float(match.group(1)) * _UNITS[match.group(2) or "s"]


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _unwrap(model: Any) -> Any:
    while True:
        inner = getattr(model, "module", None) or getattr(model, "_orig_mod", None)
        if inner is None:
            return model
        model = inner


def _rng_state() -> dict[str, Any]:
    import torch

    state: dict[str, Any] = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if "numpy" in sys.modules:
        state["numpy"] = sys.modules["numpy"].random.get_state()
    return state


def _set_rng_state(state: dict[str, Any]) -> None:
    import torch

    if "python" in state:
        random.setstate(state["python"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])
    if "numpy" in state and "numpy" in sys.modules:
        sys.modules["numpy"].random.set_state(state["numpy"])


def _step_of(path: Path) -> int:
    match = CHECKPOINT_NAME.match(path.name)
    return int(match.group(1)) if match else -1


class Checkpointer:
    def __init__(self, directory: str | os.PathLike[str] | None = None, every: str | float = "30m", keep: int = 2):
        if directory is None:
            base = os.environ.get(Env.OUTPUT_DIR) or os.getcwd()
            directory = os.path.join(base, CHECKPOINT_DIRNAME)
        self.directory = Path(directory)
        self.every_s = _seconds(every)
        if keep < 1:
            raise ValueError("keep must be at least 1")
        self.keep = keep
        self._last_save = time.monotonic()
        deadline = os.environ.get(Env.DEADLINE)
        self._deadline = float(deadline) if deadline else None
        self._signalled = False
        self._previous_handler: Any = None
        self._install_sigterm_flag()

    # -- stop / save decisions ---------------------------------------------------------------------------------

    def _install_sigterm_flag(self) -> None:
        """Remember SIGTERM (sent by kgpu before the time limit) instead of dying, then defer to any earlier
        handler the program installed itself. Only possible from the main thread."""
        try:
            self._previous_handler = signal.signal(signal.SIGTERM, self._on_sigterm)
        except ValueError:  # not the main thread
            self._previous_handler = None

    def _on_sigterm(self, signum: int, frame: Any) -> None:
        self._signalled = True
        if callable(self._previous_handler):
            self._previous_handler(signum, frame)

    def _local_stop(self) -> bool:
        return self._signalled or (self._deadline is not None and time.time() >= self._deadline)

    def _agree(self, flag: bool) -> bool:
        """True on every rank if it is true on any rank (one tiny all-reduce under torch.distributed)."""
        dist = sys.modules.get("torch.distributed")
        if dist is None or not dist.is_available() or not dist.is_initialized():
            return flag
        import torch

        device = "cuda" if dist.get_backend() == "nccl" else "cpu"
        value = torch.tensor([1 if flag else 0], device=device)
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return bool(value.item())

    def should_stop(self) -> bool:
        """The time limit is near (or kgpu sent SIGTERM): save and stop now."""
        stop = self._agree(self._local_stop())
        if stop and (note := os.environ.get(Env.STOP_NOTE)):  # so kgpu need not guess why the program ended
            with contextlib.suppress(OSError):
                Path(note).touch()
        return stop

    def due(self, step: int | None = None) -> bool:
        """A save is due: the interval passed, or the time limit is near."""
        local = self._local_stop() or time.monotonic() - self._last_save >= self.every_s
        return self._agree(local)

    # -- save / load ------------------------------------------------------------------------------------------

    def save(self, step: int, *, model: Any = None, optimizer: Any = None, scheduler: Any = None,
             scaler: Any = None, **extra: Any) -> Path | None:  # fmt: skip
        """Write ckpt-<step>.pt atomically (rank 0 only) and keep the newest `keep`. -> path, or None off rank 0."""
        self._last_save = time.monotonic()
        if _rank() != 0:
            return None
        import torch

        state: dict[str, Any] = {"step": int(step), "time": time.time(), "rng": _rng_state(), "extra": extra}
        for key, obj in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)):
            if obj is not None:
                state[key] = (_unwrap(obj) if key == "model" else obj).state_dict()
        self.directory.mkdir(parents=True, exist_ok=True)
        final = self.directory / checkpoint_name(step)
        tmp = final.with_name(final.name + ".tmp")
        with open(tmp, "wb") as fh:
            torch.save(state, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, final)
        self._prune()
        return final

    def _prune(self) -> None:
        for old in self._list(self.directory)[: -self.keep]:
            old.unlink(missing_ok=True)

    @staticmethod
    def _list(directory: Path) -> list[Path]:
        return [directory / name for name in list_checkpoints(str(directory))]

    def candidates(self) -> list[Path]:
        """Checkpoints to resume from, newest step last: this run's folder and the previous chained run's."""
        dirs = [self.directory]
        resume = os.environ.get(Env.RESUME_DIR)
        if resume:
            dirs += [Path(resume) / CHECKPOINT_DIRNAME, Path(resume)]
        found = {p.resolve(): p for d in dirs for p in self._list(d)}
        return sorted(found.values(), key=_step_of)

    def load_latest(self, *, model: Any = None, optimizer: Any = None, scheduler: Any = None,
                    scaler: Any = None, map_location: Any = "cpu") -> int:  # fmt: skip
        """Restore the newest checkpoint into the given objects. -> the step to continue from (0 if none).

        Every rank loads (each needs the weights). A file that cannot be read is skipped for the next newest."""
        import torch

        for path in reversed(self.candidates()):
            try:
                state = torch.load(path, map_location=map_location, weights_only=False)
            except Exception as exc:  # a damaged file must not stop the run from starting
                print(f"kgpu: skipping unreadable checkpoint {path}: {exc}", file=sys.stderr, flush=True)
                continue
            for key, obj in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)):
                if obj is not None and key in state:
                    (_unwrap(obj) if key == "model" else obj).load_state_dict(state[key])
            if state.get("rng"):
                _set_rng_state(state["rng"])
            self.extra = state.get("extra", {})
            if _rank() == 0:
                print(f"kgpu: resumed from {path} (step {state['step']})", file=sys.stderr, flush=True)
            return int(state["step"]) + 1
        self.extra = {}
        return 0
