"""Counts two things inside the user's PyTorch program on Kaggle: the number formats it trains in, and the time it
waits for data. Standard library only.

The job writes this file as `sitecustomize.py` into a folder at the front of the program's PYTHONPATH, so Python runs
it at startup and the program's own code stays unchanged. It wraps three PyTorch functions right after PyTorch
defines them. It starts no thread and uses no profiler: tracing with torch.profiler from a second thread crashed a
program that was exiting (seen on Kaggle, 2026-12-23). A problem in here must never reach the program, so every step of
its own is guarded, and the wrapped functions always run exactly as they would without it.

Each process writes its totals to <KGPU_USAGE_DIR>/<pid>.json, at most every few seconds and once at exit; the job
reads them (bootstrap.read_usage). Python runs only one sitecustomize, so this file also loads job/started.py.
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Callable, Mapping
from typing import Any

WRITE_EVERY_S = 5.0


def run_machine_sitecustomize() -> None:
    """Python runs only the first sitecustomize it finds, which is this file: run the one it hides, if any."""
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    for folder in sys.path:
        path = os.path.join(folder or os.curdir, "sitecustomize.py")
        if os.path.abspath(folder or os.curdir) == here or not os.path.isfile(path):
            continue
        spec = importlib.util.spec_from_file_location("_hidden_sitecustomize", path)
        if spec is not None and spec.loader is not None:
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
        return


def when_imported(actions: Mapping[str, Callable[[Any], None]]) -> None:
    """Pass each module named in `actions` to its function: now if it is imported already, else right after."""
    import importlib.util

    waiting = dict(actions)
    for name in [name for name in waiting if name in sys.modules]:
        waiting.pop(name)(sys.modules[name])

    class Finder:
        """Sees the import of each module once."""

        @staticmethod
        def find_spec(name: str, path: Any = None, target: Any = None) -> Any:
            act = waiting.pop(name, None)
            if act is None:
                return None
            spec = importlib.util.find_spec(name)  # the normal search: this name is no longer waiting
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module: Any) -> None:
                run(module)
                with contextlib.suppress(Exception):  # another version of it: leave it as it is
                    act(module)

            spec.loader.exec_module = exec_module  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, Finder)


def install(folder: str) -> None:
    import atexit
    import functools
    import json
    import time

    pid = os.getpid()
    clock = time.perf_counter
    autocast: dict[str, int] = {}  # "cuda:float16" -> times the program entered autocast with it
    params: dict[str, int] = {}  # "cuda:float32" -> how many numbers the optimizers train in it
    loader: dict[str, Any] = {"wait_s": 0.0, "span_s": 0.0, "batches": 0}  # span: first request to last answer
    state = {"first": 0.0, "written": 0.0}

    def write(force: bool = False) -> None:
        now = clock()
        if os.getpid() != pid or not (autocast or params or loader["batches"]):
            return  # a forked worker shares these totals but must not report them
        if not force and now - state["written"] < WRITE_EVERY_S:
            return
        state["written"] = now
        path = os.path.join(folder, f"{pid}.json")
        with open(path + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"autocast": autocast, "params": params, **loader}, fh)
        os.replace(path + ".tmp", path)  # the job never sees a half-written file

    def key(device: Any, dtype: Any) -> str:
        return f"{device}:{str(dtype).removeprefix('torch.')}"

    def wrap_autocast(module: Any) -> None:
        original = module.autocast.__enter__

        @functools.wraps(original)
        def __enter__(self: Any) -> Any:
            try:
                if self._enabled:
                    name = key(self.device, self.fast_dtype)
                    autocast[name] = autocast.get(name, 0) + 1
                    write()
            except Exception:
                pass
            return original(self)

        module.autocast.__enter__ = __enter__

    def wrap_optimizer(module: Any) -> None:
        original = module.Optimizer.add_param_group

        @functools.wraps(original)
        def add_param_group(self: Any, param_group: Any) -> Any:
            result = original(self, param_group)
            try:
                for param in self.param_groups[-1]["params"]:
                    name = key(param.device.type, param.dtype)
                    params[name] = params.get(name, 0) + param.numel()
                write(force=True)
            except Exception:
                pass
            return result

        module.Optimizer.add_param_group = add_param_group

    def wrap_loader(module: Any) -> None:
        original = module._BaseDataLoaderIter.__next__

        @functools.wraps(original)
        def __next__(self: Any) -> Any:
            start = clock()
            try:
                return original(self)
            finally:
                try:
                    end = clock()
                    state["first"] = state["first"] or start
                    loader["wait_s"] += end - start
                    loader["span_s"] = end - state["first"]
                    loader["batches"] += 1
                    write()
                except Exception:
                    pass

        module._BaseDataLoaderIter.__next__ = __next__

    waiting = {
        "torch.amp.autocast_mode": wrap_autocast,
        "torch.optim.optimizer": wrap_optimizer,
        "torch.utils.data.dataloader": wrap_loader,
    }

    def finish() -> None:
        with contextlib.suppress(Exception):
            write(force=True)

    when_imported(waiting)
    atexit.register(finish)


if __name__ == "sitecustomize":
    run_machine_sitecustomize()
    if os.environ.get("KGPU_USAGE_DIR"):
        with contextlib.suppress(Exception):
            install(os.environ["KGPU_USAGE_DIR"])
    if os.environ.get("KGPU_STARTED"):
        with contextlib.suppress(Exception):
            import kgpu_started  # type: ignore[import-not-found]  # job/started.py, next to this file on Kaggle

            kgpu_started.install(os.environ["KGPU_STARTED"], when_imported)
