"""Notes which Python programs the user's program starts on Kaggle, and which of them fail. Standard library only.

A script can start others, for example one on each GPU, and end without an error although they crashed. If it also
keeps their output to itself, nothing in the log shows it. So every Python process of the run notes its name when it
starts and its error when it ends with one. The process that started it notes its exit code, which also shows a
program that was killed or left with sys.exit(1).

Only what the script starts with `subprocess` has an exit code here, and `python -c` is left out: libraries use it to
try something that may fail. A program that its own starter stopped has not failed. As in job/usage.py, which loads
this file, a problem in here must never reach the program: it only reads what Python and `subprocess` know anyway.

The notes are lines of JSON in the file KGPU_STARTED: {pid, t, and program + ppid | error | exit}.
The job reads them (bootstrap.read_started).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping
from typing import Any

LONGEST_ERROR = 300


def program_name() -> str:
    """What Python runs, as it was written: "arm/dot.py", "pip" for `python -m pip`; "" for `python -c`."""
    name = (getattr(sys, "argv", None) or [""])[0]
    if name == "-m":  # Python knows the module's file only later
        given = getattr(sys, "orig_argv", [])  # since Python 3.10
        name = given[given.index("-m") + 1] if "-m" in given[:-1] else "python -m"
    return "" if name == "-c" else name


def install(path: str, when_imported: Callable[[Mapping[str, Callable[[Any], None]]], None]) -> None:
    import atexit
    import functools
    import json
    import signal
    import time

    def note(pid: int, **what: Any) -> None:
        try:
            line = json.dumps({"pid": pid, "t": round(time.time(), 2), **what}) + "\n"
            # One write to the end of the file: Linux, where the job runs, keeps the lines of processes that write at
            # the same time apart (none of 36,000 was lost on Kaggle). Windows does not: there they can overwrite each
            # other, which matters only to tests.
            file = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(file, line.encode())
            finally:
                os.close(file)
        except Exception:
            pass

    def finish() -> None:
        error = getattr(sys, "last_value", None)  # set by Python when an error ends the program
        if isinstance(error, Exception):  # not KeyboardInterrupt: somebody stopped it
            try:
                text = " ".join(str(error).split())
            except Exception:
                text = ""
            kind = type(error).__name__
            note(os.getpid(), error=(f"{kind}: {text}" if text else kind)[:LONGEST_ERROR])

    def watch(subprocess: Any) -> None:
        class_ = subprocess.Popen

        def look(process: Any) -> None:
            """Note the exit code the first time it is known."""
            code = getattr(process, "returncode", None)
            if code is not None and "_kgpu_ended" not in process.__dict__:
                process.__dict__["_kgpu_ended"] = True
                if code != 0 and "_kgpu_stopped" not in process.__dict__:
                    note(process.pid, exit=code)

        def looks_after(name: str) -> None:
            original = getattr(class_, name)

            @functools.wraps(original)
            def method(self: Any, *args: Any, **kwargs: Any) -> Any:
                try:
                    return original(self, *args, **kwargs)
                finally:
                    look(self)

            setattr(class_, name, method)

        def stops(name: str) -> None:
            original = getattr(class_, name)

            @functools.wraps(original)
            def method(self: Any, *args: Any, **kwargs: Any) -> Any:
                sent = args[0] if args else kwargs.get("sig", signal.SIGTERM)
                ending = (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGKILL", signal.SIGTERM))
                if sent in ending and self.poll() is None:  # it still runs, so what ends it now is this
                    self.__dict__["_kgpu_stopped"] = True
                return original(self, *args, **kwargs)

            setattr(class_, name, method)

        for name in ("poll", "wait"):  # run(), call(), communicate() and `with` go through these
            looks_after(name)
        for name in ("send_signal", "terminate", "kill"):
            stops(name)

    program = program_name()
    if program:
        note(os.getpid(), program=program, ppid=os.getppid())
        atexit.register(finish)
    when_imported({"subprocess": watch})
