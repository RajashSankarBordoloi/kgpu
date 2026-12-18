"""kgpu job bootstrap: runs ON Kaggle, as the body of every pushed script. Standard library only.

The client generates the pushed script as: config, payload and runtime constants, then kgpu/protocol.py, then
this file. Names such as EVENT_PREFIX, EventType, Env and JobPaths come from protocol.py.
What it does, in order:
 1. prints a `session` event (Kaggle session id, granted hardware, image identity);
 2. unpacks the project into /kaggle/working (so relative reads and writes behave as they do locally);
 3. installs requirements.txt if the project has one;
 4. samples GPU/CPU/RAM every few seconds into `sample` events (also a heartbeat for the log stream);
 5. runs the user's command as a child process (plain python, or torchrun for multi-GPU);
 6. sends the child SIGTERM shortly before the time limit (Kaggle itself kills with no signal) and exposes the
    deadline as KGPU_DEADLINE so training code can checkpoint and stop cleanly;
 7. writes kgpu_manifest.json (provenance) and a `done` event, and exits with the child's exit code.

Every event is one stdout line in the format defined in protocol.py.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import os
import posixpath
import re
import signal
import subprocess
import sys
import threading
import time
import zipfile
from typing import Any

try:  # names from kgpu/protocol.py, which the client prepends to this script
    EVENT_PREFIX, SCHEMA_VERSION, EventType, Env, JobPaths  # noqa: B018
except NameError:  # pragma: no cover - imported as a module (tests, type checking)
    from kgpu.protocol import EVENT_PREFIX, SCHEMA_VERSION, Env, EventType, JobPaths

WORK_DIR = JobPaths.WORK_DIR
INPUT_DIR = JobPaths.INPUT_DIR
RUNTIME_DIR = JobPaths.RUNTIME_DIR
_SECRETISH = re.compile(r"TOKEN|KEY|SECRET|PASS|CRED|AUTH", re.IGNORECASE)
_IDENTITY_ENV = re.compile(r"^(KAGGLE_|COLAB_|BUILD|IMAGE|DOCKER|GIT_COMMIT)")

# Static GPU fields (queried once; tolerated if a driver lacks one) and sampled fields (all verified on Kaggle's
# T4 driver 580 during research: index, utilization.gpu, memory.used, power.draw, power.limit, temperature.gpu,
# clocks.sm, clocks_throttle_reasons.active).
_GPU_STATIC = "index,name,memory.total,clocks.max.sm"
_GPU_SAMPLE = (
    "index,utilization.gpu,memory.used,power.draw,power.limit,temperature.gpu,clocks.sm,clocks_throttle_reasons.active"
)

_emit_lock = threading.Lock()


def emit(kind: str, **fields: Any) -> None:
    record = {"v": SCHEMA_VERSION, "type": kind, "t": round(time.time(), 3), **fields}
    line = EVENT_PREFIX + json.dumps(record, separators=(",", ":"), default=str)
    with _emit_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def sh(cmd: list[str], timeout: float = 20) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _num(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


# -- facts about this session -------------------------------------------------------------------------------------


def session_id() -> int | None:
    parts = os.environ.get("KAGGLE_CONTAINER_NAME", "").split("-")  # kaggle_<hash>-<SESSIONID>-webtier
    return int(parts[-2]) if len(parts) >= 3 and parts[-2].isdigit() else None


def gpus_static() -> list[dict[str, Any]]:
    out = sh(["nvidia-smi", f"--query-gpu={_GPU_STATIC}", "--format=csv,noheader,nounits"])
    gpus = []
    for row in out.splitlines():
        cells = [c.strip() for c in row.split(",")]
        if len(cells) == 4 and cells[0].isdigit():
            gpus.append(
                {
                    "index": int(cells[0]),
                    "name": cells[1],
                    "mem_total_mib": _num(cells[2]),
                    "clk_max_mhz": _num(cells[3]),
                }
            )
    return gpus


def identity_env() -> dict[str, str]:
    return {
        k: v
        for k, v in sorted(os.environ.items())
        if _IDENTITY_ENV.match(k) and not _SECRETISH.search(k) and len(v) < 300
    }


def package_versions(names: list[str]) -> dict[str, str]:
    from importlib import metadata

    found = {}
    for name in names:
        with contextlib.suppress(metadata.PackageNotFoundError):
            found[name] = metadata.version(name)
    return found


# -- code and data ------------------------------------------------------------------------------------------------


def find_mounts(names: list[str], root: str = INPUT_DIR) -> dict[str, str]:
    """Map each dataset/notebook slug to where Kaggle mounted it. The layout under /kaggle/input changed between
    runs during research (/kaggle/input/<slug> and /kaggle/input/datasets/<owner>/<slug>), so search for it."""
    wanted = set(names)
    found: dict[str, str] = {}
    for here, dirs, _files in os.walk(root):
        if here[len(root) :].count(os.sep) >= 4:
            dirs[:] = []
            continue
        for d in sorted(dirs):
            if d in wanted and d not in found:
                found[d] = os.path.join(here, d)
    return found


def unpack(config: dict[str, Any], payload: str) -> list[str]:
    source = config["code"]
    if source["kind"] == "inline":
        blob = base64.b64decode(payload)
    else:  # a private dataset holding kgpu_code_<sha>.zip
        mounts = find_mounts([source["slug"]])
        path = posixpath.join(mounts.get(source["slug"], ""), source["file"])
        if not os.path.isfile(path):
            raise RuntimeError(f"code archive {source['file']} not found under {INPUT_DIR}")
        with open(path, "rb") as fh:
            blob = fh.read()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != source["sha256"]:
        raise RuntimeError(f"code archive hash mismatch: expected {source['sha256']}, got {digest}")
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(WORK_DIR)
        return zf.namelist()


def install_runtime(runtime_files: dict[str, str]) -> None:
    """Make `import kgpu` (checkpoint and metric helpers) work for the user's code on Kaggle."""
    pkg = posixpath.join(RUNTIME_DIR, "kgpu")
    os.makedirs(pkg, exist_ok=True)
    for name, source in runtime_files.items():
        with open(posixpath.join(pkg, name), "w", encoding="utf-8") as fh:
            fh.write(source)


# -- sampling -----------------------------------------------------------------------------------------------------


class Sampler(threading.Thread):
    def __init__(self, interval: float, has_gpu: bool) -> None:
        super().__init__(daemon=True, name="kgpu-sampler")
        self.interval = interval
        self.has_gpu = has_gpu
        self.stop = threading.Event()
        self._cpu_prev: tuple[int, int] | None = None

    def _cpu_percent(self) -> float | None:
        try:
            with open("/proc/stat") as fh:
                fields = [int(x) for x in fh.readline().split()[1:]]
        except (OSError, ValueError):
            return None
        idle, total = fields[3] + fields[4], sum(fields)
        prev, self._cpu_prev = self._cpu_prev, (idle, total)
        if prev is None or total == prev[1]:
            return None
        return round(100.0 * (1 - (idle - prev[0]) / (total - prev[1])), 1)

    @staticmethod
    def _ram_mib() -> tuple[float | None, float | None]:
        info = {}
        try:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    key, value = line.split(":", 1)
                    info[key] = int(value.split()[0]) / 1024
        except (OSError, ValueError):
            return None, None
        total = info.get("MemTotal")
        avail = info.get("MemAvailable")
        return (round(total - avail) if total and avail else None), (round(total) if total else None)

    def _gpus(self) -> list[dict[str, Any]]:
        out = sh(["nvidia-smi", f"--query-gpu={_GPU_SAMPLE}", "--format=csv,noheader,nounits"], timeout=10)
        rows = []
        for row in out.splitlines():
            c = [x.strip() for x in row.split(",")]
            if len(c) == 8 and c[0].isdigit():
                rows.append(
                    {
                        "index": int(c[0]),
                        "util": _num(c[1]),
                        "mem_used_mib": _num(c[2]),
                        "power_w": _num(c[3]),
                        "power_limit_w": _num(c[4]),
                        "temp_c": _num(c[5]),
                        "clk_mhz": _num(c[6]),
                        "throttle": c[7],
                    }
                )
        return rows

    def run(self) -> None:
        while not self.stop.is_set():
            used, total = self._ram_mib()
            emit(
                EventType.SAMPLE,
                gpus=self._gpus() if self.has_gpu else [],
                cpu=self._cpu_percent(),
                ram_used_mib=used,
                ram_total_mib=total,
            )
            self.stop.wait(self.interval)


# -- the user's process -------------------------------------------------------------------------------------------


def child_command(config: dict[str, Any]) -> list[str]:
    entry = posixpath.join(WORK_DIR, config["entry"])
    if config["launch"] == "torchrun":
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={config['nproc']}",
            entry,
            *config["args"],
        ]
    return [sys.executable, entry, *config["args"]]


def run_child(config: dict[str, Any], deadline: float, warn_at: float) -> tuple[int, bool]:
    """Run the user's command; SIGTERM its processes at warn_at, SIGKILL the group at deadline. -> (exit, warned)."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = os.pathsep.join(p for p in (RUNTIME_DIR, WORK_DIR, env.get("PYTHONPATH", "")) if p)
    env[Env.DEADLINE] = str(int(warn_at))
    env[Env.RUN_ID] = config["run_id"]
    env[Env.OUTPUT_DIR] = WORK_DIR
    for key, value in config.get("env", {}).items():
        env[key] = value
    cmd = child_command(config)
    emit(EventType.START, cmd=cmd, cwd=WORK_DIR)
    proc = subprocess.Popen(cmd, cwd=WORK_DIR, env=env, start_new_session=True)
    warned = killed = False
    while True:
        try:
            return proc.wait(timeout=5), warned
        except subprocess.TimeoutExpired:
            pass
        now = time.time()
        if not warned and now >= warn_at:
            warned = True
            targets = warn_targets(proc.pid, config["launch"])
            emit(EventType.DEADLINE, action="SIGTERM", seconds_left=round(deadline - now), pids=targets)
            for pid in targets:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGTERM)
        elif warned and not killed and now >= deadline:
            killed = True
            emit(EventType.DEADLINE, action="SIGKILL")
            _kill_group(proc)


def child_pids(pid: int, proc_root: str = "/proc") -> list[int]:
    """Direct children of pid, from /proc/<n>/stat (field 4 is the parent pid; the name in parentheses may
    contain spaces, so parse after the last ')')."""
    children = []
    for entry in os.listdir(proc_root):
        if not entry.isdigit():
            continue
        try:
            with open(posixpath.join(proc_root, entry, "stat"), encoding="utf-8") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue  # the process ended while we looked
        if len(fields) > 1 and fields[1] == str(pid):
            children.append(int(entry))
    return sorted(children)


def warn_targets(pid: int, launch: str) -> list[int]:
    """Who gets the early SIGTERM: the user's program processes only, each exactly once.

    - plain python: the script's own process. Not the whole group: DataLoader workers killed by a signal make
      the main process raise instead of saving.
    - torchrun: its worker processes (one per GPU). Not the torchrun agent itself: it treats SIGTERM as fatal
      (SignalException, exit 1) even when every worker then saves and exits cleanly (seen on Kaggle).
    """
    if launch == "torchrun":
        return child_pids(pid) or [pid]
    return [pid]


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """Hard stop at the deadline: the whole process group (agent, workers, data loaders). Linux on Kaggle."""
    if sys.platform == "win32":  # only reachable in local tests on Windows
        proc.kill()
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)


# -- main ---------------------------------------------------------------------------------------------------------


def main(config: dict[str, Any], payload: str, runtime_files: dict[str, str]) -> int:
    started = time.time()
    static = gpus_static()
    emit(
        EventType.SESSION,
        session_id=session_id(),
        run_id=config["run_id"],
        gpus=static,
        python=sys.version.split()[0],
        env=identity_env(),
    )
    exit_code = 1
    warned = False
    sampler = Sampler(config.get("sample_s", 2.0), has_gpu=bool(static))
    files: list[str] = []
    try:
        files = unpack(config, payload)
        install_runtime(runtime_files)
        mounts = find_mounts([m for m in config.get("mounts", [])])
        if mounts:
            config.setdefault("env", {})[Env.DATA] = next(iter(mounts.values()))
        emit(EventType.UNPACKED, files=len(files), mounts=mounts)
        sampler.start()
        if config.get("requirements") and os.path.isfile(posixpath.join(WORK_DIR, "requirements.txt")):
            t = time.time()
            emit(EventType.PHASE, name="install")
            pip = [sys.executable, "-m", "pip", "install", "--progress-bar", "off", "-r", "requirements.txt"]
            code = subprocess.call(pip, cwd=WORK_DIR)
            emit(EventType.INSTALLED, exit=code, seconds=round(time.time() - t, 1))
            if code != 0:
                raise RuntimeError("pip install -r requirements.txt failed (see the log above)")
        limit = float(config["time_limit_s"])
        deadline = started + limit - 30  # Kaggle's clock started a little before this script did
        warn_at = deadline - float(config["warn_margin_s"])
        emit(EventType.PHASE, name="run", deadline=round(deadline), warn_at=round(warn_at))
        exit_code, warned = run_child(config, deadline, warn_at)
    except Exception as exc:  # report bootstrap failures as an event, then fail the session
        emit(EventType.ERROR, message=f"{type(exc).__name__}: {exc}")
        exit_code = 1
    finally:
        sampler.stop.set()
        manifest = {
            "schema": SCHEMA_VERSION,
            "run_id": config["run_id"],
            "session_id": session_id(),
            "client_version": config.get("client_version"),
            "code_sha256": config["code"]["sha256"],
            "code_files": files,
            "entry": config["entry"],
            "args": config["args"],
            "launch": config["launch"],
            "gpus": static,
            "python": sys.version.split()[0],
            "packages": package_versions(["torch", "numpy", "transformers", "accelerate", "lightning"]),
            "env": identity_env(),
            "started": started,
            "ended": time.time(),
            "exit_code": exit_code,
            "deadline_signal_sent": warned,
        }
        with open(posixpath.join(WORK_DIR, JobPaths.MANIFEST), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=1)
        emit(EventType.DONE, exit=exit_code, deadline_signal_sent=warned, seconds=round(time.time() - started, 1))
    return exit_code


if __name__ == "__main__":
    sys.exit(main(KGPU_CONFIG, KGPU_PAYLOAD, KGPU_RUNTIME))  # type: ignore[name-defined]  # noqa: F821
