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
 7. in a chain (`kgpu run --chain N`), when the program stopped cleanly at the time limit, pushes the chain's next
    run itself (so no PC needs to stay online); that run waits for this session to end, then fetches and verifies
    the newest checkpoint;
 8. writes kgpu_manifest.json (provenance) and a `done` event, and exits with the child's exit code.

Every event is one stdout line in the format defined in protocol.py.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import math
import os
import posixpath
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from typing import IO, Any

try:  # names from kgpu/protocol.py, which the client prepends to this script
    EVENT_PREFIX, SCHEMA_VERSION, EventType, Env, JobPaths, KaggleJobApi  # noqa: B018
    CHECKPOINT_DIRNAME, CONFIG_ASSIGNMENT, chain_continues, config_line, list_checkpoints, new_run_id, split_event  # noqa: B018
    START_SLACK_S, stop_after  # noqa: B018
except NameError:  # pragma: no cover - imported as a module (tests, type checking)
    from kgpu.protocol import (
        CHECKPOINT_DIRNAME,
        CONFIG_ASSIGNMENT,
        EVENT_PREFIX,
        SCHEMA_VERSION,
        START_SLACK_S,
        Env,
        EventType,
        JobPaths,
        KaggleJobApi,
        chain_continues,
        config_line,
        list_checkpoints,
        new_run_id,
        split_event,
        stop_after,
    )

WORK_DIR = JobPaths.WORK_DIR
INPUT_DIR = JobPaths.INPUT_DIR
RUNTIME_DIR = JobPaths.RUNTIME_DIR
USAGE_DIR = JobPaths.USAGE_DIR
USAGE_EVERY_S = 30.0  # how often a sample carries the program's own counts
_SECRETISH = re.compile(r"TOKEN|KEY|SECRET|PASS|CRED|AUTH", re.IGNORECASE)
_IDENTITY_ENV = re.compile(r"^(KAGGLE_|COLAB_|BUILD|IMAGE|DOCKER|GIT_COMMIT)")

# Static GPU fields (queried once; tolerated if a driver lacks one) and sampled fields (all verified on Kaggle's
# T4 driver 580: index, utilization.gpu, memory.used, power.draw, power.limit, temperature.gpu,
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


MOUNT_SEARCH_DEPTH = 8  # models sit at models/<owner>/<model>/<framework>/<variation>/<version> (6 levels)


def find_mount(parts: list[str], root: str = INPUT_DIR) -> str | None:
    """Where Kaggle mounted an input: the shallowest folder whose path ends with `parts`. Paths are not stable
    (seen: /kaggle/input/<slug> and /kaggle/input/datasets/<owner>/<slug> for one dataset), so search. A model
    named without a version resolves to its newest version folder. Capital letters do not matter unless two folders
    differ only in them: a model's web address has "PyTorch", its folder "pytorch"."""
    want = [p for p in parts if p]
    best: str | None = None
    best_rank = (True, MOUNT_SEARCH_DEPTH + 1)  # spelled otherwise, depth
    for here, dirs, _files in os.walk(root):
        rel = [p for p in here[len(root) :].replace(os.sep, "/").split("/") if p]
        if len(rel) >= MOUNT_SEARCH_DEPTH:
            dirs[:] = []
        end = rel[-len(want) :]
        if want and [p.casefold() for p in end] == [p.casefold() for p in want] and (end != want, len(rel)) < best_rank:
            best, best_rank = here, (end != want, len(rel))
    if best is not None:
        versions = [d for d in os.listdir(best) if d.isdigit() and os.path.isdir(posixpath.join(best, d))]
        files = [f for f in os.listdir(best) if not os.path.isdir(posixpath.join(best, f))]
        if versions and not files and len(versions) == len(os.listdir(best)):
            best = posixpath.join(best, max(versions, key=int))
    return best


MOUNTS_SHOWN = 5


def mounted(root: str = INPUT_DIR) -> str:
    """The inputs that Kaggle did mount, for the message about one that is missing."""
    found = []
    for here, dirs, files in os.walk(root):
        rel = here[len(root) :].replace(os.sep, "/").strip("/")
        if rel and (files or rel.count("/") >= MOUNT_SEARCH_DEPTH):
            dirs[:] = []
            found.append(rel)
    found.sort()
    more = f" and {len(found) - MOUNTS_SHOWN} more" if len(found) > MOUNTS_SHOWN else ""
    return f"found there: {', '.join(found[:MOUNTS_SHOWN])}{more}" if found else "nothing is there"


def find_mounts(specs: list[dict[str, Any]], root: str = INPUT_DIR) -> dict[str, str]:
    """{name: mount path} for every input the client listed ({"name", "path": [parts]}) that was found."""
    found = {}
    for spec in specs:
        path = find_mount(list(spec["path"]), root)
        if path:
            found[str(spec["name"])] = path
    return found


def unpack(config: dict[str, Any], payload: str) -> list[str]:
    source = config["code"]
    if source["kind"] == "inline":
        blob = base64.b64decode(payload)
    else:  # a private dataset holding kgpu_code_<sha>.bin
        path = posixpath.join(find_mount([source["slug"]], INPUT_DIR) or "", source["file"])
        with open(path if os.path.isfile(path) else fetch_code(source), "rb") as fh:
            blob = fh.read()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != source["sha256"]:
        raise RuntimeError(f"code archive hash mismatch: expected {source['sha256']}, got {digest}")
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        zf.extractall(WORK_DIR)
        return zf.namelist()


_CODE_ARCHIVE = "/tmp/kgpu_code.bin"


def fetch_code(source: dict[str, Any]) -> str:
    """Download the code archive from the dataset version this run was sent with. -> its path. Kaggle mounts the
    version that is newest when a run is pushed (measured 2026-12-26). A chain's next run and a retry after a session
    without GPUs are pushed by the job itself, maybe hours later: a newer `kgpu run` may have replaced the code."""
    gone = f"this run's code ({source['file']}) was replaced by newer code on Kaggle"
    token, version = job_token(), source.get("version")
    if not token or not version:
        raise RuntimeError(f"{gone}, and it cannot be fetched without {'its version' if token else 'internet'}")
    owner, slug = source["ref"].split("/", 1)
    body = {"ownerSlug": owner, "datasetSlug": slug, "fileName": source["file"], "datasetVersionNumber": int(version)}
    try:
        _download(f"{KaggleJobApi.BASE_URL}/{KaggleJobApi.DOWNLOAD_DATASET}", _CODE_ARCHIVE, token,
                  json.dumps(body).encode())  # fmt: skip
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{gone}, and version {version} of {source['ref']} answered HTTP {exc.code}") from None
    return _CODE_ARCHIVE


def install_runtime(runtime_files: dict[str, str]) -> None:
    """Make `import kgpu` (checkpoint and metric helpers) work for the user's code on Kaggle. job/usage.py goes to a
    folder of its own, under the name Python runs at startup, and job/started.py next to it: only programs that get
    that folder are watched."""
    pkg = posixpath.join(RUNTIME_DIR, "kgpu")
    os.makedirs(pkg, exist_ok=True)
    os.makedirs(USAGE_DIR, exist_ok=True)
    for name, source in runtime_files.items():
        watching = {"job/usage.py": "sitecustomize.py", "job/started.py": "kgpu_started.py"}.get(name)
        path = posixpath.join(USAGE_DIR, watching) if watching else posixpath.join(pkg, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(source)


# -- what the program counted (job/usage.py) ------------------------------------------------------------------------


def usage_folder(experiment: str | None) -> str:
    return posixpath.join(USAGE_DIR, "counts", experiment or "")


def read_usage(experiment: str | None = None) -> dict[str, Any] | None:
    """One record for a program's processes: the formats of all of them added up, and the data wait of the process
    that asked for the most batches (with DistributedDataParallel each process waits for its own data)."""
    record: dict[str, Any] = {"autocast": {}, "params": {}, "wait_s": 0.0, "span_s": 0.0, "batches": 0}
    found = False
    folder = usage_folder(experiment)
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not name.endswith(".json"):
            continue
        try:
            with open(posixpath.join(folder, name), encoding="utf-8") as fh:
                counts = json.load(fh)
            for kind in ("autocast", "params"):
                for key, value in counts[kind].items():
                    record[kind][key] = record[kind].get(key, 0) + value
            if counts["batches"] > record["batches"]:
                record.update({k: round(counts[k], 2) for k in ("wait_s", "span_s", "batches")})
            found = True
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    if not found:
        return None
    return {**record, **_tag(experiment)}


def usage_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    if not config.get("usage"):
        return []
    experiments = config["sweep"]["experiments"] if config.get("launch") == "sweep" else []
    names = [e["name"] for e in experiments] or [None]
    return [record for name in names if (record := read_usage(name)) is not None]


# -- the programs it started (job/started.py) -----------------------------------------------------------------------

STOPPED = (-signal.SIGTERM, -signal.SIGINT)  # told to stop, which is not a failure
ERRORS_SENT = 5


def started_file(experiment: str | None) -> str:
    return posixpath.join(USAGE_DIR, "started", f"{experiment or 'program'}.jsonl")


def read_started(config: dict[str, Any], until: float = math.inf) -> dict[str, Any] | None:
    """The Python programs that the user's program (or a sweep's experiments) started, if any of them failed before
    `until`: see EventType.DONE. After the time limit's SIGTERM, an error only says that the program was stopped."""
    if not config.get("started"):
        return None
    experiments = config["sweep"]["experiments"] if config.get("launch") == "sweep" else []
    count, failed = 0, 0
    kinds: dict[str, dict[str, Any]] = {}
    for name in [e["name"] for e in experiments] or [None]:
        for program in _started(started_file(name), config.get("launch") == "torchrun", until):
            count += 1
            if "error" not in program and program.get("exit") in (None, *STOPPED):
                continue
            failed += 1
            how = {"error": program["error"]} if "error" in program else {"exit": program["exit"]}
            kind = {"program": program["program"], **how, **_tag(name)}
            kinds.setdefault(json.dumps(kind), {**kind, "times": 0})["times"] += 1
    return {"count": count, "failed": failed, "errors": list(kinds.values())[:ERRORS_SENT]} if failed else None


def _started(path: str, torchrun: bool, until: float) -> list[dict[str, Any]]:
    """The notes of each program, without the user's own, which this job started (torchrun starts it once more per
    GPU): the job knows its exit code already."""
    programs: list[dict[str, Any]] = []
    newest: dict[int, dict[str, Any]] = {}  # by process number, which Linux may use again later
    own = {os.getpid()}
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError:
        return []
    for line in lines:
        try:
            note = json.loads(line)
            pid, at = int(note["pid"]), float(note["t"])
        except (ValueError, KeyError, TypeError):
            continue
        if "program" in note:
            newest[pid] = {"program": _short_path(str(note["program"]))}
            if note.get("ppid") not in own:
                programs.append(newest[pid])
            elif torchrun and note.get("ppid") == os.getpid():
                own.add(pid)
        elif pid in newest and at < until:  # any other program than Python, such as git, has no name here
            newest[pid].update({k: note[k] for k in ("error", "exit") if k in note})
    return programs


def _short_path(program: str) -> str:
    if not posixpath.isabs(program):
        return program
    inside = posixpath.relpath(program, WORK_DIR)
    return posixpath.basename(program) if inside.startswith("..") else inside


# -- sampling -----------------------------------------------------------------------------------------------------


class Sampler(threading.Thread):
    def __init__(self, interval: float, has_gpu: bool, config: dict[str, Any] | None = None) -> None:
        super().__init__(daemon=True, name="kgpu-sampler")
        self.interval = interval
        self.has_gpu = has_gpu
        self.config = config or {}
        self._usage_at = time.monotonic()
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

    def sample(self, last: bool = False) -> None:
        """Emit one sample. Every USAGE_EVERY_S it also carries what the program counted, and so does the last one."""
        used, total = self._ram_mib()
        usage = []
        if last or time.monotonic() - self._usage_at >= USAGE_EVERY_S:
            self._usage_at = time.monotonic()
            usage = usage_records(self.config)
        emit(
            EventType.SAMPLE,
            gpus=self._gpus() if self.has_gpu else [],
            cpu=self._cpu_percent(),
            ram_used_mib=used,
            ram_total_mib=total,
            **({"usage": usage} if usage else {}),
        )

    def run(self) -> None:
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(self.interval)

    def finish(self) -> None:
        """The program has ended: stop sampling, then report its final counts (a short run has had none yet)."""
        self.stop.set()
        if self.is_alive():
            self.join(timeout=15)
        if self.config.get("usage"):
            self.sample(last=True)


# -- the user's process -------------------------------------------------------------------------------------------


NOTEBOOK_SCRIPT = posixpath.join(RUNTIME_DIR, "notebook.ipy")


def notebook_script(text: str) -> str:
    """A notebook's code cells, in order, as an IPython script (IPython runs `!cmd` and `%magic` lines in .ipy
    files). Markdown and raw cells are left out; each cell is marked so tracebacks point at it."""
    notebook = json.loads(text)
    parts = []
    for number, cell in enumerate(notebook.get("cells", []), start=1):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        parts.append(f"# --- cell {number} ---\n" + ("".join(source) if isinstance(source, list) else source))
    return "\n\n".join(parts) + "\n"


def child_command(config: dict[str, Any], experiment: dict[str, Any] | None = None) -> list[str]:
    if experiment is not None:  # a sweep: the experiment's own copy of the script, with its own arguments
        return [sys.executable, posixpath.join(WORK_DIR, experiment["dir"], config["entry"]), *experiment["args"]]
    entry = posixpath.join(WORK_DIR, config["entry"])
    module = config.get("module")  # `kgpu run -m pkg.train`: run as `python -m pkg.train`
    if config["launch"] == "ipython":
        # "--": everything after it is the notebook's sys.argv (IPython parses options that follow the file name)
        return [
            sys.executable,
            "-m",
            "IPython",
            "--no-banner",
            "--colors=NoColor",
            NOTEBOOK_SCRIPT,
            "--",
            *config["args"],
        ]
    if config["launch"] == "torchrun":
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={config['nproc']}",
            *(["--module", module] if module else [entry]),
            *config["args"],
        ]
    return [sys.executable, *(["-m", module] if module else [entry]), *config["args"]]


MAX_COOPERATIVE_LEAD_S = 60.0


def program_deadline(deadline: float, warn_at: float) -> float:
    """The "stop by" time given to the program (KGPU_DEADLINE): a little before the fallback SIGTERM at warn_at, so a
    program that watches it (kgpu.Checkpointer does) has saved and exited before any signal arrives. Without the
    lead the two coincide, and a SIGTERM landing while Python shuts down kills it (exit -15; seen on Kaggle)."""
    return warn_at - min(MAX_COOPERATIVE_LEAD_S, (deadline - warn_at) / 3)


@contextlib.contextmanager
def _env_without(name: str) -> Any:
    """Hide one environment variable for the duration (restored afterwards, even on error)."""
    saved = os.environ.pop(name, None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ[name] = saved


def load_secrets(names: list[str]) -> dict[str, str]:
    """Read Kaggle Secrets attached to this notebook (Add-ons > Secrets in its editor), through Kaggle's own client:
    first as the session configures it, then, if Kaggle overrides the client's host, with the client's own default
    host (see KaggleJobApi.SECRETS_HOST_ENV). Only names and Kaggle's error messages are reported; the values go to
    the program's environment and nowhere else."""
    if not names:
        return {}
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]  # Kaggle's image only

        clients = [UserSecretsClient()]
        if os.environ.get(KaggleJobApi.SECRETS_HOST_ENV):
            with _env_without(KaggleJobApi.SECRETS_HOST_ENV):  # the client reads its host when created
                clients.append(UserSecretsClient())
    except Exception as exc:
        emit(EventType.SECRETS, loaded=[], missing=list(names), client_error=f"{type(exc).__name__}: {exc}"[:200])
        return {}
    found: dict[str, str] = {}
    errors: dict[str, str] = {}
    default_host: list[str] = []
    for name in names:
        tried: list[str] = []
        for attempt, client in enumerate(clients):
            try:
                found[name] = client.get_secret(name)
            except Exception as exc:
                tried.append(f"{type(exc).__name__}: {exc}"[:200])
                continue
            if attempt:
                default_host.append(name)
            break
        if name not in found:
            errors[name] = " | ".join(tried)
    missing = [n for n in names if n not in found]
    emit(EventType.SECRETS, loaded=sorted(found), missing=missing, errors=errors, default_host=default_host)
    return found


_OWN_INDEX = re.compile(r"^\s*(-i|--index-url|--extra-index-url|-r|--requirement)\b", re.MULTILINE)


def _offline_options(requirements: str) -> list[str]:
    """For pip in a job without internet. It would look for PyPI for more than 3 minutes before it gives up (201 s on
    Kaggle, 2026-12-30), which on a GPU costs quota. An index that requirements.txt names, or another file that it
    reads, can be a local folder: --no-index would ignore it."""
    return ["--retries", "0"] if _OWN_INDEX.search(requirements) else ["--no-index"]


def install_dependencies(config: dict[str, Any]) -> None:
    """requirements.txt, then the dependencies pyproject.toml lists (read by the client: config["pip"])."""
    if not config.get("requirements"):
        return
    steps: list[tuple[str, list[str]]] = []
    offline, where = config.get("offline"), " without internet" if config.get("offline") else ""
    path = posixpath.join(WORK_DIR, "requirements.txt")
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as fh:
            options = _offline_options(fh.read()) if offline else []
        steps.append(("requirements.txt", [*options, "-r", "requirements.txt"]))
    if config.get("pip"):
        steps.append(
            ("the dependencies in pyproject.toml", [*(["--no-index"] if offline else []), *map(str, config["pip"])])
        )
    if not steps:
        return
    t = time.time()
    emit(EventType.PHASE, name="install")
    for source, args in steps:
        code = subprocess.call([sys.executable, "-m", "pip", "install", "--progress-bar", "off", *args], cwd=WORK_DIR)
        if code != 0:
            emit(EventType.INSTALLED, exit=code, seconds=round(time.time() - t, 1))
            raise RuntimeError(f"pip install of {source} failed{where} (see the log above)")
    emit(EventType.INSTALLED, exit=0, seconds=round(time.time() - t, 1))


def stop_note(name: str | None) -> str:
    """The file that says a program was told to stop for the time limit; `name`: a sweep's experiment."""
    return posixpath.join(JobPaths.STOP_DIR, name or "_program")


def child_env(
    config: dict[str, Any],
    deadline: float,
    warn_at: float,
    secrets: dict[str, str] | None = None,
    experiment: dict[str, Any] | None = None,
) -> dict[str, str]:
    """The program's environment: kgpu's runtime and the project importable, kgpu's variables, then secrets.
    For a sweep experiment: its own output folder, and only its own GPU (CUDA_VISIBLE_DEVICES; empty on CPU)."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    project = [posixpath.join(WORK_DIR, p) for p in config.get("paths", [])]
    usage = config.get("usage")
    watching = [USAGE_DIR] if usage or config.get("started") else []
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (*watching, RUNTIME_DIR, *project, WORK_DIR, env.get("PYTHONPATH", "")) if p
    )
    env[Env.DEADLINE] = str(int(program_deadline(deadline, warn_at)))
    env[Env.RUN_ID] = config["run_id"]
    env[Env.STOP_NOTE] = stop_note(experiment["name"] if experiment is not None else None)
    with contextlib.suppress(OSError):
        os.makedirs(posixpath.dirname(env[Env.STOP_NOTE]), exist_ok=True)
    env[Env.OUTPUT_DIR] = WORK_DIR
    if config.get("launch") == "torchrun" and int(config.get("nproc") or 1) > 1:
        env.setdefault("OMP_NUM_THREADS", "1")  # what torchrun sets itself, but then with five lines of notice
    for key, value in config.get("env", {}).items():
        env[key] = value
    if usage:
        env[Env.USAGE_DIR] = usage_folder(experiment["name"] if experiment is not None else None)
        with contextlib.suppress(OSError):  # without the folder nothing is counted
            os.makedirs(env[Env.USAGE_DIR], exist_ok=True)
    if config.get("started"):
        env[Env.STARTED] = started_file(experiment["name"] if experiment is not None else None)
        with contextlib.suppress(OSError):  # without the folder nothing is noted
            os.makedirs(posixpath.dirname(env[Env.STARTED]), exist_ok=True)
    if experiment is not None:
        env[Env.OUTPUT_DIR] = posixpath.join(WORK_DIR, experiment["dir"])
        gpu = experiment.get("gpu")
        env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)  # set last: the user's env cannot move it
    env.update(secrets or {})  # kept out of config: config is written into the script and the next chained run
    return env


def prepare_experiment(config: dict[str, Any], name: str, files: list[str], root: str = WORK_DIR) -> str:
    """A sweep experiment's own copy of the unpacked project, in <root>/experiments/<name>/. -> that folder.
    `files` are the archive's names; the experiments folder itself is never copied."""
    dest_root = posixpath.join(root, "experiments", name)
    for rel in files:
        if rel.endswith("/") or rel.split("/", 1)[0] == "experiments":
            continue
        dst = posixpath.join(dest_root, rel)
        os.makedirs(posixpath.dirname(dst), exist_ok=True)
        shutil.copy2(posixpath.join(root, rel), dst)
    return dest_root


@dataclass(frozen=True)
class ChildSpec:
    """One program to start in the job: `name` is the sweep experiment (None for a normal run's single program)."""

    name: str | None
    cmd: list[str]
    env: dict[str, str]
    cwd: str
    gpu: int | None = None  # a sweep experiment's GPU


CHILD_POLL_S = 0.5  # how often the job checks its programs for an exit or a deadline
RELAY_JOIN_S = 5.0  # how long the job waits for an experiment's last output lines after it exits


def _relay(name: str, stream: IO[bytes]) -> None:
    """Copy one experiment's output to the job's stdout, every line marked with the experiment's name."""
    for raw in iter(stream.readline, b""):
        text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        with _emit_lock:
            sys.stdout.write(_labelled(name, text) + "\n")
            sys.stdout.flush()
    stream.close()


def _labelled(name: str, text: str) -> str:
    """An experiment's line with its name in front. What it reports with kgpu.log() stays an event, with the name in
    it, so the client can show it; what it printed just before gets a line of its own."""
    printed, found = split_event(text)
    if found:
        with contextlib.suppress(ValueError):
            record = json.loads(found)
            if isinstance(record, dict) and record.get("type") == EventType.METRIC:
                event = EVENT_PREFIX + json.dumps({**record, "experiment": name}, separators=(",", ":"))
                return f"[{name}] {printed}\n{event}" if printed else event
        if printed:  # not an experiment's to say: behind its label, nobody takes it for an event of the job
            return f"[{name}] {printed}\n[{name}] {EVENT_PREFIX}{found}"
    return f"[{name}] {text}"


def _tag(name: str | None) -> dict[str, str]:
    return {} if name is None else {"experiment": name}


@dataclass(frozen=True)
class Queued:
    """A program waiting for its turn. `make(slot)` prepares it when its turn comes (slot: 0, 1, ...: the GPU it gets);
    `tidy()` is called once it and everything it started are gone."""

    name: str | None
    make: Callable[[int], ChildSpec]
    tidy: Callable[[], None] = lambda: None


@dataclass(frozen=True)
class Outcome:
    code: int | None  # None: it never ran, and `not_run` says why
    warned: bool = False  # it got the time limit's SIGTERM
    seconds: float = 0.0
    slot: int | None = None
    not_run: str = ""
    too_late: bool = False  # it never ran because there was no time left for it
    told: bool = False  # it stopped before that, because kgpu.Checkpointer told it to

    @property
    def time_limit(self) -> bool:
        return self.warned or self.told


@dataclass
class _Running:
    item: Queued
    proc: subprocess.Popen[bytes]
    slot: int
    began: float
    warned: bool = False
    killed: bool = False


LEFTOVER_S = (
    30.0  # what an experiment left running (e.g. an upload in the background) may take before its GPU is reused
)
MIN_FREE_BYTES = 10**9  # with less disk space than this an experiment would only fail to save


def _start(child: ChildSpec, relays: list[threading.Thread]) -> subprocess.Popen[bytes]:
    where = {} if child.name is None else {"gpu": child.gpu}
    emit(EventType.START, cmd=child.cmd, cwd=child.cwd, **_tag(child.name), **where)
    labelled = child.name is not None  # a sweep experiment: its lines are relayed with the name in front
    proc = subprocess.Popen(
        child.cmd,
        cwd=child.cwd,
        env=child.env,
        start_new_session=True,
        stdout=subprocess.PIPE if labelled else None,
        stderr=subprocess.STDOUT if labelled else None,
    )
    if child.name is not None and proc.stdout is not None:
        relay = threading.Thread(target=_relay, args=(child.name, proc.stdout), daemon=True)
        relay.start()
        relays.append(relay)
    return proc


def _group_alive(pid: int) -> bool:
    """Whether anything a finished program started is still running (it leads its own process group)."""
    if sys.platform != "win32":  # Kaggle runs Linux; on Windows (local tests) there is nothing to ask
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, 0)
            return True
    return False


def _clock_words(seconds: float) -> str:
    """Precise enough to compare two times: 58 s, 1 min 5 s, 2 h 10 min."""
    s = round(seconds)
    if s < 60:
        return f"{s} s"
    return f"{s // 60} min {s % 60} s" if s < 3600 else f"{s // 3600} h {s % 3600 // 60} min"


def _no_time(warn_at: float, shortest: float | None) -> str:
    """Why it is too late to start the next experiment, or "". It never depends on the experiments' results."""
    left = warn_at - time.time()
    if left <= 0:
        return "the time limit was reached"
    if shortest is not None and left < shortest:
        return f"too little time left ({_clock_words(left)}; the shortest experiment took {_clock_words(shortest)})"
    return ""


def _no_room() -> str:
    if os.path.isdir(WORK_DIR) and shutil.disk_usage(WORK_DIR).free < MIN_FREE_BYTES:
        return "the output disk is full (Kaggle saves at most 20 GB)"
    return ""


def run_queue(
    queue: list[Queued], slots: int, deadline: float, warn_at: float, launch: str = "python"
) -> dict[str | None, Outcome]:
    """Run the programs in order, `slots` at a time: the next one starts when a slot is free. Each runs in its own
    process group, gets SIGTERM at warn_at and SIGKILL at deadline if it is still running. One that fails does not
    affect the others. -> {name: Outcome}, in the queue's order."""
    waiting, free = list(queue), list(range(slots))
    running: list[_Running] = []
    leaving: list[tuple[_Running, float]] = []  # ended, but something they started still runs; and until when it may
    outcomes: dict[str | None, Outcome] = {}
    relays: list[threading.Thread] = []
    shortest: float | None = None

    def ended(item: Queued, outcome: Outcome) -> None:
        outcomes[item.name] = outcome
        if item.name is not None:
            emit(EventType.EXPERIMENT_END, experiment=item.name, exit=outcome.code, seconds=round(outcome.seconds, 1),
                 waiting=len(waiting), **({"not_run": outcome.not_run} if outcome.not_run else {}),
                 **({"time_limit": True} if outcome.time_limit else {}))  # fmt: skip

    def leave(run: _Running) -> None:
        with contextlib.suppress(OSError):
            run.item.tidy()
        free.append(run.slot)
        free.sort()

    while waiting or running:
        for run, until in list(leaving):
            alive = _group_alive(run.proc.pid)
            if not alive or time.time() >= until:
                if alive:  # only then: the number of a group that is gone may belong to another program by now
                    _kill_group(run.proc)
                leaving.remove((run, until))
                leave(run)
        while waiting and free:
            item = waiting.pop(0)
            late = _no_time(warn_at, shortest) if item.name is not None else ""
            reason = late or (_no_room() if item.name is not None else "")
            if not reason:
                try:
                    proc = _start(item.make(free[0]), relays)
                except OSError as exc:
                    if item.name is None:
                        raise
                    reason = f"it could not be started ({type(exc).__name__}: {exc})"
                else:
                    running.append(_Running(item, proc, free.pop(0), time.time()))
                    continue
            ended(item, Outcome(None, not_run=reason, too_late=bool(late)))
        for run in list(running):
            name, now, code = run.item.name, time.time(), run.proc.poll()
            if code is not None:
                running.remove(run)
                seconds = now - run.began
                outcome = Outcome(code, run.warned, seconds, run.slot, told=os.path.exists(stop_note(name)))
                if code == 0 and not outcome.time_limit:
                    shortest = min(shortest or seconds, seconds)
                ended(run.item, outcome)
                leaving.append((run, now + LEFTOVER_S))
            elif not run.warned and now >= warn_at:
                run.warned = True
                targets = warn_targets(run.proc.pid, launch)
                emit(EventType.DEADLINE, action="SIGTERM", seconds_left=round(deadline - now), pids=targets,
                     **_tag(name))  # fmt: skip
                for pid in targets:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGTERM)
            elif run.warned and not run.killed and now >= deadline:
                run.killed = True
                emit(EventType.DEADLINE, action="SIGKILL", **_tag(name))
                _kill_group(run.proc)
        if running or waiting:
            time.sleep(CHILD_POLL_S)
    for relay in relays:  # a grandchild that outlives its program can hold the pipe: do not wait for it forever
        relay.join(timeout=RELAY_JOIN_S)
    for run, _until in leaving:
        leave(run)
    return {item.name: outcomes[item.name] for item in queue}


def run_children(
    children: list[ChildSpec], deadline: float, warn_at: float, launch: str = "python"
) -> dict[str | None, tuple[int, bool]]:
    """Run the programs side by side, all at once. -> {name: (exit code, got SIGTERM)}."""
    queue = [Queued(child.name, lambda _slot, child=child: child) for child in children]  # type: ignore[misc]
    outcomes = run_queue(queue, len(children), deadline, warn_at, launch)
    return {name: (1 if o.code is None else o.code, o.warned) for name, o in outcomes.items()}


def sweep_queue(
    config: dict[str, Any], files: list[str], deadline: float, warn_at: float, secrets: dict[str, str]
) -> list[Queued]:
    """A sweep's experiments, in the order of its file. Each gets its own copy of the project when its turn comes."""

    def queued(experiment: dict[str, Any]) -> Queued:
        def make(slot: int) -> ChildSpec:
            folder = prepare_experiment(config, experiment["name"], files, WORK_DIR)
            placed = {**experiment, "gpu": slot if config.get("gpu") else None}
            env = child_env(config, deadline, warn_at, secrets, placed)
            return ChildSpec(experiment["name"], child_command(config, placed), env, folder, placed["gpu"])

        return Queued(experiment["name"], make, lambda: tidy_experiment(experiment["name"], files, WORK_DIR))

    return [queued(experiment) for experiment in config["sweep"]["experiments"]]


def tidy_experiment(name: str, files: list[str], root: str = WORK_DIR) -> None:
    """Remove the project files an experiment left as they were from its folder: they are in the project already, and
    many experiments' copies would fill the 20 GB that Kaggle saves. What it changed or wrote stays."""
    folder = posixpath.join(root, "experiments", name)
    for rel in files:
        copy, original = posixpath.join(folder, rel), posixpath.join(root, rel)
        with contextlib.suppress(OSError):
            a, b = os.stat(copy), os.stat(original)
            if os.path.isfile(copy) and (a.st_size, a.st_mtime_ns) == (b.st_size, b.st_mtime_ns):
                os.remove(copy)
    for parent, _dirs, _names in os.walk(folder, topdown=False):
        if parent != folder:
            with contextlib.suppress(OSError):  # not empty: it stays
                os.rmdir(parent)


def experiment_summary(config: dict[str, Any], outcomes: dict[str | None, Outcome]) -> dict[str, Any]:
    """The manifest's record of each sweep experiment: how it ended, or why it did not run."""
    summary = {}
    for experiment in config["sweep"]["experiments"]:
        outcome = outcomes.get(experiment["name"]) or Outcome(None, not_run="the job ended before its turn")
        summary[experiment["name"]] = {
            "exit_code": outcome.code,
            "time_limit_reached": outcome.time_limit,
            "deadline_signal_sent": outcome.warned,
            "seconds": round(outcome.seconds, 1),
            "args": experiment["args"],
            "gpu": outcome.slot if config.get("gpu") else None,
            **({"not_run": outcome.not_run} if outcome.not_run else {}),
        }
    return summary


def aggregate_exit(outcomes: dict[str | None, Outcome]) -> int:
    """The job's exit code for a sweep: 0 only when every experiment ran and exited 0 (a SIGTERM warning is not a
    failure)."""
    return 0 if all(o.code == 0 for o in outcomes.values()) else 1


def run_child(
    config: dict[str, Any], deadline: float, warn_at: float, secrets: dict[str, str] | None = None
) -> tuple[int, bool]:
    """Run the user's command; SIGTERM its processes at warn_at, SIGKILL the group at deadline. -> (exit, warned)."""
    env = child_env(config, deadline, warn_at, secrets)
    child = ChildSpec(None, child_command(config), env, WORK_DIR)
    return run_children([child], deadline, warn_at, config["launch"])[None]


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


# -- chained runs ---------------------------------------------------------------------------------------------------


_PREVIOUS_ZIP = "/tmp/kgpu_previous_outputs.zip"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # handled by hand: the Kaggle token must not travel to the storage host


def _download(url: str, dest: str, token: str | None, body: bytes | None, attempts: int = 5) -> None:
    opener = urllib.request.build_opener(_NoRedirect)
    for attempt in range(attempts):
        headers = {"Content-Type": "application/json"} if body is not None else {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST" if body is not None else "GET")
        try:
            with opener.open(req, timeout=120) as resp, open(dest, "wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            return
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308) and exc.headers.get("Location"):
                url, token, body = exc.headers["Location"], None, None  # signed storage URL: plain GET
                continue
            if exc.code < 500 and exc.code != 429:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"could not download {url.split('?')[0]} after {attempts} attempts")


def job_token() -> str | None:
    """The session's own Kaggle token: KAGGLE_API_V1_TOKEN names a file that holds it. Never printed."""
    path = os.environ.get(KaggleJobApi.TOKEN_ENV)
    if not path or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip() or None


class _Transient(Exception):
    """A request that may succeed if repeated (network failure, 5xx, 429)."""


def rpc(method: str, body: dict[str, Any], token: str, attempts: int = 5) -> dict[str, Any]:
    """POST one kagglesdk RPC with the job's token and return the JSON answer. Retries only transient failures;
    pass attempts=1 for a call that must not be repeated blindly (SaveKernel starts a run)."""
    req_body = json.dumps(body).encode()
    for attempt in range(attempts):
        req = urllib.request.Request(
            f"{KaggleJobApi.BASE_URL}/{method}",
            data=req_body,
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                answer: dict[str, Any] = json.loads(resp.read() or b"{}")
                return answer
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                detail = exc.read(300).decode("utf-8", "replace").replace(token, "<token>")
                raise RuntimeError(f"{method.rsplit('/', 1)[-1]} refused (HTTP {exc.code}): {detail}") from None
            failure: Exception = _Transient(f"HTTP {exc.code}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            failure = _Transient(str(exc))
        if attempt + 1 < attempts:
            time.sleep(min(30, 2**attempt))
    raise failure


def _kernel_body(notebook: str, version: int | None = None) -> dict[str, Any]:
    owner, slug = notebook.split("/", 1)
    body: dict[str, Any] = {"userName": owner, "kernelSlug": slug}
    if version is not None:
        body["versionLabel"] = f"v{version}"
    return body


def _status_name(answer: dict[str, Any]) -> str:
    """Kaggle sends the enum name ("RUNNING"; seen on the wire); kagglesdk also accepts a prefixed form."""
    return str(answer.get("status") or "QUEUED").removeprefix("KERNEL_WORKER_STATUS_")


HANDOFF_WAIT_S = 1800.0  # how long a successor waits for its predecessor's session to end (normally ~30 s)
WAIT_POLL_S = 10.0


def wait_for_previous(notebook: str, version: int, token: str, timeout_s: float = HANDOFF_WAIT_S) -> None:
    """Block until the previous run's session has ended: its outputs (the checkpoint) exist only from then on.
    A predecessor that did not end COMPLETE stops this run rather than resuming from something unknown."""
    deadline = time.time() + timeout_s
    while True:
        state = _status_name(rpc(KaggleJobApi.SESSION_STATUS, _kernel_body(notebook, version), token))
        if state == "COMPLETE":
            return
        if state in ("ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"):
            raise RuntimeError(f"the previous run (version {version}) ended {state}; not resuming from it")
        if time.time() > deadline:
            raise RuntimeError(f"the previous run (version {version}) was still {state} after {timeout_s / 60:.0f} min")
        time.sleep(WAIT_POLL_S)


def fetch_resume(resume: dict[str, Any]) -> list[str]:
    """Fetch the previous chained run's outputs with the job's own Kaggle token, keep only the checkpoint files
    the client listed, and verify each SHA-256 against what the client downloaded. Mismatch -> stop the run."""
    token = job_token()
    if not token:
        raise RuntimeError(f"no Kaggle token in this session ({KaggleJobApi.TOKEN_ENV}); cannot fetch the checkpoint")
    if resume.get("version"):
        emit(EventType.PHASE, name="wait_previous", version=resume["version"])
        wait_for_previous(resume["notebook"], int(resume["version"]), token)
    zpath = _PREVIOUS_ZIP
    body = json.dumps({"kernelSessionId": int(resume["session_id"])}).encode()
    _download(f"{KaggleJobApi.BASE_URL}/{KaggleJobApi.OUTPUT_ZIP}", zpath, token, body)
    wanted: dict[str, str] = resume["files"]
    fetched = []
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        for rel, sha in wanted.items():
            if rel not in names:
                raise RuntimeError(f"previous run's outputs lack {rel}")
            data = zf.read(rel)
            if hashlib.sha256(data).hexdigest() != sha:
                raise RuntimeError(f"{rel} differs from the copy the client verified (SHA-256 mismatch)")
            target = posixpath.join(JobPaths.RESUME_DIR, rel)
            os.makedirs(posixpath.dirname(target), exist_ok=True)
            with open(target, "wb") as fh:
                fh.write(data)
            fetched.append(rel)
    os.unlink(zpath)
    return fetched


def newest_checkpoint() -> dict[str, str]:
    """The newest checkpoint in the job's checkpoint folder (kgpu.Checkpointer's default), as {path: sha256}."""
    folder = posixpath.join(WORK_DIR, CHECKPOINT_DIRNAME)
    names = list_checkpoints(folder)[-1:]
    found = {}
    for name in names:
        digest = hashlib.sha256()
        with open(posixpath.join(folder, name), "rb") as fh:
            while chunk := fh.read(1 << 20):
                digest.update(chunk)
        found[f"{CHECKPOINT_DIRNAME}/{name}"] = digest.hexdigest()
    return found


def own_version(notebook: str, source: str, token: str, max_back: int = 20) -> int:
    """This session's version number. Kaggle does not expose it in the session, so find the newest version whose
    saved code is exactly this script (each run's script is unique: it embeds the run id)."""
    current = rpc(KaggleJobApi.GET_KERNEL, _kernel_body(notebook), token).get("metadata", {})
    newest = int(current.get("currentVersionNumber") or 0)
    for version in range(newest, max(0, newest - max_back), -1):
        blob = rpc(KaggleJobApi.GET_KERNEL, _kernel_body(notebook, version), token).get("blob", {})
        if blob.get("source") == source:
            return version
    raise RuntimeError(f"could not find this run among the last {max_back} versions of {notebook}")


def _seconds(duration: Any) -> float:
    """Kaggle sends durations as JSON strings such as "240.549s"."""
    text = str(duration or "0s")
    return float(text[:-1]) if text.endswith("s") else float(text)


def quota_left_s(token: str) -> float:
    gpu = rpc(KaggleJobApi.QUOTA, {}, token).get("gpuQuota", {})
    return _seconds(gpu.get("totalTimeAllowed")) - _seconds(gpu.get("timeUsed"))


def successor_script(source: str, config: dict[str, Any]) -> str:
    """This job's own script with only its config line replaced (code, runtime and payload stay byte-identical)."""
    lines = source.split("\n")
    at = [i for i, line in enumerate(lines) if line.startswith(CONFIG_ASSIGNMENT)]
    if len(at) != 1:
        raise RuntimeError("cannot find the config line in this job's own script")
    lines[at[0]] = config_line(config)
    return "\n".join(lines)


def push_successor(push: dict[str, Any], text: str, token: str) -> int:
    """Push the next run (this job's script with a new config line). -> its version. Never pushes twice: after a
    lost answer it checks whether the push landed anyway, because a second push would start a second run."""
    notebook = push["slug"]
    before = int(rpc(KaggleJobApi.GET_KERNEL, _kernel_body(notebook), token)["metadata"]["currentVersionNumber"])
    try:
        answer = rpc(KaggleJobApi.SAVE_KERNEL, {**push, "text": text}, token, 1)
    except _Transient:
        time.sleep(10)
        after = rpc(KaggleJobApi.GET_KERNEL, _kernel_body(notebook), token)["metadata"]["currentVersionNumber"]
        if int(after) <= before:
            raise
        answer = {"versionNumber": int(after)}
    if answer.get("error"):
        raise RuntimeError(f"Kaggle did not accept the push: {answer['error']}")
    version = answer.get("versionNumber")
    if version is None:  # the client needs the version to follow the new run: look it up
        version = rpc(KaggleJobApi.GET_KERNEL, _kernel_body(notebook), token)["metadata"]["currentVersionNumber"]
        if int(version) <= before:
            raise RuntimeError("Kaggle accepted the push but shows no new version")
    return int(version)


def gpus_needed(config: dict[str, Any]) -> int:
    """GPUs the run cannot do without: one per process for torchrun, one per experiment that runs at a time for a sweep,
    one for any other GPU run (and where the job counts them itself: nproc 0), none for a CPU run."""
    if not config.get("gpu"):
        return 0
    return int(config.get("nproc") or 1) if config.get("launch") in ("torchrun", "sweep") else 1


GPU_RECHECKS = 2  # nvidia-smi can fail or time out once; ask again before stopping a run for missing GPUs
GPU_RECHECK_S = 5.0


def probe_gpus(config: dict[str, Any]) -> list[dict[str, Any]]:
    """The session's GPUs; when fewer than the run needs, asked again a few times first (a probe that failed once
    must not stop a run and send it back to Kaggle's queue)."""
    found = gpus_static()
    for _ in range(GPU_RECHECKS):
        if len(found) >= gpus_needed(config):
            break
        time.sleep(GPU_RECHECK_S)
        found = gpus_static()
    return found


def gpu_verdict(config: dict[str, Any], found: int) -> str:
    """ "stop" when the session lacks GPUs the run needs; "warn" when a one-process GPU run got 1 of the session's
    2 T4s (it can still run); otherwise "ok"."""
    needed = gpus_needed(config)
    if found < needed:
        return "stop"
    if needed == 1 and found == 1 and not config.get("accelerator"):  # of others, one may be all there are
        return "warn"
    return "ok"


def wrong_gpus(config: dict[str, Any], found: list[dict[str, Any]]) -> str:
    """The T4s that Kaggle gave instead of the --accelerator, in words, or "". It does so without an error for every
    name that it does not honour. Any other GPU is taken to be the right one: what the driver calls the GPUs that
    competitions lend is not known, and a guess could stop a good run."""
    asked, names = config.get("accelerator") or "", [str(gpu.get("name")) for gpu in found]
    if not asked or "T4" in asked or not names or not all(re.search(r"\bT4\b", name) for name in names):
        return ""
    return f"{len(names)}x {names[0]}"


def requeue(config: dict[str, Any], script_path: str) -> dict[str, Any]:
    """After a session without its GPUs: push a copy of this run (same code, settings, inputs, chain position and
    resume point; new run id; next attempt). -> the `handoff` event fields. Never raises: a refusal is reported."""
    retry = config.get("gpu_retry") or {}
    attempt, most = int(retry.get("attempt", 1)), int(retry.get("max", 0))
    result: dict[str, Any] = {"ok": False, "retry": True, "attempt": attempt + 1, "max": most}
    chain = config.get("chain")
    if chain:
        result.update(index=chain["index"], total=chain["total"])
    try:
        if most <= 0:
            raise RuntimeError("re-queue is off (gpu_retries = 0, or no internet in the job)")
        if attempt > most:
            raise RuntimeError(f"retries used up ({most})")
        push = config.get("push")
        if not push:
            raise RuntimeError("the job cannot push a new run: that needs internet in the job")
        token = job_token()
        if not token:
            raise RuntimeError(f"no Kaggle token in this session ({KaggleJobApi.TOKEN_ENV})")
        if push.get("enableGpu"):
            left = quota_left_s(token)
            if left < float(retry.get("min_quota_s", 0)):
                raise RuntimeError(f"only {left / 60:.0f} min of GPU quota left this week")
        with open(script_path, encoding="utf-8") as fh:
            source = fh.read()
        successor = {**config, "run_id": new_run_id(), "gpu_retry": {**retry, "attempt": attempt + 1}}
        version = push_successor(dict(push), successor_script(source, successor), token)
        result.update(ok=True, run_id=successor["run_id"], version=version)
    except Exception as exc:  # reported in the event; the run then stops with the no-GPU message
        result["reason"] = f"{type(exc).__name__}: {exc}"
    return result


def handoff(config: dict[str, Any], exit_code: int, reached: bool, script_path: str) -> dict[str, Any] | None:
    """Push the chain's next run when this one stopped cleanly at its time limit. -> the `handoff` event fields,
    or None when the chain is not meant to continue. Never raises: a failed hand-off is reported, not fatal."""
    chain = config.get("chain")
    if not chain or not chain_continues(exit_code, reached, int(chain["index"]), int(chain["total"])):
        return None
    result: dict[str, Any] = {"ok": False, "index": chain["index"], "total": chain["total"]}
    try:
        files = newest_checkpoint()
        if not files:
            raise RuntimeError(f"no checkpoint in {CHECKPOINT_DIRNAME}/ (save one with kgpu.Checkpointer)")
        token = job_token()
        if not token:
            raise RuntimeError(f"no Kaggle token in this session ({KaggleJobApi.TOKEN_ENV})")
        push = dict(config["push"])
        notebook = push["slug"]
        if push.get("enableGpu"):
            left = quota_left_s(token)
            if left < float(chain.get("min_quota_s", 0)):
                raise RuntimeError(f"only {left / 60:.0f} min of GPU quota left this week")
        with open(script_path, encoding="utf-8") as fh:
            source = fh.read()
        version = own_version(notebook, source, token)
        successor = {
            **config,
            "run_id": new_run_id(),
            "resume": {"session_id": session_id(), "notebook": notebook, "version": version, "files": files},
            "chain": {**chain, "index": int(chain["index"]) + 1},
        }
        if "gpu_retry" in config:  # a new link gets its own retries, whatever this link used
            successor["gpu_retry"] = {**config["gpu_retry"], "attempt": 1}
        image = os.environ.get(KaggleJobApi.IMAGE_ENV)
        successor["resume"]["image"] = image
        if image:
            # Documented as pinning the image; NOT observably honoured by Kaggle (a made-up digest was
            # accepted and ignored), so the successor also compares images itself and reports a change.
            push["dockerImage"] = image
        pushed = push_successor(push, successor_script(source, successor), token)
        result.update(ok=True, run_id=successor["run_id"], version=pushed, files=files)
        result["index"] = successor["chain"]["index"]
    except Exception as exc:  # reported in the event; the attached client may still start the next run
        result["reason"] = f"{type(exc).__name__}: {exc}"
    return result


# -- main ---------------------------------------------------------------------------------------------------------


def main(config: dict[str, Any], payload: str, runtime_files: dict[str, str], script_path: str = "") -> int:
    started = time.time()
    original = json.loads(json.dumps(config))  # as received: the basis for a chain's next run
    static = probe_gpus(config)
    asked = config.get("accelerator")
    if config.get("nproc") == 0:  # one process (in a sweep: experiment) per GPU, on a machine the client does not know
        config["nproc"] = max(1, len(static))
    emit(
        EventType.SESSION,
        session_id=session_id(),
        run_id=config["run_id"],
        gpus=static,
        python=sys.version.split()[0],
        env=identity_env(),
        **({"asked": asked} if asked else {}),
    )
    exit_code = 1
    warned = reached = no_gpu = False
    warn_at = math.inf
    results: dict[str | None, Outcome] = {}  # a sweep's experiments, by name
    sampler = Sampler(config.get("sample_s", 2.0), has_gpu=bool(static), config=config)
    files: list[str] = []
    try:
        instead = wrong_gpus(config, static)
        verdict = "stop" if instead else gpu_verdict(config, len(static))
        if verdict != "ok":
            retry = config.get("gpu_retry") or {}
            emit(EventType.NO_GPU, needed=gpus_needed(config), found=len(static), action=verdict,
                 attempt=int(retry.get("attempt", 1)), max=int(retry.get("max", 0)),
                 **({"asked": asked, "got": instead} if instead else {}))  # fmt: skip
        if verdict == "stop":  # nothing unpacked, installed or run: the session ends within seconds
            no_gpu = True
            if not instead:  # Kaggle would only give the same T4s again
                emit(EventType.HANDOFF, **requeue(original, script_path))
            return exit_code  # the finally below still writes the manifest and the done event
        files = unpack(config, payload)
        install_runtime(runtime_files)
        wanted = config.get("mounts", [])
        mounts = find_mounts(wanted)
        missing = [m["name"] for m in wanted if m["name"] not in mounts]
        if missing:
            raise RuntimeError(f"inputs not found under {INPUT_DIR}: {', '.join(missing)} ({mounted()})")
        if mounts:
            config.setdefault("env", {})[Env.DATA] = mounts[wanted[0]["name"]]
            config["env"][Env.INPUTS] = json.dumps(mounts, sort_keys=True)
        emit(EventType.UNPACKED, files=len(files), mounts=mounts)
        if config.get("resume"):
            fetched = fetch_resume(config["resume"])
            config.setdefault("env", {})[Env.RESUME_DIR] = JobPaths.RESUME_DIR
            resumed: dict[str, Any] = {"from_session": config["resume"]["session_id"], "files": fetched}
            image_from, image_to = config["resume"].get("image"), os.environ.get(KaggleJobApi.IMAGE_ENV)
            if image_from and image_to and image_from != image_to:
                resumed.update(image_from=image_from, image_to=image_to)
            emit(EventType.RESUMED, **resumed)
        if config["launch"] == "ipython":
            with open(posixpath.join(WORK_DIR, config["entry"]), encoding="utf-8") as fh:
                script = notebook_script(fh.read())
            with open(NOTEBOOK_SCRIPT, "w", encoding="utf-8") as fh:
                fh.write(script)
        sampler.start()
        install_dependencies(config)
        limit = float(config["time_limit_s"])
        deadline = started + limit - START_SLACK_S
        warn_at = started + stop_after(limit, float(config["warn_margin_s"]))
        names = {"experiments": [e["name"] for e in config["sweep"]["experiments"]]} if config.get("sweep") else {}
        emit(EventType.PHASE, name="run", deadline=round(deadline), warn_at=round(warn_at), time_limit_s=round(limit),
             chain=bool(config.get("chain")), **names)  # fmt: skip
        secrets = load_secrets(config.get("secrets", []))
        if config["launch"] == "sweep":
            queue = sweep_queue(config, files, deadline, warn_at, secrets)
            results.update(run_queue(queue, int(config["nproc"]), deadline, warn_at, "sweep"))
            exit_code = aggregate_exit(results)
            warned = any(outcome.warned for outcome in results.values())
            reached = any(outcome.time_limit or outcome.too_late for outcome in results.values())
        else:
            exit_code, warned = run_child(config, deadline, warn_at, secrets)
            reached = warned or os.path.exists(stop_note(None))
        sampler.finish()
        handed = handoff(original, exit_code, reached, script_path)
        if handed is not None:
            emit(EventType.HANDOFF, **handed)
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
            **({"accelerator": asked} if asked else {}),
            "python": sys.version.split()[0],
            "packages": package_versions(["torch", "numpy", "transformers", "accelerate", "lightning"]),
            "env": identity_env(),
            "started": started,
            "ended": time.time(),
            "exit_code": exit_code,
            "deadline_signal_sent": warned,
            "time_limit_reached": reached,
            "inputs": config.get("inputs", []),  # what --data resolved to (dataset version, content SHA-256)
            "usage": usage_records(config) or None,  # number formats and data waits the program counted
            "resumed_from": (config.get("resume") or {}).get("session_id"),
            "chain": {k: v for k, v in (config.get("chain") or {}).items() if k != "push"} or None,
            **({"no_gpu": True} if no_gpu else {}),
            **({"experiments": experiment_summary(config, results)} if config.get("launch") == "sweep" else {}),
        }
        programs = read_started(config, warn_at)
        if programs:
            manifest["started_programs"] = programs
        outputs = output_sizes()
        manifest["outputs"] = outputs
        with open(posixpath.join(WORK_DIR, JobPaths.MANIFEST), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=1)
        emit(
            EventType.DONE,
            exit=exit_code,
            deadline_signal_sent=warned,
            time_limit_reached=reached,
            seconds=round(time.time() - started, 1),
            output_files=len(outputs) + 1,  # and the manifest itself
            output_bytes=sum(outputs.values()),
            **({"started": programs} if programs else {}),
            **({"no_gpu": True} if no_gpu else {}),
        )
    return exit_code


def output_sizes(root: str = WORK_DIR) -> dict[str, int]:
    """Every file the session will save, relative path -> bytes. Kaggle's output listing has no sizes (and its
    download URLs answer HEAD with 404), so this is how the client learns what a download will cost."""
    sizes: dict[str, int] = {}
    for folder, _dirs, names in os.walk(root):
        for name in names:
            path = os.path.join(folder, name)
            with contextlib.suppress(OSError):
                sizes[os.path.relpath(path, root).replace(os.sep, "/")] = os.path.getsize(path)
    return sizes


if __name__ == "__main__":
    sys.exit(main(KGPU_CONFIG, KGPU_PAYLOAD, KGPU_RUNTIME, __file__))  # type: ignore[name-defined]  # noqa: F821
