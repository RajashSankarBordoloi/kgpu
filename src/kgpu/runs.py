"""The run lifecycle: prepare -> submit -> follow -> finish (pull outputs). No terminal output here.

Each run has a record at <project>/.kgpu/runs/<run id>.json (written atomically: temp file, fsync, replace) and
a full log at <run id>.log, appended as lines arrive. Its number is in <project>/.kgpu/numbers (numbering.py), its
outputs go to <project>/outputs/<number>-<script>/. The record keeps every state change with its time, so a
run can be traced and debugged afterwards, and re-attached after the client crashed or the user detached.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import json
import os
import shutil
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import IO, TYPE_CHECKING, Any, TextIO

from kgpu import __version__
from kgpu.config import Settings
from kgpu.errors import KgpuError, NetworkError, QuotaError, TooManyRequestsError, UsageError
from kgpu.events import Event, read_line
from kgpu.files import atomic_write_text, locked, read_file, replace_file
from kgpu.inputs import HashCache, Input, parse_input, resolve, upload_code
from kgpu.kaggle_types import TERMINAL_STATES, KernelRef, LogLine, OwnItem, PushSpec
from kgpu.launch import LaunchPlan, plan_launch, plan_sweep
from kgpu.numbering import KGPU_FOLDER, Numbers, folder_name, is_number
from kgpu.packing import (
    Bundle,
    build_bundle,
    import_paths,
    inline_script,
    matches,
    module_entry,
    notebook_slug,
    pyproject_dependencies,
    render_job_script,
)
from kgpu.patience import Patience
from kgpu.protocol import (
    CHECKPOINT_DIRNAME,
    DEFAULT_ACCELERATOR,
    Env,
    EventType,
    JobPaths,
    KaggleJobApi,
    list_checkpoints,
    new_run_id,
)
from kgpu.style import DOCS
from kgpu.sweep import SweepFile

if TYPE_CHECKING:
    from kgpu.kaggle_client import Kaggle

RECORD_SCHEMA = 1
STATUS_POLL_S = 5.0
# A queued session has no log yet: Kaggle holds a log-stream request about 120 s, then answers 400 (seen when a T4
# run waited for a machine). So following waits while the run is QUEUED, asking this often.
QUEUE_POLL_S = 15.0
QUEUE_FIRST_NOTICE_S = 30.0  # a normal start leaves the queue within seconds: say nothing before this
QUEUE_NOTICE_EVERY_S = 120.0
AS_READ = "_as_read"  # on a record in use, not saved: its fields when it was read, to know what changed since
COPY_BYTES = 1 << 20
OLD_PART_S = 24 * 3600.0  # a log part this old belongs to a command that was killed: a run lasts 12 h at most
INPUTS_CACHE = "inputs.json"  # in the state dir: file hashes and what each dataset holds (inputs.HashCache)
SMOKE_TIME_S = (
    300  # a free test's (`kgpu try`) default time limit: long enough to import, load data and take some steps
)

# What Kaggle's CPU image raises at a script's first GPU-only step (seen there 2026-12-19; its torch is CPU-only).
# A free test that stops on one of these got through everything before that step.
GPU_ONLY_ERRORS = (
    "Torch not compiled with CUDA enabled",  # .cuda(), device="cuda"
    "environment variable RANK expected, but not set",  # init_process_group outside torchrun
    "Your setup doesn't support bf16/gpu",  # TrainingArguments(bf16=True)
    "Cannot access accelerator device when none is available",  # torch.accelerator (seen on Kaggle, 2026-12-25)
)


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _iso(unix_time: float) -> str:
    return datetime.fromtimestamp(unix_time, UTC).isoformat(timespec="seconds")


@dataclass
class RunRecord:
    run_id: str
    notebook: str  # owner/slug
    version: int
    entry: str
    args: list[str]
    gpu: bool
    launch: str
    nproc: int
    launch_reason: str
    time_limit_s: int
    bundle_sha256: str
    bundle_files: dict[str, str]  # path -> sha256, to skip unchanged code when downloading outputs
    client_version: str = __version__
    schema: int = RECORD_SCHEMA
    state: str = "PUSHED"
    failure: str = ""
    session_id: int | None = None
    exit_code: int | None = None
    deadline_signal_sent: bool = False
    time_limit_reached: bool = False  # the program ran until its time limit (a chain continues only then)
    # The time of the log's last line, in seconds since the session began. Kaggle's quota charge was this plus 0.6 to
    # 0.9 s in 12 of 12 runs of 22 s to 69 min (2026-12-18 to 12-22), so it is what the run itself used.
    session_s: float | None = None
    quota_before_s: float | None = None  # the whole account's use this week, at the push and after the end:
    quota_after_s: float | None = None  # the difference also contains any other run of that time
    quota_left_s: float | None = None  # the account's GPU quota left this week, at the push
    inputs: list[dict[str, Any]] | None = None  # what --data resolved to (None: recorded by an older kgpu)
    experiments: list[dict[str, Any]] | None = None  # a sweep's: name and args (None: made by kgpu before 0.6.0)
    rest_of: str | None = None  # `kgpu sweep --rest`: the run id of the sweep it continues
    outputs_dir: str | None = None
    chain_parent: str | None = None  # run id this run resumed from
    chain_index: int = 1  # position in its chain (1 = first)
    chain_total: int = 1  # runs the chain may have (kgpu run --chain N)
    successor: str | None = None  # run id of the chain's next run, once known
    handoff: dict[str, Any] | None = None  # the job's `handoff` event: how it pushed the next run, or why not
    gpu_attempt: int = 1  # 2, 3, ...: the job re-queued itself after a session without its GPUs
    gpu_retries: int = 0  # re-queues this run may make (the job's gpu_retry.max)
    no_gpu: dict[str, Any] | None = None  # the job's `no_gpu` event when it stopped for missing GPUs
    image: str | None = None  # Kaggle image digest the session ran on
    smoke: bool = False  # a free test (`kgpu try`): no GPU, short
    log_read: bool = False
    output_files: int | None = None  # what the session saved, from its `done` event
    output_bytes: int | None = None  # the whole log of the ended session has been read (no more events to come)
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ref(self) -> KernelRef:
        owner, slug = self.notebook.split("/", 1)
        return KernelRef(owner, slug)

    @property
    def command(self) -> str | None:
        """The kgpu command that started it, as typed. None: started by a kgpu before 0.7.0. It is in the history and
        not a field, because kgpu up to 0.6.0 cannot read a record with a field it does not know."""
        return next((h["command"] for h in self.history if h.get("command")), None)

    @property
    def accelerator(self) -> str | None:
        """The --accelerator it asked for; None: the T4s of a normal run. In the history like the command."""
        return next((h["accelerator"] for h in self.history if h.get("accelerator")), None)

    @property
    def wrong_gpus(self) -> str:
        """The GPUs that Kaggle gave instead of that one ("2x Tesla T4"); the job stops then. "" if it did not."""
        return str((self.no_gpu or {}).get("got") or "")

    @property
    def lent(self) -> str | None:
        """The GPU that a competition lends, if the run was for one and did not get T4s instead. Kaggle counts the time
        on it at a rate of its own, which it can change and which nothing in its API says."""
        return None if self.wrong_gpus else self.accelerator

    @property
    def fetch(self) -> dict[str, list[str]]:
        """What its command said about the results to download (--pull, --exclude), for `kgpu attach`. In the history
        for the same reason as the command."""
        return next((h["fetch"] for h in self.history if h.get("fetch")), {})

    @property
    def finished(self) -> bool:
        return self.state in TERMINAL_STATES

    @property
    def gpu_time_s(self) -> float | None:
        """GPU quota this run used: 0 if it never started, None if it is unknown (still going on, its log was not read
        to the end, or it ran on a lent GPU)."""
        if not (self.gpu and self.finished):
            return None
        if not (self.session_id or self.session_s):
            return 0.0
        return None if self.lent else self.session_s

    @property
    def may_have_successor(self) -> bool:
        """Whether this run's job may have pushed a run that its record does not know of yet: a chain's next link,
        or a re-queue after no GPU. The latter is ruled out once the log was followed to its `done` event, so only
        a run not followed that far, or one that stopped for missing GPUs, is worth reading again."""
        if self.successor or self.log_read or self.wrong_gpus:  # with the wrong GPUs the job does not try again
            return False
        retry = self.gpu and self.gpu_attempt <= self.gpu_retries and (self.no_gpu or self.exit_code is None)
        return self.chain_index < self.chain_total or bool(retry)

    def note(self, what: str, **details: Any) -> None:
        self.history.append({"at": now_utc(), "what": what, **details})


RECORD_FIELDS = frozenset(f.name for f in fields(RunRecord))


def _merged(saved: dict[str, Any], mine: dict[str, Any], as_read: dict[str, Any] | None) -> dict[str, Any]:
    """The record on disk plus this process's own changes to it."""
    if as_read is None:  # this process made the record new, and another one was faster
        return {**mine, **saved}
    changed = {name: value for name, value in mine.items() if value != as_read[name]}
    if "history" in changed:  # it only grows: add the new entries
        new = [entry for entry in mine["history"][len(as_read["history"]) :] if entry not in saved["history"]]
        changed["history"] = saved["history"] + new
    if saved["state"] in TERMINAL_STATES:  # an ended run stays ended
        changed.pop("state", None)
        changed.pop("failure", None)
    return {**saved, **changed}


class RunStore:
    """Run records of one project."""

    def __init__(self, root: Path, settings: Settings) -> None:
        self.root = root
        self.command: str | None = None  # the kgpu command that is running, kept in the runs it starts
        self.fetch: dict[str, list[str]] = {}  # its --pull and --exclude, kept there too
        self.dir = root / settings.state_dir / "runs"
        self.outputs = root / settings.outputs_dir
        self._numbers = Numbers(root / settings.state_dir / "numbers", self.outputs)

    def record_path(self, run_id: str) -> Path:
        return self.dir / f"{run_id}.json"

    def log_path(self, run_id: str) -> Path:
        return self.dir / f"{run_id}.log"

    def save(self, record: RunRecord) -> None:
        """Write what this process changed since it read the record. Another kgpu command (a second window that
        follows the run, `kgpu runs`) may have saved its own changes meanwhile: those stay, and `record` gets them."""
        path = self.record_path(record.run_id)
        with locked(self.dir.parent / "lock"):
            mine, unknown = asdict(record), {}
            if path.is_file():
                saved = json.loads(read_file(path))
                for name, value in _merged(saved, mine, getattr(record, AS_READ, None)).items():
                    if name in RECORD_FIELDS:
                        setattr(record, name, value)
                    else:
                        unknown[name] = value  # of a newer kgpu: kept as it is
            atomic_write_text(path, json.dumps({**unknown, **asdict(record)}, indent=1, sort_keys=True))
            self._remember(record)

    def _remember(self, record: RunRecord) -> None:
        setattr(record, AS_READ, asdict(record))

    def read_log(self, run_id: str) -> str:
        """The saved log; while a command is still following the run, what it has written so far. As the program wrote
        it: a progress bar redraws itself with bare carriage returns, which are no line ends."""
        longest = ""
        for path in (*self.dir.glob(f"{run_id}.log.*.part"), self.log_path(run_id)):
            with contextlib.suppress(FileNotFoundError):  # a command has just finished it
                longest = max(longest, read_file(path), key=len)
        return longest

    @contextlib.contextmanager
    def writing_log(self, run_id: str) -> Iterator[TextIO]:
        """Each command that follows the run writes a file of its own; at the end the longest one is the run's log."""
        path = self.log_path(run_id)
        self.dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=self.dir, prefix=path.name + ".", suffix=".part")
        part = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                yield fh
        finally:
            with locked(self.dir.parent / "lock"):
                if not path.is_file() or part.stat().st_size >= path.stat().st_size:
                    replace_file(part, path)
                else:
                    part.unlink()
            for left in self.dir.glob(f"{run_id}.log.*.part"):  # of a command that was killed
                with contextlib.suppress(OSError):
                    if time.time() - left.stat().st_mtime > OLD_PART_S:
                        left.unlink()

    def check_writable(self) -> None:
        test = self.dir / "test"
        try:
            atomic_write_text(test, "x" * 10_000)
            test.unlink()
        except OSError as exc:
            raise UsageError(f"kgpu cannot write to {self.dir}: {exc}.", "Nothing was started.") from exc

    def exists(self, run_id: str) -> bool:
        return self.record_path(run_id).is_file()

    def numbers(self) -> dict[str, int]:
        """{run id: number} of every run of this project."""
        return self._numbers.give(sorted(p.stem for p in self.dir.glob("*.json")) if self.dir.is_dir() else [])

    def number(self, run_id: str) -> int:
        return self.numbers().get(run_id) or self._numbers.give([run_id])[run_id]

    def results_dir(self, record: RunRecord) -> Path:
        """Where the run's outputs go. Downloaded again, they go to the folder they already have."""
        for before in (Path(record.outputs_dir) if record.outputs_dir else None, self.outputs / record.run_id):
            if before is not None and before.is_dir() and before.parent.resolve() == self.outputs.resolve():
                return before
        what = "sweep" if record.launch == "sweep" else record.entry
        return self.outputs / folder_name(self.number(record.run_id), what)

    def add_successor(self, parent: RunRecord) -> RunRecord:
        """Record the run a job pushed itself (from its `handoff` event: a chain's next link, or a re-queue after a
        session without its GPUs, which keeps its chain position and resume point), once."""
        assert parent.successor and parent.handoff
        if self.exists(parent.successor):
            return self._read(self.record_path(parent.successor))
        retry = bool(parent.handoff.get("retry"))
        child = replace(
            parent,
            run_id=parent.successor,
            version=int(parent.handoff["version"]),
            state="PUSHED",
            failure="",
            session_id=None,
            exit_code=None,
            deadline_signal_sent=False,
            time_limit_reached=False,
            session_s=None,
            quota_before_s=None,
            quota_after_s=None,
            quota_left_s=None,
            outputs_dir=None,
            chain_parent=parent.chain_parent if retry else parent.run_id,
            chain_index=int(parent.handoff.get("index", parent.chain_index)),
            gpu_attempt=int(parent.handoff["attempt"]) if retry else 1,
            no_gpu=None,
            successor=None,
            handoff=None,
            image=None,
            log_read=False,
            output_files=None,
            output_bytes=None,
            history=[],
        )
        more: dict[str, Any] = {"retry_of": parent.run_id} if retry else {}
        more |= {"command": parent.command} if parent.command else {}
        more |= {"accelerator": parent.accelerator} if parent.accelerator else {}
        more |= {"fetch": parent.fetch} if parent.fetch else {}
        if isinstance(pushed := parent.handoff.get("t"), int | float):  # the job's time: this can be hours later
            more["at"] = _iso(pushed)
        child.note("pushed", version=child.version, by_run=parent.run_id, **more)
        self.save(child)
        return child

    def all(self) -> list[RunRecord]:
        if not self.dir.is_dir():
            return []
        return [self._read(p) for p in sorted(self.dir.glob("*.json"))]

    def _read(self, path: Path) -> RunRecord:
        data = json.loads(read_file(path))
        if data.get("schema") != RECORD_SCHEMA:
            raise UsageError(f"{path} was written by an incompatible kgpu version.")
        record = RunRecord(**{name: value for name, value in data.items() if name in RECORD_FIELDS})
        self._remember(record)
        return record

    def find(self, key: str | None) -> RunRecord:
        """By number, run id or unique id prefix, or None for the most recent run."""
        runs = self.all()
        if not runs:
            raise UsageError("No runs in this project yet.", "Start one with `kgpu run train.py`.")
        if key is None:
            return runs[-1]
        if is_number(key):  # never the start of an id: `kgpu stop 2` must not stop run 20261218-... instead
            numbers = self.numbers()
            for run in runs:
                if numbers[run.run_id] == int(key):
                    return run
            raise UsageError(f"There is no run {key} in this project.", "`kgpu runs` lists them.")
        matches = [r for r in runs if r.run_id == key] or [r for r in runs if r.run_id.startswith(key)]
        if len(matches) != 1:
            if matches:
                raise UsageError(f"Several runs match {key!r}.", "Use the run's number, see `kgpu runs`.")
            raise UsageError(f'There is no run "{key}" in this project.', "`kgpu runs` lists them.")
        return matches[0]


@dataclass(frozen=True)
class Prepared:
    root: Path
    bundle: Bundle
    plan: LaunchPlan
    entry: str
    args: list[str]
    script: str
    ref: KernelRef
    run_id: str
    warnings: list[str]
    config: dict[str, Any]  # what the job receives (also the basis for the next run of a chain)
    inputs: tuple[Input, ...] = ()  # --data, resolved into sources by stage()
    rest_of: str | None = None  # a sweep's --rest: the first sweep's run id
    sources: dict[str, list[str]] = field(default_factory=dict)  # "dataset" | "competition" | "model" -> refs

    @property
    def program(self) -> str:
        """The program as the user named it: the script, or -m and the module."""
        module = self.config.get("module")
        return f"-m {module}" if module else self.entry


def install_notes(root: Path, settings: Settings) -> list[tuple[str, str]]:
    """What the job will install, as ("info" | "warn", message) lines for the user."""
    requirements = root / "requirements.txt"
    if not settings.install_requirements:
        return []
    parts = ["requirements.txt"] if requirements.is_file() else []
    dependencies = pyproject_dependencies(root)
    if dependencies:
        noun = "package" if len(dependencies) == 1 else "packages"
        parts.append(f"{len(dependencies)} {noun} from pyproject.toml ({', '.join(dependencies)})")
    notes = [("info", "installs in the job: " + ", then ".join(parts))] if parts else []
    if dependencies is None and not parts:
        notes.append(("warn", "pyproject.toml's dependencies are dynamic, so kgpu cannot read them: list them in "
                              "requirements.txt to have them installed in the job"))  # fmt: skip
    own_wheels = requirements.is_file() and "--find-links" in requirements.read_text("utf-8", errors="replace")
    if parts and not settings.internet and not own_wheels:
        notes.append(("warn", "no internet in the job: pip can install only what Kaggle's machine already has, and the "
                              "run stops if it needs more. How to send packages along: "
                              f"{DOCS}data-and-secrets.md#packages-without-internet"))  # fmt: skip
    return notes


CHAIN_CONFIG_HEADROOM = 4096  # room for the details a job adds when it pushes its successor (resume, attempt)


def config_headroom(config: dict[str, Any]) -> int:
    """Script room a job needs to push its own successor: a chain's next run, or a re-queue after no GPU."""
    retries = (config.get("gpu_retry") or {}).get("max", 0)
    return CHAIN_CONFIG_HEADROOM if config.get("chain") or retries or "push" in config else 0


def push_spec(
    ref: KernelRef, code: str, plan: LaunchPlan, settings: Settings, sources: dict[str, list[str]] | None = None
) -> PushSpec:
    sources = sources or {}
    return PushSpec(
        ref=ref,
        code=code,
        gpu=plan.gpu,
        accelerator=plan.accelerator or DEFAULT_ACCELERATOR,
        internet=settings.internet,
        timeout_s=settings.time_limit_s,
        dataset_sources=list(sources.get("dataset", [])),
        competition_sources=list(sources.get("competition", [])),
        model_sources=list(sources.get("model", [])),
    )


def local_folders(inputs: Iterable[Input]) -> tuple[Path, ...]:
    """The --data folders: they go up as datasets, not with the code."""
    return tuple(Path(i.ref) for i in inputs if i.kind == "local")


def lent_to(accelerator: str | None, inputs: Iterable[Input], gpus: int | None) -> str | None:
    """The GPU to ask for (None: the T4s), if the run may ask for it: the competitions that lend one say that using it
    for anything else can get the account banned."""
    if accelerator is None or gpus == 0:
        return None
    if not any(i.kind == "competition" for i in inputs):
        raise UsageError(
            f"Kaggle lends {accelerator} for work on certain competitions, and this run names no competition.",
            "Add --data competition:NAME. Using a lent GPU for anything else can get your Kaggle account banned.",
        )
    if gpus == 2:
        raise UsageError(
            f"--gpus 2 means Kaggle's two T4s, and kgpu does not know how many GPUs a machine with {accelerator} has.",
            "Leave it out: code that can use several GPUs gets one process on each. --gpus 1 starts one process.",
        )
    return accelerator


def prepare(
    kaggle: Kaggle,
    root: Path,
    entry: Path | None,
    args: list[str],
    gpus: int | None,
    settings: Settings,
    chain: int = 1,
    smoke: bool = False,
    module: str | None = None,
    sweep: SweepFile | None = None,
    launch: str | None = None,
) -> Prepared:
    """Pack the project and plan the launch. Offline: nothing is sent (see stage()).
    The program is the script `entry`, or with `module` the file `python -m module` would run.
    With `sweep`, the program is the sweep's script, run once per experiment (see kgpu.sweep)."""
    if sweep is not None:
        if module:
            raise UsageError("A sweep runs a script, not a module.", "Use kgpu run -m for a single module run.")
        if smoke or chain > 1:
            raise UsageError("A sweep is one session with several experiments: leave out --chain.")
        if gpus == 1:
            raise UsageError("A sweep gives each experiment one GPU of the session.", "Use --gpus 2 (default) or 0.")
        entry = root / sweep.script
    rel = ""
    if not module:
        if entry is None:
            raise UsageError("Name a script or a module.", "Usage: kgpu run train.py, or kgpu run -m pkg.train")
        entry = entry.resolve()
        try:
            rel = entry.relative_to(root).as_posix()
        except ValueError:
            raise UsageError(
                f"{entry} is outside the project folder {root}.",
                "cd into the folder of the project the script belongs to, and run kgpu there.",
            ) from None
    inputs = tuple(parse_input(text, root) for text in settings.data)
    accelerator = lent_to(settings.accelerator, inputs, gpus)
    needed = [rel] if rel else [f"{base}{module.replace('.', '/')}{end}" for base in ("", "src/")
                                for end in (".py", "/__main__.py") if module]  # fmt: skip
    if settings.install_requirements:
        needed.append("requirements.txt")
    bundle = build_bundle(root, local_folders(inputs), settings.send, tuple(needed))
    if module:
        rel = module_entry(bundle.files, module, import_paths(bundle.files))
    elif rel not in bundle.files:
        raise UsageError(f"There is no {rel} in {root}.")
    plan = (
        plan_sweep(len(sweep.experiments), gpus != 0, accelerator)
        if sweep is not None
        else plan_launch(root, bundle.files, gpus, rel, launch, accelerator)
    )
    run_id = new_run_id()
    config = {
        "run_id": run_id,
        "client_version": __version__,
        "entry": rel,
        "args": args,
        "launch": plan.launch,
        "nproc": plan.nproc,
        "time_limit_s": settings.time_limit_s,
        "warn_margin_s": settings.warn_margin_s,
        "sample_s": settings.sample_interval_s,
        "requirements": settings.install_requirements,
        "code": {"kind": "inline", "sha256": bundle.sha256},
        "mounts": [],
    }
    dependencies = pyproject_dependencies(root) if settings.install_requirements else None
    if dependencies:
        config["pip"] = dependencies
    if not settings.internet:
        config["offline"] = True
    if accelerator:
        config["accelerator"] = accelerator
    paths = import_paths(bundle.files)
    if paths:
        config["paths"] = paths
    if module:
        config["module"] = module
    if plan.gpu and settings.lint:
        config["usage"] = True  # count number formats and data waits in the program (job/usage.py)
    if settings.lint:
        config["started"] = True  # note which Python programs the program starts, and which fail
    if smoke:
        config["env"] = {Env.SMOKE: "1"}
    if settings.secrets:
        config["secrets"] = list(settings.secrets)  # names only: the job reads the values from Kaggle itself
    ref = KernelRef(kaggle.username, settings.notebook or notebook_slug(root.name))
    if chain > 1:
        if not settings.internet:
            raise UsageError(
                "--chain needs internet access in the job: each run fetches the previous run's checkpoint.",
                "Leave out --no-internet (or set internet = true in kgpu.toml).",
            )
        config["chain"] = {"index": 1, "total": chain, "min_quota_s": settings.min_quota_s}
    if sweep is not None:  # the job gives each experiment the GPU that is free when its turn comes
        config["sweep"] = {
            "experiments": [
                {
                    "name": experiment.name,
                    "args": list(experiment.args),
                    "dir": f"experiments/{experiment.name}",
                }
                for experiment in sweep.experiments
            ]
        }
    config["gpu"] = plan.gpu
    if plan.gpu:  # re-queue from inside the job when Kaggle starts it without its GPUs (needs internet to push)
        retries = settings.gpu_retries if settings.internet else 0
        config["gpu_retry"] = {"attempt": 1, "max": retries, "min_quota_s": settings.min_quota_s}
    warnings = []
    if accelerator and settings.internet:
        warnings.append("internet is on: competitions that lend a GPU usually want it off, and Kaggle may not give you "
                        f"{accelerator} otherwise (--no-internet)")  # fmt: skip
    return Prepared(root, bundle, plan, rel, args, "", ref, run_id, warnings, config, inputs)


def stage(
    kaggle: Kaggle,
    prepared: Prepared,
    settings: Settings,
    info: Callable[[str], None],
    on_bytes: Callable[[int], None] | None = None,
) -> Prepared:
    """Upload what the run needs besides the script (changed --data folders; the code itself when it is too large
    to inline) and build the job script."""
    cache = HashCache(prepared.root / settings.state_dir / INPUTS_CACHE)
    resolved = resolve(kaggle, list(prepared.inputs), prepared.root.name, cache, info, on_bytes)
    config = {**prepared.config, "mounts": resolved.mounts, "inputs": resolved.provenance}
    sources = {
        "dataset": resolved.dataset_sources,
        "competition": resolved.competition_sources,
        "model": resolved.model_sources,
    }

    def add_push() -> None:  # the job pushes its own successor with these fields; they count toward the size
        if config_headroom(config):
            config["push"] = kaggle.save_fields(push_spec(prepared.ref, "", prepared.plan, settings, sources))

    add_push()
    if inline_script(config, prepared.bundle, config_headroom(config)) is None:
        ref, name, version = upload_code(kaggle, prepared.bundle.zip_bytes, prepared.bundle.sha256,
                                         prepared.root.name, cache, info)  # fmt: skip
        config["code"] = {
            "kind": "dataset",
            "ref": ref,
            "slug": ref.split("/", 1)[1],
            "version": version,
            "file": name,
            "sha256": prepared.bundle.sha256,
        }
        sources["dataset"] = [*sources["dataset"], ref]
        add_push()  # again: the code's dataset is now one of the sources
    return replace(prepared, script=_script(config, prepared.bundle), config=config, sources=sources)


def _script(config: dict[str, Any], bundle: Bundle) -> str:
    if config["code"]["kind"] != "inline":
        return render_job_script(config, "")
    script = inline_script(config, bundle, config_headroom(config))
    if script is None:  # stage() moves a bundle this large to a dataset; reaching here is a bug
        raise UsageError(f"The zipped project ({bundle.raw_bytes / 1e6:.2f} MB) does not fit in one Kaggle script.")
    return script


def own_exit_code(record: RunRecord, log_text: str) -> bool:
    """Whether the program ended with a code that only its author can explain, as in sys.exit(10) for "unfinished, the
    results are saved". Not the codes with a common meaning: 1 and 2 (errors), 120 (Python could not write its last
    output), from 126 on (a shell's, and signals). Nor if kgpu knows of an error, in the log or in a program that
    this one started (the code may count them), or if something else ended the run."""
    code = record.exit_code
    started = [h["started"] for h in record.history if isinstance(h.get("started"), dict)]
    return (
        code is not None
        and 2 < code < 126
        and code != 120
        and record.state == "ERROR"  # what Kaggle makes of every code but 0; not cancelled
        and record.launch != "sweep"  # its code is kgpu's own
        and not record.time_limit_reached
        and not any(h.get("what") == "bootstrap_error" for h in record.history)
        and not any(found.get("failed") for found in started)
        and "Traceback (most recent call last)" not in log_text
    )


def smoke_verdict(record: RunRecord, log_text: str) -> tuple[bool, str]:
    """Whether a free test found the script ready for a GPU run, and why, in words."""
    took = next((h.get("seconds") for h in reversed(record.history) if h.get("what") == "done"), None)
    after = f" after {took:.0f} s" if isinstance(took, int | float) else ""
    if record.state == "COMPLETE" and record.exit_code == 0:
        if record.time_limit_reached:
            return True, f"ran{after} without an error until the test's time limit stopped it"
        return True, f"finished on CPU without an error{after}"
    if record.deadline_signal_sent and "Traceback (most recent call last)" not in log_text:
        return True, (
            f"ran{after} without an error until the test's time limit stopped it (it did not finish: "
            "give it longer with --time if you want to see it end)"
        )
    hit = next((e for e in GPU_ONLY_ERRORS if e in log_text), None)
    if hit:
        return True, (
            f"got through imports and setup, then stopped at the first GPU-only step ({hit!r}); "
            "that is expected on a CPU session"
        )
    if own_exit_code(record, log_text):
        return False, f"your program ended with exit code {record.exit_code}{after}; what that means is up to it"
    return False, "the error above would also stop the GPU run"


def checkpoint_files(outputs: Path) -> dict[str, str]:
    """The newest checkpoint a run saved (kgpu.Checkpointer layout), as {path in outputs: sha256}."""
    folder = outputs / CHECKPOINT_DIRNAME
    newest = list_checkpoints(str(folder))[-1:]
    return {f"{CHECKPOINT_DIRNAME}/{n}": hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in newest}


def next_link(prepared: Prepared, previous: RunRecord, checkpoints: dict[str, str]) -> Prepared:
    """The next run of a chain: the same code bundle and settings, resuming from the previous run's checkpoint."""
    if previous.session_id is None:
        raise UsageError("The previous run has no session id, so its checkpoint cannot be fetched.")
    run_id = new_run_id()
    resume = {
        "session_id": previous.session_id,
        "notebook": previous.notebook,
        "version": previous.version,
        "image": previous.image,
        "files": checkpoints,
    }
    config = {**prepared.config, "run_id": run_id, "resume": resume}
    if "chain" in config:
        config["chain"] = {**config["chain"], "index": previous.chain_index + 1}
    script = _script(config, prepared.bundle)
    return replace(prepared, script=script, run_id=run_id, warnings=[], config=config)


def check_quota(kaggle: Kaggle, prepared: Prepared, settings: Settings, runs: int = 1) -> tuple[float, float] | None:
    """Refuse a GPU run that cannot do useful work; warn when the time limit (times `runs` run side by side)
    exceeds what is left."""
    if not prepared.plan.gpu:
        return None
    quota = kaggle.quota()
    left = quota.remaining.total_seconds()
    if left < settings.min_quota_s:
        raise QuotaError(
            f"Only {left / 60:.0f} min of GPU quota left this week.",
            f"It resets {quota.refresh_at:%a %Y-%m-%d %H:%M} UTC. CPU runs (--gpus 0) cost no GPU quota.",
        )
    if settings.time_limit_s * runs > left:
        what = (
            f"{runs} runs x {settings.time_limit_s / 3600:.1f} h"
            if runs > 1
            else (f"Time limit {settings.time_limit_s / 3600:.1f} h")
        )
        prepared.warnings.append(f"{what} is more than the {left / 3600:.1f} h of GPU quota left.")
    return quota.used.total_seconds(), left


def submit(
    kaggle: Kaggle, store: RunStore, prepared: Prepared, settings: Settings, parent: RunRecord | None = None
) -> RunRecord:
    quota = check_quota(kaggle, prepared, settings)
    if not prepared.script:
        raise UsageError("internal: the run was not staged before submitting")  # stage() builds the script
    spec = push_spec(prepared.ref, prepared.script, prepared.plan, settings, prepared.sources)
    if parent is not None and parent.image:
        spec = replace(spec, docker_image=parent.image)  # see protocol: requested, not guaranteed; compared in-job
    store.check_writable()  # before the push: a run that cannot be noted down would be lost to kgpu
    version = kaggle.push(spec)
    chain = prepared.config.get("chain") or {}
    retry = prepared.config.get("gpu_retry") or {}
    record = RunRecord(
        run_id=prepared.run_id,
        notebook=str(prepared.ref),
        version=version,
        entry=prepared.program,
        args=prepared.args,
        gpu=prepared.plan.gpu,
        launch=prepared.plan.launch,
        nproc=prepared.plan.nproc,
        launch_reason=prepared.plan.reason,
        time_limit_s=settings.time_limit_s,
        bundle_sha256=prepared.bundle.sha256,
        bundle_files=prepared.bundle.file_hashes,
        quota_before_s=quota[0] if quota else None,
        quota_left_s=quota[1] if quota else None,
        inputs=prepared.config.get("inputs") or [],
        experiments=(prepared.config.get("sweep") or {}).get("experiments"),
        rest_of=prepared.rest_of,
        chain_parent=parent.run_id if parent else None,
        chain_index=int(chain.get("index", 1)),
        chain_total=int(chain.get("total", 1)),
        gpu_attempt=int(retry.get("attempt", 1)),
        gpu_retries=int(retry.get("max", 0)),
        smoke=(prepared.config.get("env") or {}).get(Env.SMOKE) == "1",
    )
    asked = {"command": store.command, "fetch": store.fetch, "accelerator": prepared.plan.accelerator}
    record.note("pushed", version=version, **{name: value for name, value in asked.items() if value})
    try:
        store.save(record)
    except OSError as exc:  # it runs, and without a record no kgpu command could find it again
        raise KgpuError(
            f"The run has started on Kaggle, but kgpu could not note it down here: {exc}.",
            f"Watch or cancel it on its page: {record.ref.url} (version {version})",
        ) from exc
    store.numbers()  # take the number now: runs are numbered in the order they start
    return record


def _apply_event(record: RunRecord, event: Event) -> bool:
    """Update the record from a job event. True if the record changed."""

    def seen(what: str, **details: Any) -> None:
        """Noted with the time it happened, and once: a run that is watched again repeats all its events."""
        at = event.data.get("t")
        entry = {"at": _iso(at) if isinstance(at, int | float) else now_utc(), "what": what, **details}
        if entry not in record.history:
            record.history.append(entry)

    if event.type == EventType.SESSION and event.data.get("session_id"):
        record.session_id = int(event.data["session_id"])
        record.image = (event.data.get("env") or {}).get(KaggleJobApi.IMAGE_ENV) or record.image
        if not record.finished:  # a log read after the end replays this event: keep the final state
            record.state = "RUNNING"
        seen("session", session_id=record.session_id, gpus=event.data.get("gpus"))
        return True
    if event.type == EventType.DEADLINE:
        record.deadline_signal_sent = True
        seen("deadline", action=event.data.get("action"))
        return True
    if event.type == EventType.DONE:
        record.exit_code = int(event.data.get("exit", 1))
        record.deadline_signal_sent = record.deadline_signal_sent or bool(event.data.get("deadline_signal_sent"))
        record.time_limit_reached = bool(event.data.get("time_limit_reached", record.deadline_signal_sent))
        if isinstance(event.data.get("output_bytes"), int):
            record.output_files, record.output_bytes = int(event.data["output_files"]), event.data["output_bytes"]
        programs = event.data.get("started")
        seen("done", exit=record.exit_code, seconds=event.data.get("seconds"),
             **({"started": programs} if isinstance(programs, dict) else {}))  # fmt: skip
        return True
    if event.type == EventType.RESUMED:
        changed = {k: event.data[k] for k in ("image_from", "image_to") if k in event.data}
        seen("resumed", from_session=event.data.get("from_session"), files=event.data.get("files"), **changed)
        return True
    if event.type == EventType.HANDOFF:
        record.handoff = dict(event.data)
        if event.data.get("ok") and event.data.get("run_id"):
            record.successor = str(event.data["run_id"])
        seen("handoff", **event.data)
        return True
    if event.type == EventType.NO_GPU:
        fields = {k: v for k, v in event.data.items() if k not in ("v", "type", "t")}
        if fields.get("action") == "stop":
            record.no_gpu = fields
        seen("no_gpu", **fields)
        return True
    if event.type == EventType.ERROR:
        seen("bootstrap_error", message=event.data.get("message"))
        return True
    return False


def waited_s(record: RunRecord, now: datetime | None = None) -> float | None:
    """How long the run waited for a machine, or has been waiting until now. None if that is not known here."""
    pushed = next((h["at"] for h in record.history if h.get("what") == "pushed"), None)
    began = next((h["at"] for h in record.history if h.get("what") == "session"), None)
    if pushed is None or (began is None and record.state not in ("PUSHED", "QUEUED")):
        return None
    until = datetime.fromisoformat(began) if began else now or datetime.now(UTC)
    return max(0.0, (until - datetime.fromisoformat(pushed)).total_seconds())


def wait_while_queued(
    kaggle: Kaggle,
    record: RunRecord,
    on_wait: Callable[[float], None] | None = None,
    poll_s: float = QUEUE_POLL_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] | None = None,
    patience: Patience | None = None,
) -> None:
    """Return once Kaggle no longer reports the run as QUEUED; on_wait(seconds queued) now and then meanwhile.
    Queue time counts from the push, so re-attaching later reports the whole wait."""
    sleep = sleep or time.sleep  # looked up per call, not bound at import
    start = clock() - (waited_s(record) or 0.0)
    next_notice = QUEUE_FIRST_NOTICE_S
    patience = patience or Patience()
    while patience.ask(lambda: kaggle.status(record.ref, record.version))[0] == "QUEUED":
        waited = clock() - start
        if on_wait is not None and waited >= next_notice:
            on_wait(waited)
            next_notice = waited + QUEUE_NOTICE_EVERY_S
        sleep(poll_s)


def _lines(kaggle: Kaggle, record: RunRecord, patience: Patience) -> Iterator[LogLine]:
    """The run's log to its end, each line once. After a lost connection Kaggle gives it from the start again."""
    seen = 0
    while True:
        try:
            for chunk in kaggle.stream_logs(record.ref, record.version):
                if chunk.index >= seen:  # only news: a connection that breaks while repeating old lines is not back
                    patience.back()
                    seen = chunk.index + 1
                    yield chunk
            return
        except (NetworkError, TooManyRequestsError) as exc:
            patience.lost(exc)


def follow(
    kaggle: Kaggle,
    store: RunStore,
    record: RunRecord,
    on_line: Callable[[LogLine], None],
    on_event: Callable[[Event], None],
    on_wait: Callable[[float], None] | None = None,
    patience: Patience | None = None,
) -> None:
    """Stream the run's log until it ends; persist every line; keep the record current.

    Lines after the `done` event come from Kaggle's own post-processing (notebook-to-HTML conversion and its
    warnings), not from the user's program: they are saved to the log file but not shown.
    """
    patience = patience or Patience()
    wait_while_queued(kaggle, record, on_wait, patience=patience)
    program_done = False
    with store.writing_log(record.run_id) as log:
        for chunk in _lines(kaggle, record, patience):
            if chunk.time is not None:
                record.session_s = max(record.session_s or 0.0, chunk.time)
            for text in chunk.text.split("\n"):
                log.write(f"[{chunk.stream}] {text}\n")
                printed, event = read_line(text)
                if (event is None or printed) and not program_done:
                    on_line(LogLine(chunk.index, chunk.stream, printed, chunk.time))
                if event is None:
                    continue
                program_done = program_done or event.type == EventType.DONE
                if _apply_event(record, event):
                    store.save(record)
                if event.type == EventType.HANDOFF and record.successor:
                    store.add_successor(record)
                on_event(event)
            log.flush()
    store.save(record)


def wait_terminal(
    kaggle: Kaggle, store: RunStore, record: RunRecord, patience: Patience | None = None, timeout_s: float = 600
) -> None:
    """After the log ends, Kaggle's status catches up within seconds; poll until it is final."""
    deadline, patience = time.monotonic() + timeout_s, patience or Patience()
    while True:
        state, failure = patience.ask(lambda: kaggle.status(record.ref, record.version))
        if state != record.state:
            record.state, record.failure = state, failure
            record.note("state", state=state, failure=failure or None)
            store.save(record)
        if state in TERMINAL_STATES or time.monotonic() > deadline:
            return
        time.sleep(STATUS_POLL_S)


def refresh_state(kaggle: Kaggle, store: RunStore, record: RunRecord) -> RunRecord:
    state, failure = kaggle.status(record.ref, record.version)
    if state != record.state:
        record.state, record.failure = state, failure
        record.note("state", state=state, failure=failure or None)
        store.save(record)
    return record


def read_whole_log(kaggle: Kaggle, store: RunStore, record: RunRecord) -> None:
    """Read an ended run's log once, without showing it, to pick up its events (e.g. a chain hand-off). Without an
    answer from Kaggle it gives up at once: nothing would tell the user what it is waiting for."""
    at_once = Patience(limit_s=0)
    follow(kaggle, store, record, on_line=lambda _line: None, on_event=lambda _event: None, patience=at_once)
    record.log_read = True
    store.save(record)


def bring_up_to_date(kaggle: Kaggle, store: RunStore, records: Iterable[RunRecord]) -> dict[str, list[int]]:
    """Ask Kaggle about runs that may have gone on since a kgpu command last looked at them, and read the logs of
    those that ended meanwhile. -> what went wrong, and for which runs."""

    def look(record: RunRecord) -> tuple[str, int] | None:
        try:
            newest = latest_link(kaggle, store, record)  # a chain's job starts the next run by itself
            if refresh_state(kaggle, store, newest).finished and not newest.log_read:
                if log_complete(store, newest) and newest.exit_code is not None:
                    return None
                read_whole_log(kaggle, store, newest)
        except KgpuError as exc:
            return exc.message, store.number(record.run_id)
        return None

    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        problems: dict[str, list[int]] = {}
        for message, number in filter(None, pool.map(look, records)):
            problems.setdefault(message, []).append(number)
        return problems


def log_complete(store: RunStore, record: RunRecord) -> bool:
    """Whether the saved log goes to the job's end."""
    return f'"type":"{EventType.DONE}"' in store.read_log(record.run_id)


def latest_link(kaggle: Kaggle, store: RunStore, record: RunRecord) -> RunRecord:
    """Walk a chain from this run to its newest known run (the jobs push their successors themselves)."""
    while True:
        if record.may_have_successor:
            refresh_state(kaggle, store, record)
            if record.finished:
                read_whole_log(kaggle, store, record)
        if not record.successor:
            return record
        record = store.add_successor(record) if not store.exists(record.successor) else store.find(record.successor)


SAME_RUNS = 5  # how many earlier runs of the same thing are looked at


def times_before(store: RunStore, prepared: Prepared) -> list[tuple[str, float]]:
    """Earlier runs of exactly this: the same files, arguments, inputs and hardware, that finished by themselves.
    -> (day, seconds) of the newest few, newest first. The files must be identical: with only the script and its
    arguments the same, recorded runs differed up to 40 times in length, because the code had changed."""
    plan, found = prepared.plan, []
    if prepared.config.get("chain"):
        return []
    for record in reversed(store.all()):
        same = (
            (record.bundle_sha256, record.entry, record.args)
            == (prepared.bundle.sha256, prepared.program, prepared.args)
            and (record.gpu, record.accelerator, record.launch, record.nproc)
            == (plan.gpu, plan.accelerator, plan.launch, plan.nproc)
            and record.inputs == (prepared.config.get("inputs") or [])
        )
        ended = record.state == "COMPLETE" and record.exit_code == 0 and not record.time_limit_reached
        if same and ended and record.chain_total == 1 and not record.smoke and record.session_s:
            found.append((record.history[0]["at"][:10] if record.history else "", record.session_s))
            if len(found) == SAME_RUNS:
                break
    return found


def total_gpu_time(records: Iterable[RunRecord]) -> float | None:
    """GPU quota several runs used together, or None if it is unknown for one of them."""
    times = [r.gpu_time_s for r in records]
    return None if not times or None in times else sum(t for t in times if t is not None)


def record_quota_after(kaggle: Kaggle, store: RunStore, record: RunRecord) -> None:
    """Good to know, but not worth losing the results over: a failure here is not the user's problem."""
    if record.gpu:
        with contextlib.suppress(KgpuError):
            record.quota_after_s = kaggle.quota().used.total_seconds()
            store.save(record)


def _session_id_for_outputs(kaggle: Kaggle, record: RunRecord) -> int | None:
    if record.session_id:
        return record.session_id
    # The job may have failed before announcing itself; output URLs carry the id too: .../kf/<session id>/...
    for _name, url in kaggle.list_output_urls(record.ref, record.version):
        part = url.split("/kf/", 1)[-1].split("/", 1)[0]
        if part.isdigit():
            return int(part)
    return None


PER_FILE_MAX = 100  # a --pull/--exclude selection up to this many files is fetched file by file (~0.7 s each,
#                    8 at a time) instead of as the whole-output zip; above it the zip is faster
DOWNLOAD_THREADS = 8


def wanted(name: str, pull: tuple[str, ...], exclude: tuple[str, ...]) -> bool:
    """Whether an output file passes --pull / --exclude. A pattern without "/" also matches the bare file name
    anywhere ("*.pt"); one with "/" matches the whole path ("checkpoints/*"). kgpu's own files always pass."""

    def hit(patterns: tuple[str, ...]) -> bool:
        return any(matches(name, p) for p in patterns)

    if name in JobPaths.KGPU_FILES:
        return True
    return (not pull or hit(pull)) and not hit(exclude)


def _safe(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and "\\" not in name


def _project_name(record: RunRecord, name: str) -> str:
    """The project file an output names: a sweep experiment's copy (experiments/<name>/<file>) is that file."""
    parts = name.split("/", 2)
    if record.launch == "sweep" and len(parts) == 3 and parts[0] == "experiments":
        return parts[2]
    return name


# Left by Python and its tools next to the results, and of no use here.
CACHES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints"}
# Saved with every session, but not by the user's program: kept apart from its results.
NOT_THE_USERS = (JobPaths.MANIFEST, "__huggingface_repos__.json")  # the second one is Kaggle's


def _keep(record: RunRecord, dest: Path, name: str, source: IO[bytes]) -> bool | None:
    """Write one output file. -> True written, False skipped (an unchanged project file), None unsafe name.
    A file under its final name is always whole, and a checkpoint of many GB never has to fit into memory."""
    target = (dest / KGPU_FOLDER / name if name in NOT_THE_USERS else dest / name).resolve()
    if dest.resolve() not in target.parents:
        return None  # never write outside the destination
    if not CACHES.isdisjoint(PurePosixPath(name).parts):
        return False
    sent = record.bundle_files.get(_project_name(record, name))
    if sent is not None:  # a project file: small, as all of them went up together
        data = source.read()
        if hashlib.sha256(data).hexdigest() == sent:
            return False  # the job's copy, unchanged
        source = io.BytesIO(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with part.open("wb") as fh:
            shutil.copyfileobj(source, fh, COPY_BYTES)
        replace_file(part, target)
    finally:
        part.unlink(missing_ok=True)
    return True


def _check_space(folder: Path, needed: int | None) -> None:
    if needed is None:
        return
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free
    if free < needed:
        raise OSError(errno.ENOSPC, f"the results need {_megabytes(needed)}, and {_megabytes(free)} are free")


def pull(
    kaggle: Kaggle,
    store: RunStore,
    record: RunRecord,
    root: Path,
    settings: Settings,
    info: Callable[[str], None] | None = None,
) -> tuple[Path, int, int] | None:
    """Download outputs (all, or those settings.pull / settings.exclude select) into <outputs_dir>/<number>-<script>/.
    -> (dir, files written, unchanged code skipped), or None when the session saved nothing."""
    session_id = _session_id_for_outputs(kaggle, record)
    if session_id is None:
        record.note("pulled", files=0, skipped_unchanged=0, reason="no saved outputs")
        store.save(record)
        return None
    dest = store.results_dir(record)
    say = info or (lambda _m: None)
    if record.output_bytes is not None:
        say(f"downloading {record.output_files} files, {_megabytes(record.output_bytes)}")
    written = skipped = 0
    selected: list[tuple[str, str]] | None = None
    if settings.pull or settings.exclude:
        listed = kaggle.list_output_urls(record.ref, record.version)
        selected = [(n, u) for n, u in listed if _safe(n) and wanted(n, settings.pull, settings.exclude)]
        say(f"downloading only {len(selected)} of {len(listed)} files, as you asked")
    if selected is not None and len(selected) <= PER_FILE_MAX:
        staging = store.dir / f"{record.run_id}.files"
        try:
            with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
                list(pool.map(lambda item: kaggle.download_url(item[1], staging / item[0]), selected))
            for name, _url in selected:
                with (staging / name).open("rb") as fh:
                    kept = _keep(record, dest, name, fh)
                written, skipped = written + (kept is True), skipped + (kept is False)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    else:
        names = None if selected is None else {n for n, _u in selected}
        _check_space(store.dir, record.output_bytes)
        zpath = kaggle.download_outputs_zip(session_id, store.dir / f"{record.run_id}.zip")
        try:
            with zipfile.ZipFile(zpath) as zf:
                for member in zf.infolist():
                    if member.is_dir() or (names is not None and member.filename not in names):
                        continue
                    with zf.open(member) as fh:
                        kept = _keep(record, dest, member.filename, fh)
                    written, skipped = written + (kept is True), skipped + (kept is False)
        finally:
            zpath.unlink(missing_ok=True)
    log = store.read_log(record.run_id)
    (dest / KGPU_FOLDER).mkdir(parents=True, exist_ok=True)
    if log:
        (dest / KGPU_FOLDER / "kgpu.log").write_text(log, encoding="utf-8", newline="\n")
    record.outputs_dir = str(dest)
    record.note("pulled", files=written, skipped_unchanged=skipped)
    store.save(record)
    return dest, written, skipped


def _megabytes(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


KGPU_PREFIX = "kgpu-"  # every notebook and dataset kgpu creates is named kgpu-...


def leftovers(kaggle: Kaggle, root: Path, settings: Settings, everything: bool) -> list[OwnItem]:
    """What `kgpu clean` offers to delete: this project's notebook and the datasets it uploaded (as recorded in
    .kgpu/inputs.json), or with `everything` every kgpu-... notebook and dataset in the account."""
    notebooks = kaggle.own_notebooks(KGPU_PREFIX)
    datasets = kaggle.own_datasets(KGPU_PREFIX)
    if everything:
        return notebooks + datasets
    notebook = f"{kaggle.username}/{settings.notebook or notebook_slug(root.name)}"
    uploaded = set(HashCache(root / settings.state_dir / INPUTS_CACHE).datasets)
    return [n for n in notebooks if n.ref == notebook] + [d for d in datasets if d.ref in uploaded]
