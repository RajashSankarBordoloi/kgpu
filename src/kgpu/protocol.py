"""The contract between the kgpu client and the code it runs on Kaggle. Standard library only.

This file is the single definition of the event line format, event types, environment variables, job paths and the
few small rules both sides must compute identically (checkpoint names, run ids, the job script's config line, when
a chain continues). It is imported by the client, shipped inside the job's `kgpu` runtime package, and prepended to
the bootstrap script at push time, so both sides always agree.

Event line:  "KGPU " + one JSON object with at least {"v": SCHEMA_VERSION, "type": <EventType>, "t": <unix time>}.
SCHEMA_VERSION changes only when a field is removed or changes meaning; new fields may appear without a change.
"""

from __future__ import annotations

import json
import os
import re
import secrets
from datetime import datetime, timezone
from typing import Any

EVENT_PREFIX = "KGPU "
SCHEMA_VERSION = 1


class EventType:
    # session_id, run_id, gpus (static facts), python, env (identity variables); asked: the --accelerator, if any
    SESSION = "session"
    UNPACKED = "unpacked"  # files, mounts
    PHASE = "phase"  # name: "install" | "run" | "wait_previous"; for "run": deadline, warn_at, time_limit_s, chain,
    # experiments (sweep only: their names, in order)
    INSTALLED = "installed"  # exit, seconds
    START = "start"  # cmd, cwd; experiment and gpu (sweep only)
    # gpus (live readings), cpu, ram_used_mib, ram_total_mib; now and then usage: what each program counted so far
    # (job/usage.py), one record per program: autocast, params, wait_s, span_s, batches; experiment (sweep only)
    SAMPLE = "sample"
    METRIC = "metric"  # step, values; total_steps if the program gave it; experiment (sweep only)
    DEADLINE = "deadline"  # action: "SIGTERM" | "SIGKILL", seconds_left; experiment (sweep only)
    ERROR = "error"  # message (failure inside the bootstrap itself)
    # from_session, files (checkpoint files fetched and verified for a chained run); image_from/image_to when the
    # Kaggle image differs from the previous run's
    RESUMED = "resumed"
    # The job pushed the next run of its chain itself. ok, index, total; when ok: run_id, version, files;
    # otherwise reason (the chain stops here unless the attached client starts the next run instead).
    # With retry: true it re-queued itself after a session without its GPUs: attempt (the new run's), max (retries);
    # index/total only in a chain (the chain index does not advance)
    HANDOFF = "handoff"
    # The session has fewer GPUs than the run needs: needed, found, action ("stop": the program does not run;
    # "warn": a one-process run got 1 of the session's 2 and continues), attempt, max. With asked and got: Kaggle gave
    # its usual T4s (got) instead of the --accelerator (asked); that would happen again, so there is no new try
    NO_GPU = "no_gpu"
    # loaded, missing: names only (values never leave the job's memory); errors: {name: Kaggle's answer} for the
    # missing; default_host: names read only after dropping Kaggle's host override; client_error if the client failed
    SECRETS = "secrets"
    # a sweep experiment is over: experiment, exit (null: never started, then not_run says why), seconds, waiting (how
    # many have not started yet); time_limit: true if the time limit stopped it, whatever its exit code
    EXPERIMENT_END = "experiment_end"
    # exit, deadline_signal_sent, time_limit_reached (was stopped for it), seconds; started, only if Python programs
    # that the user's program started failed (job/started.py): count (how many it started), failed (how many of them),
    # errors: [{program, times, error or exit; experiment (sweep only)}], the first few kinds
    DONE = "done"


class Env:
    """Environment variables the bootstrap sets for the user's program."""

    RUN_ID = "KGPU_RUN_ID"
    DEADLINE = "KGPU_DEADLINE"  # unix time by which the program should checkpoint and exit (SIGTERM follows)
    STOP_NOTE = "KGPU_STOP_NOTE"  # kgpu.Checkpointer creates this file when it stops the program for the time limit
    OUTPUT_DIR = "KGPU_OUTPUT_DIR"  # where saved outputs go (also the working directory)
    DATA = "KGPU_DATA"  # mount path of the first --data input, if any
    INPUTS = "KGPU_INPUTS"  # JSON {name: mount path} of every --data input
    SMOKE = "KGPU_SMOKE"  # "1" in a free test (`kgpu try`: no GPU, short): code may shorten its work when set
    USAGE_DIR = "KGPU_USAGE_DIR"  # where job/usage.py writes its counts (unset: it counts nothing)
    STARTED = "KGPU_STARTED"  # the file for the notes of job/started.py (unset: it notes nothing)
    RESUME_DIR = "KGPU_RESUME_DIR"  # outputs of the previous run in a chain, for kgpu.Checkpointer.load_latest


class JobPaths:
    WORK_DIR = "/kaggle/working"  # saved as the session's output
    INPUT_DIR = "/kaggle/input"  # read-only mounts of datasets, notebooks, competitions, models
    RUNTIME_DIR = "/tmp/kgpu_runtime"  # the shipped `kgpu` helpers; not saved
    USAGE_DIR = "/tmp/kgpu_usage"  # job/usage.py as sitecustomize.py, job/started.py, and what they write; not saved
    STOP_DIR = "/tmp/kgpu_stopped"  # Env.STOP_NOTE of each program; not saved
    MANIFEST = "kgpu_manifest.json"  # provenance record written at the end of every run
    METRICS = "metrics.jsonl"  # one JSON object per kgpu.log() call
    KGPU_FILES = (MANIFEST, METRICS)  # always downloaded, whatever --pull / --exclude say
    RESUME_DIR = "/tmp/kgpu_resume"  # the previous chained run's checkpoints, fetched at start; not saved


class KaggleJobApi:
    """What a job needs to talk to Kaggle itself: kagglesdk's RPCs (POST, JSON body), without the SDK."""

    BASE_URL = "https://api.kaggle.com/v1"
    # Set by Kaggle inside batch sessions: the PATH of a file holding a token that acts as the notebook's owner
    # (kagglesdk kaggle_env.get_access_token_from_env reads it the same way).
    TOKEN_ENV = "KAGGLE_API_V1_TOKEN"
    IMAGE_ENV = "KAGGLE_DOCKER_IMAGE"  # exact image digest of the running session
    OUTPUT_ZIP = "kernels.KernelsApiService/DownloadKernelOutputZip"  # {"kernelSessionId"}
    SAVE_KERNEL = "kernels.KernelsApiService/SaveKernel"  # ApiSaveKernelRequest fields
    GET_KERNEL = "kernels.KernelsApiService/GetKernel"  # {"userName", "kernelSlug", "versionLabel"?}
    SESSION_STATUS = "kernels.KernelsApiService/GetKernelSessionStatus"  # same body as GetKernel
    DOWNLOAD_DATASET = "datasets.DatasetApiService/DownloadDataset"  # one file of one version; redirects to it
    QUOTA = "kernels.KernelsApiService/GetAcceleratorQuotaStatistics"  # {}
    # Kaggle's secrets client (kaggle_web_client) takes its host from this variable, else its own default. Kaggle sets
    # it to https://api.kaggle.com in sessions, a host that answers HTTP 400 to every secrets request, while the
    # client's default answers (measured 2026-12-19, batch and interactive sessions alike).
    SECRETS_HOST_ENV = "KAGGLE_URL_BASE"


# -- rules both sides compute -------------------------------------------------------------------------------------

# Kaggle's name for its "GPU T4 x2" (CLI docs). It gives these also for every other name that it does not honour.
DEFAULT_ACCELERATOR = "NvidiaTeslaT4"

CHECKPOINT_DIRNAME = "checkpoints"  # kgpu.Checkpointer's default folder, under the job's output folder
CHECKPOINT_NAME = re.compile(r"^ckpt-(\d{9,})\.pt$")  # ckpt-<step, 9+ digits>.pt


START_SLACK_S = 30  # Kaggle's clock starts a little before the job's own


def stop_after(time_limit_s: float, warn_margin_s: float) -> float:
    """Seconds from the job's start (installing packages included) until the program gets SIGTERM, so it can save."""
    return time_limit_s - START_SLACK_S - warn_margin_s


def checkpoint_name(step: int) -> str:
    return f"ckpt-{int(step):09d}.pt"


def list_checkpoints(directory: str) -> list[str]:
    """Checkpoint file names in a folder, oldest step first."""
    if not os.path.isdir(directory):
        return []
    found = [(int(m.group(1)), name) for name in os.listdir(directory) if (m := CHECKPOINT_NAME.match(name))]
    return [name for _step, name in sorted(found)]


def new_run_id() -> str:
    """Sortable, unique and readable: 20261218-201530-a3f9."""
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)  # noqa: UP017  (works on any job Python)


CONFIG_ASSIGNMENT = "KGPU_CONFIG = "


def config_line(config: dict[str, Any]) -> str:
    """The job script's config line. Values travel as JSON text inside a Python string literal (repr), then
    json.loads: JSON's true/false/null are not Python, so JSON must never be pasted in as Python source."""
    return f"{CONFIG_ASSIGNMENT}_kgpu_json.loads({json.dumps(config, sort_keys=True)!r})"


def split_event(line: str) -> tuple[str, str]:
    """(what the program printed, the event's JSON or ""). An event starts its line, unless the program printed
    something without a line break just before, as print(..., end="\\r") does: then the event stands behind that.
    Behind a label ("[lr-1] ", "[stdout] ") it is a quoted one, as from a program that prints a saved log."""
    if line.startswith(EVENT_PREFIX):
        return "", line[len(EVENT_PREFIX) :]
    at = line.find(f'{EVENT_PREFIX}{{"v":')
    if at < 0 or line[:at].endswith("] "):
        return line, ""
    return line[:at], line[at + len(EVENT_PREFIX) :]


def chain_continues(exit_code: int | None, time_limit_reached: bool, index: int, total: int) -> bool:
    """A chain starts its next run only after a clean stop at the time limit, while runs remain."""
    return exit_code == 0 and time_limit_reached and index < total
