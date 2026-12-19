"""The contract between the kgpu client and the code it runs on Kaggle. Standard library only.

This file is the single definition of the event line format, event types, environment variables and job paths.
It is imported by the client, shipped inside the job's `kgpu` runtime package, and prepended to the bootstrap
script at push time, so both sides always agree.

Event line:  "KGPU " + one JSON object with at least {"v": SCHEMA_VERSION, "type": <EventType>, "t": <unix time>}.
SCHEMA_VERSION changes only when a field is removed or changes meaning; new fields may appear without a change.
"""

from __future__ import annotations

EVENT_PREFIX = "KGPU "
SCHEMA_VERSION = 1


class EventType:
    SESSION = "session"  # session_id, run_id, gpus (static facts), python, env (identity variables)
    UNPACKED = "unpacked"  # files, mounts
    PHASE = "phase"  # name: "install" | "run"; deadline/warn_at for "run"
    INSTALLED = "installed"  # exit, seconds
    START = "start"  # cmd, cwd
    SAMPLE = "sample"  # gpus (live readings), cpu, ram_used_mib, ram_total_mib
    METRIC = "metric"  # step, values
    DEADLINE = "deadline"  # action: "SIGTERM" | "SIGKILL", seconds_left
    ERROR = "error"  # message (failure inside the bootstrap itself)
    RESUMED = "resumed"  # from_session, files (checkpoint files fetched and verified for a chained run)
    DONE = "done"  # exit, deadline_signal_sent, time_limit_reached (ran into KGPU_DEADLINE), seconds


class Env:
    """Environment variables the bootstrap sets for the user's program."""

    RUN_ID = "KGPU_RUN_ID"
    DEADLINE = "KGPU_DEADLINE"  # unix time by which the program should checkpoint and exit (SIGTERM follows)
    OUTPUT_DIR = "KGPU_OUTPUT_DIR"  # where saved outputs go (also the working directory)
    DATA = "KGPU_DATA"  # mount path of the first --data input, if any
    RESUME_DIR = "KGPU_RESUME_DIR"  # outputs of the previous run in a chain, for kgpu.Checkpointer.load_latest


class JobPaths:
    WORK_DIR = "/kaggle/working"  # saved as the session's output
    INPUT_DIR = "/kaggle/input"  # read-only mounts of datasets, notebooks, competitions, models
    RUNTIME_DIR = "/tmp/kgpu_runtime"  # the shipped `kgpu` helpers; not saved
    MANIFEST = "kgpu_manifest.json"  # provenance record written at the end of every run
    METRICS = "metrics.jsonl"  # one JSON object per kgpu.log() call
    RESUME_DIR = "/tmp/kgpu_resume"  # the previous chained run's checkpoints, fetched at start; not saved


class KaggleJobApi:
    """What a job needs to fetch the previous chained run's outputs itself (kagglesdk's RPC, without the SDK)."""

    BASE_URL = "https://api.kaggle.com/v1"
    # Set by Kaggle inside batch sessions: the PATH of a file holding a token that acts as the notebook's owner
    # (kagglesdk kaggle_env.get_access_token_from_env reads it the same way).
    TOKEN_ENV = "KAGGLE_API_V1_TOKEN"
    OUTPUT_ZIP = "kernels.KernelsApiService/DownloadKernelOutputZip"  # body {"kernelSessionId": <int>}
