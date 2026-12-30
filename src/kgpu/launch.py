"""Decide how to start the user's program on Kaggle's 2x T4, by reading the code (never running it).

Only the code the script itself runs counts (kgpu.reach), not the rest of the project. The default is what
`python script.py` does; two processes need evidence that the script expects them, because a script that does not
would run twice. Rules (design decision 2, each checked against the framework's own source):
- the script sets up DistributedDataParallel itself (init_process_group)       -> torchrun, 2 processes
- Hugging Face Trainer or Accelerate: launched with plain python on 2 visible GPUs, Trainer wraps the model in
  nn.DataParallel (transformers trainer.py), measured 6-41% slower than DDP on Kaggle -> torchrun, 2 processes
- PyTorch Lightning: starts its own DDP worker processes (default strategy "ddp") -> plain python
- torch.multiprocessing.spawn: the script starts its own processes; torchrun would start them twice -> plain python
- the script starts programs with subprocess and gives each its GPU (CUDA_VISIBLE_DEVICES) -> plain python
- written for MPI or for the old torch.distributed.launch (--local_rank): torchrun is the wrong launcher -> plain python
- Trainer with device_map="auto": Transformers refuses a model spread over GPUs under torchrun -> plain python. The
  reverse holds for a model that fits on one GPU, and the size is not in the code: the reason names --launch torchrun
- anything else: plain python; it sees both GPUs but likely uses one (the dashboard points this out)
`--launch python|torchrun` replaces the choice. `--gpus`: 0 = CPU session, 1 = one process, 2 = torchrun only when
the code is DDP-capable.
With --accelerator, a GPU that a competition lends, kgpu does not know how many of them the machine has: the job counts
them (nproc 0), and the reasons name no number.
A notebook (.ipynb) runs its code cells in order with IPython, one process, so `!pip ...` and `%magic` lines work
as they do in Jupyter, and output streams live (job/bootstrap.py converts it).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from kgpu.errors import UsageError
from kgpu.reach import reach

GPUS_PER_SESSION = 2  # Kaggle's "GPU T4 x2"

_DDP_TEXT = re.compile(r"\binit_process_group\s*\(")  # only for a script this Python cannot parse
_SPREAD = {"auto", "balanced", "balanced_low_0", "sequential"}  # device_map values that place layers on every GPU


@dataclass(frozen=True)
class LaunchPlan:
    gpu: bool
    launch: str  # "python" | "torchrun" | "ipython" (notebooks)
    nproc: int  # 0: one per GPU of the machine, counted in the job
    reason: str
    accelerator: str | None = None  # a GPU that a competition lends, by Kaggle's name; None: the two T4s


def _multi_gpu(root: Path, files: tuple[str, ...], entry: str, all_gpus: str) -> tuple[str, str]:
    """-> (kind, how the program that `entry` runs uses several GPUs). Kinds: "own" starts its own processes,
    "torchrun" needs one process per GPU, "other" must not be started by torchrun, "" shows no multi-GPU setup."""
    found = reach(root, files, entry)
    calls = found.calls
    names = {c.rsplit(".", 1)[-1] for c in calls}
    libraries = {(c.split(".")[0], c.rsplit(".", 1)[-1]) for c in calls}
    if any(
        lib in ("lightning", "pytorch_lightning") and n in ("Trainer", "Fabric", "LightningCLI") for lib, n in libraries
    ):
        return "own", "PyTorch Lightning starts its own multi-GPU workers"
    if any(c.endswith(("multiprocessing.spawn", "multiprocessing.start_processes")) for c in calls):
        return "own", "the code starts its own processes (torch.multiprocessing.spawn)"
    if entry in found.unparsed:
        text = (root / entry).read_text(encoding="utf-8", errors="replace")
        names |= {"init_process_group"} if _DDP_TEXT.search(text) else set()
    if "init_process_group" in names:
        # torchrun tells each process its rank in environment variables. Code written for another launcher does not
        # look there, so each copy would train on its own and overwrite the other's files.
        if any(lib == "mpi4py" for lib, _ in libraries):
            return "other", "the code gets its ranks from MPI (mpi4py), which kgpu does not start: one process"
        if {"--local_rank", "--local-rank"} & found.strings and "LOCAL_RANK" not in found.strings:
            return "other", (
                "the code expects --local_rank from the old torch.distributed.launch, not torchrun's LOCAL_RANK: "
                "one process"
            )
        return "torchrun", "the code calls init_process_group (DistributedDataParallel)"
    if any(n.startswith("init_distributed") for lib, n in libraries if lib != "?"):
        return "torchrun", "a library the code calls sets up DistributedDataParallel"
    if any(lib in ("transformers", "trl") and n.endswith("Trainer") for lib, n in libraries):
        if any(option == "device_map" and value in _SPREAD for option, value in found.options):
            return "other", (
                f'one process, so device_map="auto" can spread a large model over {all_gpus} '
                "(if the model fits on one GPU, use --launch torchrun)"
            )
        return "torchrun", "Hugging Face Trainer (launched this way it uses DDP instead of the slower DataParallel)"
    if ("accelerate", "Accelerator") in libraries:
        return "torchrun", "Hugging Face Accelerate"
    if found.gives_gpus:
        return "own", "your script starts its own programs and picks the cards"
    return "", ""


def plan_launch(
    root: Path,
    files: tuple[str, ...],
    gpus: int | None,
    entry: str = "",
    launch: str | None = None,
    accelerator: str | None = None,
) -> LaunchPlan:
    """`launch` ("python" or "torchrun") is the user's own choice and replaces the one made from reading the code."""
    per_gpu, all_gpus = (0, "every GPU") if accelerator else (GPUS_PER_SESSION, "both GPUs")

    def one(reason: str, start: str = "python") -> LaunchPlan:
        return LaunchPlan(True, start, 1, reason, accelerator)

    def on_each(reason: str) -> LaunchPlan:
        return LaunchPlan(True, "torchrun", per_gpu, reason, accelerator)

    if gpus is not None and gpus not in (0, 1, 2):
        raise UsageError("--gpus must be 0 (CPU), 1 or 2.")
    if launch == "torchrun" and entry.endswith(".ipynb"):
        raise UsageError("--launch torchrun needs a script or a module; a notebook runs as one process.")
    if launch == "torchrun" and gpus in (0, 1):
        raise UsageError(f"--launch torchrun starts one process on each GPU; leave out --gpus {gpus}.")
    if entry.endswith(".ipynb"):
        if gpus == 2:
            raise UsageError("A notebook runs as one process; for both GPUs, move the training code into a script.")
        cells = "its code cells run in order with IPython (`!` and `%` lines work)"
        if gpus == 0:
            return LaunchPlan(False, "ipython", 1, f"notebook: {cells}, CPU session")
        return one(f"notebook: {cells}", "ipython")
    if gpus == 0:
        return LaunchPlan(False, "python", 1, "--gpus 0: CPU session (uses no GPU quota)")
    if launch == "torchrun":
        return on_each("--launch torchrun: one process per GPU")
    if launch == "python":
        return one("--launch python: one process")
    how, kind = _multi_gpu(root, files, entry or files[0], all_gpus)
    if how in ("own", "other"):
        return one(kind)
    if kind and gpus != 1:
        return on_each(f"torchrun on {all_gpus}: {kind}")
    if kind:
        return one(f"--gpus 1: one process although {kind}")
    if gpus == 2:
        return one("--gpus 2, but the code has no multi-GPU setup: running it once (both GPUs visible)")
    return one(f"single process; add DistributedDataParallel to use {all_gpus}")


def plan_sweep(count: int, gpu: bool, accelerator: str | None = None) -> LaunchPlan:
    """Several experiments in one session: each is one process on its own T4 (or on CPU with --gpus 0), two at a time.
    Never torchrun."""
    rest = "" if count <= GPUS_PER_SESSION else "; the next starts when one ends"
    noun = "experiment" if count == 1 else "experiments"
    if not gpu:
        return LaunchPlan(
            False, "sweep", 2, f"sweep, --gpus 0: {count} {noun} on CPU, two at a time (uses no GPU quota){rest}"
        )
    if accelerator:
        return LaunchPlan(True, "sweep", 0, f"sweep: {count} single-GPU {noun}, one on each GPU at a time", accelerator)
    return LaunchPlan(True, "sweep", GPUS_PER_SESSION, f"sweep: {count} single-GPU {noun}, one on each T4{rest}")
