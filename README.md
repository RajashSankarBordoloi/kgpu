# kgpu

[![PyPI](https://img.shields.io/pypi/v/kgpu)](https://pypi.org/project/kgpu/)
[![Python](https://img.shields.io/pypi/pyversions/kgpu)](https://pypi.org/project/kgpu/)
[![CI](https://github.com/RajashSankarBordoloi/kgpu/actions/workflows/ci.yml/badge.svg)](https://github.com/RajashSankarBordoloi/kgpu/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/kgpu)](https://github.com/RajashSankarBordoloi/kgpu/blob/main/LICENSE)

Run your Python training code on Kaggle's free GPUs (2x NVIDIA T4, about 30 GPU hours a week) from your own
terminal. You get a live GPU dashboard while it runs, and the results come back to your machine.

![kgpu run in a terminal: the project is packed and pushed to Kaggle, then a live panel shows both T4 GPUs at 98% with loss charts, and the run ends with its results downloaded](https://raw.githubusercontent.com/RajashSankarBordoloi/kgpu/main/docs/demo.gif)

The demo is sped up. A real run of [examples/hf-text-classification](https://github.com/RajashSankarBordoloi/kgpu/blob/main/examples/hf-text-classification/train.py)
on 2x T4 reached 90.9% accuracy using 0.04 GPU hours.

## Contents

- [Why kgpu](#why-kgpu)
- [Install and sign in](#install-and-sign-in)
- [First run](#first-run)
- [Use it in your own project](#use-it-in-your-own-project)
- [What `kgpu run` does](#what-kgpu-run-does)
- [Common tasks](#common-tasks)
- [Guides](#guides): [Data](#data) · [Checkpoints and runs over 12 hours](#checkpoints-and-runs-over-12-hours) · [Secrets](#secrets) · [Interactive shell](#interactive-shell) · [Sweeps](#sweeps-two-experiments-one-session)
- [Quota](#quota)
- [Troubleshooting](#troubleshooting)
- [Scripting](#scripting)
- [Limits](#limits)
- [Contributing and license](#contributing-and-license)

## Why kgpu

- **One command, your own account.** `kgpu run train.py` packs your project, runs it on Kaggle through Kaggle's
  official API, and brings the results back. You don't edit a notebook, and nothing is hosted by anyone else.
- **Both GPUs, without changing your code.** kgpu reads your code and starts it so both T4s are used:
  DistributedDataParallel, the Hugging Face Trainer and Accelerate run with `torchrun`, one process per GPU.
- **See what the GPUs are doing.** Utilization, memory, power against the 70 W cap, clocks, and your own metrics
  as live charts. It also warns about waste: a GPU sitting idle, a GPU waiting on data, memory full.
- **Runs longer than 12 hours.** With `--chain`, a run that hits Kaggle's limit starts the next one itself and
  resumes from the last checkpoint, even with your computer off.
- **Check before you spend.** `--smoke` runs your script on a free CPU session first. kgpu shows the GPU hours
  left before each run and reports what each run used.
- **Your project as it is.** Works with `requirements.txt`, `pyproject.toml` dependencies, src layouts,
  notebooks and `python -m` modules. A data folder is uploaded once, and again only when it changes.
- **Scriptable.** `--json` output, documented exit codes, and `kgpu stop` cancels a running job.

## Install and sign in

```console
pip install kgpu          # or: pipx install kgpu  /  uv tool install kgpu
kgpu login                # opens Kaggle's own sign-in page
kgpu doctor               # checks your login, quota and terminal
```

Requirements:

- Python 3.11 or newer, on Windows, macOS or Linux.
- A Kaggle account with **phone verification** (kaggle.com > Settings > Phone verification). Without it, GPU
  sessions are refused. CPU sessions (`--gpus 0`, `--smoke`) work without a GPU.

## First run

kgpu works best if you go through these three steps in order:

```console
kgpu init                   # writes kgpu.toml and a train.py template (ResNet-9 on CIFAR-10)
kgpu run train.py --smoke   # checks the code on a free CPU session: no GPU quota used
kgpu run train.py           # the real run: 93.7% test accuracy on 2x T4
```

`kgpu init my-project` does the same in a new folder.

The real template run takes about 3.3 minutes of training and uses about 0.06 GPU hours of quota, including setup.
A run can wait in Kaggle's queue before it starts; kgpu shows the wait. Press Ctrl-C to detach and leave the run
going. `kgpu attach` picks it up again.

## Use it in your own project

Run kgpu from your project's folder, or any folder inside it. The project is the nearest folder containing
`pyproject.toml`, `.git` or `kgpu.toml`; if there is none, it is the folder you are in.

Most projects need no changes:

| Your project has | What kgpu does |
|---|---|
| a script, a notebook or a module | `kgpu run scripts/train.py`, `kgpu run eda.ipynb`, `kgpu run -m pkg.train` |
| `requirements.txt` | installs it with pip before your program starts |
| dependencies in `pyproject.toml` (uv, Poetry 2, Hatch, PDM) | installs `[project].dependencies` with pip, after `requirements.txt` |
| a src layout (`src/<package>/`) | makes `src/` importable |
| a data folder | `--data ./data` uploads it once; your code reads it from `KGPU_DATA` (see [Data](#data)) |
| tokens (Hugging Face, Weights & Biases) | Kaggle Secrets, passed by name with `--secret` (see [Secrets](#secrets)) |

Good to know:

- Your program starts in the project folder, as if you had typed `python scripts/train.py` there. Open files
  relative to the project folder or to `__file__`.
- Kaggle's machines already have PyTorch, transformers and most common packages. pip keeps them when they fit
  your version ranges. Pinning other versions downloads them again on every run. Lock files (`uv.lock`,
  `poetry.lock`) are not used.
- Files your program writes to `KGPU_OUTPUT_DIR` (in the project folder on Kaggle) come back to
  `outputs/<run id>/` on your machine. Files you didn't change are not copied back.
- `KGPU_RUN_ID` is set only inside a kgpu job. `KGPU_SMOKE=1` is set only in a `--smoke` run. Use them if your
  code needs to know where it is running.
- kgpu refuses to pack your home folder or the top of a drive, and stops at 200 MB of code. For bigger data, use
  `--data`, or list the big files in `.gitignore`.

## What `kgpu run` does

1. **Packs your project.** If it is a git repository, kgpu sends the git-tracked files. Otherwise it sends the
   folder. It never sends virtual environments, caches, `outputs/` or credential files (`kaggle.json`, `.env`,
   `*.pem`, and similar).
2. **Chooses how to start it** from what your code does:

   | Your code | Started with |
   |---|---|
   | DistributedDataParallel / `init_process_group`, Hugging Face Trainer, Accelerate | `torchrun`, one process per GPU |
   | PyTorch Lightning | `python` (Lightning starts its own processes) |
   | anything else | `python`, on one GPU |
   | a notebook (`.ipynb`) | IPython, so `!pip` and `%magic` lines work |

   `--gpus 0|1|2` overrides the choice. `0` is a free CPU session.
3. **Runs it on Kaggle.** It pushes the project, installs the dependencies, and streams the output with live GPU
   readings and your own metrics. It also warns about common waste, such as one GPU idle, the GPU waiting on data,
   memory full, bf16 or `nn.DataParallel` on a T4. If Kaggle starts the session without its GPUs, the run stops at
   once and queues itself again (setting `gpu_retries`, default 2) instead of running on CPU.
4. **Downloads the outputs** to `outputs/<run id>/`.

Every run is recorded in `.kgpu/` in your project. Use `kgpu runs`, `kgpu status`, `kgpu logs` and `kgpu pull`
to look at past runs.

## Common tasks

```console
kgpu run train.py -- --epochs 5 --lr 3e-4         # arguments after -- go to your script
kgpu run -m pkg.train -- --epochs 5               # a module, run the way python -m runs it
kgpu run train.py --data ./data                   # upload a folder once (private dataset)
kgpu run train.py --data competition:titanic      # or owner/dataset, or model:<owner>/<model>/<framework>/<variation>
kgpu run train.py --detach                        # start and return at once; kgpu attach later
kgpu run train.py --time 2h                       # Kaggle-side time limit (default and maximum 12 h)
kgpu run train.py --chain 3                       # runs longer than 12 h: each run resumes from the last checkpoint
kgpu run train.py --pull "*.pt"                   # download only matching outputs (--exclude does the opposite)
kgpu run train.py --parallel "--lr 1e-3" --parallel "--lr 3e-4"   # side by side, 2 GPU sessions at a time
kgpu sweep                                        # two experiments side by side in one 2x T4 session (sweep.toml)
kgpu run train.py --secret HF_TOKEN               # a Kaggle Secret, passed as an environment variable
kgpu shell                                        # a terminal on a Kaggle GPU machine
kgpu quota                                        # GPU hours left this week
kgpu stop                                         # cancel a running or queued job on Kaggle
kgpu clean                                        # delete this project's notebook and datasets from Kaggle
```

Settings you want to keep go in `kgpu.toml`. `kgpu init` writes every setting into it, commented, with its
default. When the same setting is given in more than one place, the order is: command-line flags, then `KGPU_*`
environment variables, then `kgpu.toml`, then the defaults.

## Guides

### Data

Your program finds its inputs through environment variables, so the same code runs on your machine and on Kaggle:

```python
import json, os

data_dir = os.environ.get("KGPU_DATA", "./data")  # the first --data input
inputs = json.loads(os.environ.get("KGPU_INPUTS", "{}"))  # all inputs: {name: path}
```

Kaggle unpacks uploaded zip files, so a folder arrives with the same files you have locally.

Don't change a `--data` folder while a `--chain` is running. The next run would upload the changed copy.

### Checkpoints and runs over 12 hours

Kaggle stops every session at 12 hours. `kgpu.Checkpointer` saves safely before the stop and resumes from there:

```python
import kgpu

ckpt = kgpu.Checkpointer(every="30m")
start = ckpt.load_latest(model=model, optimizer=opt, scaler=scaler)  # 0 when there is nothing to resume
for step in range(start, total_steps):
    ...
    kgpu.log(step=step, loss=loss.item())  # live chart in the dashboard; also saved to metrics.jsonl
    if ckpt.due(step):  # every 30 minutes, and when the time limit is near
        ckpt.save(step, model=model, optimizer=opt, scaler=scaler)
    if ckpt.should_stop():
        break
```

With `--chain N`, a run that stops at its time limit starts the next one by itself. This works with `--detach`,
and with your computer off. `load_latest` finds the previous run's checkpoint. Saves are atomic. Under
DistributedDataParallel, only rank 0 writes.

`import kgpu` also works outside a job. There, the same calls save to `./checkpoints` and print metrics.

### Secrets

Keep tokens out of your code. Kaggle stores secrets per notebook. Your project's notebook (`kgpu-<folder>`) exists
once it has run at least once.

1. Run once with `--secret NAME`, or add `secrets = ["NAME"]` to `kgpu.toml`. kgpu warns that the secret is
   missing, and your program still starts.
2. Open the notebook link kgpu prints ("pushing to ..."). Choose **Edit > Add-ons > Secrets** and attach the secret.
3. Every later run receives it as the environment variable `NAME`.

kgpu reads secrets through Kaggle's own client, inside the job. Only the secret names appear in its logs.

### Interactive shell

`kgpu shell` opens a terminal on a Kaggle machine, with your project in `/kaggle/working`. The session starts in
about 15 seconds.

```console
kgpu shell              # GPU session (uses GPU quota while it is open)
kgpu shell --gpus 0     # CPU session (no GPU quota)
```

Type normal shell commands such as `ls`, `cd`, `python train.py` or `nvidia-smi`. `cd` stays in effect between
commands. These are kgpu's own commands:

| Command | What it does |
|---|---|
| `:put LOCAL [REMOTE]` | upload a file of any size |
| `:get REMOTE [LOCAL]` | download a file |
| `:gpu` | run `nvidia-smi` |
| `:py CODE` | run one line of Python in the session |
| `:url` | show a JupyterLab / VS Code link. It contains an access token, so don't share it |
| `:help` | list these commands |
| `exit`, `:q` or Ctrl-D | stop the session |

Ctrl-C interrupts a running command. The session stops by itself after 20 minutes without input, because an open
GPU session uses quota.

### Sweeps: two experiments, one session

`kgpu sweep` runs two experiments of one script side by side in one Kaggle 2x T4 session. Kaggle charges the GPU quota
per session, so a sweep costs one session's time instead of two (as `--parallel` does), and both experiments wait in
one queue. Describe the two experiments in `sweep.toml`, next to the code:

```toml
script = "train.py"

[[experiment]]
name = "lr-1e-3"
args = ["--lr", "1e-3"]

[[experiment]]
name = "lr-3e-4"
args = ["--lr", "3e-4"]
```

- Each experiment runs in its own copy of the project folder on its own T4. Relative paths work as in a normal run, and
  `kgpu.Checkpointer` and the metrics go to that experiment's own folder.
- Every output line is marked with its experiment: `[lr-1e-3] loss 0.5`. The live view shows plain lines, not a
  panel per experiment (a later version may add one).
- Results: `outputs/<run id>/experiments/<name>/`. The sweep exits 0 only when both experiments exit 0, and its summary
  lists each experiment's exit code.
- In this version: exactly two experiments; no `--chain`, `--parallel`, `--smoke` or notebook entry; `--gpus 0` runs
  both on CPU.

## Quota

Kaggle allows about 30 GPU hours a week (the amount varies). The quota resets every Saturday at 00:00 UTC. A 2x T4
session counts once, not twice.

Before each GPU run, kgpu shows what is left. It refuses to start when less than `min_quota_s` remains, and it
reports what each run used. CPU sessions (`--gpus 0` and `--smoke`) use no GPU quota.

## Troubleshooting

Start with `kgpu doctor`. It checks your login, your quota and your terminal.

| Symptom | What to do |
|---|---|
| `kgpu` is not found after installing | Reopen the terminal. With pipx or uv, run `pipx ensurepath` or check that the tool's folder is on your PATH. |
| Login fails (exit code `3`) | Run `kgpu login` again. Check that your Kaggle account is phone-verified. |
| "not enough quota" (exit code `4`) | Wait for the weekly reset, or use `--gpus 0` for a CPU run. Check with `kgpu quota`. |
| Kaggle refuses the request (exit code `5`) | Read the message. Usually it is a limit: 2 GPU sessions at once, a rate limit, a size limit or a permission. For the 2-session limit, wait for a running job to finish or stop it with `kgpu stop`. |
| Network error (exit code `6`) | Check your connection, then run the same command again. |
| "No files to send in ..." or "... is the top of a drive" | You are in an empty folder, your home folder or the top of a drive. Run kgpu from your project folder. |
| "Kaggle started this session without a GPU" | kgpu queued the run again by itself (up to `gpu_retries` times). If every attempt gets no GPU, it exits with code `5`: try again later, or use `--gpus 0` for a CPU run. |
| A file is too large | Use `--data` for big files, or list them in `.gitignore`. |
| A secret is missing | Attach it in the notebook's Add-ons > Secrets (see [Secrets](#secrets)). |
| The run is still waiting | It is in Kaggle's queue. Use `kgpu attach` to watch it, or `kgpu stop` to cancel it. |

## Scripting

`--json` prints one JSON object per line: events, metrics, alerts and the final result. `--plain` prints plain
lines.

Exit codes:

| Code | Meaning |
|---|---|
| `0` | success |
| `1` | your program failed on Kaggle |
| `2` | usage error |
| `3` | login problem |
| `4` | not enough quota |
| `5` | Kaggle refused the request, or started every attempt of a GPU run without a GPU |
| `6` | network problem |
| `130` | you detached with Ctrl-C |

## Limits

- One machine per run: 2x T4 (15 GB each), 4 CPU cores, 30 GB RAM and 20 GB of output space.
- Kaggle runs at most 2 GPU sessions at once per account. With `--parallel`, the extra runs wait for a free one.
- A sweep's two experiments share the session's 4 CPU cores and 30 GB RAM, so data loading can slow both. Each has one
  T4 (15 GB): a model that needs both GPUs cannot run in a sweep.
- CPU sessions use a CPU-only PyTorch build. `--smoke` catches import errors, wrong paths and missing files. It does
  not catch GPU-specific problems.
- The T4 has no fast bf16. Use fp16 mixed precision (`torch.autocast("cuda", torch.float16)` with a `GradScaler`).
  In our measurements this trained 2.5 to 3.9 times faster than fp32.

## Contributing and license

See [CONTRIBUTING.md](https://github.com/RajashSankarBordoloi/kgpu/blob/main/CONTRIBUTING.md). To report a security
issue, see [SECURITY.md](https://github.com/RajashSankarBordoloi/kgpu/blob/main/SECURITY.md).

Apache-2.0. kgpu is not affiliated with or endorsed by Kaggle or Google.
