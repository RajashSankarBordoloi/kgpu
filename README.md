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

For a complete walkthrough on code you may already know, see [Example: train nanoGPT](#example-train-nanogpt): two
full training runs of the unchanged project, side by side, for 0.23 GPU hours.

## Contents

- [Why kgpu](#why-kgpu)
- [Install and sign in](#install-and-sign-in)
- [First run](#first-run)
- [Use it in your own project](#use-it-in-your-own-project)
- [What `kgpu run` does](#what-kgpu-run-does)
- [Common tasks](#common-tasks)
- [Guides](#guides): [Data](#data) · [Checkpoints and runs over 12 hours](#checkpoints-and-runs-over-12-hours) · [Secrets](#secrets) · [Interactive shell](#interactive-shell) · [Sweeps](#sweeps-many-experiments-one-session) · [AI coding assistants](#ai-coding-assistants)
- [Example: train nanoGPT](#example-train-nanogpt)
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
- **See where your run stands.** How far it is, about how long it still takes, the GPU time it has used, what each GPU
  does, and your own metrics. When something slows it down, such as an idle GPU, kgpu says what to change.
- **Many experiments, one wait.** `kgpu sweep` works through a list of experiments, one on each T4 at a time, and ends
  with a table of their results.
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
  `outputs/12-train/` on your machine (the run's number and the script's name). Files you didn't change are not copied back.
- `KGPU_RUN_ID` is set only inside a kgpu job. `KGPU_SMOKE=1` is set only in a `--smoke` run. Use them if your
  code needs to know where it is running.
- kgpu refuses to pack your home folder or the top of a drive, and stops at 200 MB of code. For bigger data, use
  `--data`, or list the big files in `.gitignore`.

## What `kgpu run` does

1. **Packs your project.** If it is a git repository, kgpu sends every file that `.gitignore` does not list, and warns
   you when your script seems to need one that it does (it reads your code and arguments, not config files). Otherwise it sends the folder. It never sends virtual environments, caches, `outputs/` or credential files (`kaggle.json`, `.env`,
   `*.pem`, and similar).
2. **Chooses how to start it** from what your code does:

   | Your code | Started with |
   |---|---|
   | DistributedDataParallel / `init_process_group`, Hugging Face Trainer, Accelerate | `torchrun`, one process per GPU |
   | Hugging Face Trainer with `device_map="auto"` | `python` (one process spreads the model over both GPUs) |
   | PyTorch Lightning, `torch.multiprocessing.spawn` | `python` (they start their own processes) |
   | anything else | `python`, on one GPU |
   | a notebook (`.ipynb`) | IPython, so `!pip` and `%magic` lines work |

   Only the code your script runs counts, not other scripts in the project. kgpu reads the code and can miss a setup
   hidden in a config file: your script then runs once, and kgpu points out the idle GPU.

   `--launch python` (one process) or `--launch torchrun` (one per GPU) replaces the choice. `--gpus 0` runs in a free
   CPU session.

   `device_map="auto"` is one case to choose yourself: if the model fits on one GPU, use `--launch torchrun`.
3. **Runs it on Kaggle.** It pushes the project, installs the dependencies, and streams the output with live GPU
   readings and your own metrics. It also warns about common waste, such as one GPU idle, the GPU waiting on data,
   memory full, bf16 or `nn.DataParallel` on a T4. In PyTorch programs it counts which number formats the training uses
   and how long it waits for its `DataLoader`; `lint = false` in `kgpu.toml` turns this off. If Kaggle starts the session without its GPUs, the run stops at
   once and queues itself again (setting `gpu_retries`, default 2) instead of running on CPU.
4. **Downloads the outputs** to a folder with the run's number and the script's name, such as `outputs/12-train/`.
   The log and kgpu's own files are in its `_kgpu/` folder.

Each run of a project has a number: 1, 2, 3. `kgpu runs` shows them all, with their settings, result and cost.
`kgpu runs 12` shows one: why it failed, how busy the GPUs were, and which files changed since the run before. The
other commands take the number too, as in `kgpu logs 12`. All this is recorded in `.kgpu/` in your project.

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
kgpu sweep                                        # a list of experiments in one 2x T4 session (sweep.toml)
kgpu run train.py --secret HF_TOKEN               # a Kaggle Secret, passed as an environment variable
kgpu shell                                        # a terminal on a Kaggle GPU machine
kgpu compare                                      # the results of the newest sweep, best first
kgpu guide --save .agents/skills                  # teach your AI coding assistant to use kgpu (see below)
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
    kgpu.log(
        step=step, total_steps=total_steps, loss=loss.item()
    )  # live chart in the dashboard; also saved to metrics.jsonl
    if ckpt.due(step):  # every 30 minutes, and when the time limit is near
        ckpt.save(step, model=model, optimizer=opt, scaler=scaler)
    if ckpt.should_stop():
        break
```

With `--chain N`, a run that stops at its time limit starts the next one by itself. This works with `--detach`,
and with your computer off. `load_latest` finds the previous run's checkpoint. Saves are atomic. Under
DistributedDataParallel, only rank 0 writes.

With `total_steps`, kgpu shows about how long the training still needs, once a fifth of it is done, and warns if the time
limit will come first. It never guesses the total: without `total_steps` it shows no finish time. If exactly the same
run (same files, arguments and data) finished before, kgpu tells you how long it took. In a sweep, each experiment gets
its own estimate.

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

### Sweeps: many experiments, one session

`kgpu sweep` runs a list of experiments of one script in one Kaggle 2x T4 session. Each experiment gets one T4, and the
next one starts as soon as a T4 is free. They all wait in Kaggle's queue only once, and because Kaggle charges GPU quota
per session, two at a time cost the same as one. List them in `sweep.toml`, next to the code:

```toml
script = "train.py"

[[experiment]]
name = "lr-1e-3"
args = ["--lr", "1e-3"]

[[experiment]]
name = "lr-3e-4"
args = ["--lr", "3e-4"]

[[experiment]]
name = "lr-1e-4"
args = ["--lr", "1e-4"]
```

- **Order:** the file's order, 2 to 100 experiments (exactly 2 before kgpu 0.6.0). If one fails, the others go on.
- **Limit:** `--time 2h` is also the most GPU quota the sweep can use (2 h). Near the limit, running experiments get a
  warning signal and time to save. An experiment is not started when less time is left than the shortest one took.
- **Folders:** each experiment runs in its own copy of the project folder. Relative paths work as in a normal run, and
  `kgpu.Checkpointer` and the metrics go to that experiment's own folder. When it ends, kgpu removes the project files
  it did not change from its folder, to save space.
- **Output:** every line is marked with its experiment: `[lr-1e-3] loss 0.5`. The live view shows what runs on each GPU,
  how far it is, its newest `kgpu.log()` values, and how many experiments are done, failed or waiting.
- **Results:** `outputs/12-sweep/experiments/<name>/`, and a table of all experiments in `outputs/12-sweep/results.csv`.
  The sweep exits 0 only when all of them ran and exited 0.
- **Not possible yet:** `--chain`, `--parallel`, `--smoke`, a notebook as the script, or an experiment on both GPUs.
  `--gpus 0` runs the sweep on a free CPU session.

At the end kgpu prints the table: each experiment's values, its time, and how it ended. To rank it, say in `sweep.toml`
which value counts and whether lower or higher is better:

```toml
[result]
name = "val_loss"   # a value your script gives to kgpu.log()
best = "min"        # or "max"
```

If your script only prints the value, add a regular expression that finds it. This one is for nanoGPT:

```toml
[result]
name = "val loss"
best = "min"
pattern = 'step (?P<step>\d+): .*val loss (?P<value>[\d.]+)'
```

```
experiment  best val loss  at step  last    time    ended  args
lr-1e-3     1.4549         1750     1.6948  13 min  done   ... --learning_rate=1e-3
lr-3e-3     1.4567         2500     1.6334  14 min  done   ... --learning_rate=3e-3
```

`kgpu sweep --rest` continues the newest sweep in a new session. It runs only the experiments that failed, were stopped
by the time limit, never ran, or were added to `sweep.toml` since, each from its beginning. The table then covers all
sessions. If a file of the project, the arguments or the data changed, it refuses, because the results would not be
comparable. New files that your script does not use, such as notes or logs, are fine. After fixing a bug, continue with
`kgpu sweep --rest --allow-changes`.

`kgpu compare` prints the table again at any time. It reads the saved log, so you can add or change `[result]` after the
sweep. `kgpu compare <run> <run>` puts several sweeps or normal runs into one table. Small differences can be chance:
repeat the best ones with other random seeds before you rely on them.

### AI coding assistants

`kgpu guide` prints a guide that teaches an AI coding assistant to use kgpu well: test for free first, ask you before it
spends GPU time, limit each run, and report the real results. It uses the open
[Agent Skills](https://agentskills.io) format. Save it in your project, in the folder your assistant reads:

```console
kgpu guide --save .agents/skills       # Codex, Gemini CLI, GitHub Copilot
kgpu guide --save .claude/skills       # Claude Code
```

For all your projects, use the same folder in your home directory, e.g. `~/.agents/skills`. The guide gives advice; it
does not stop an assistant from running commands. Set your assistant to ask before it runs them. After updating kgpu,
add `--replace` to write the new version.

## Example: train nanoGPT

This example takes a project that knows nothing about kgpu, [nanoGPT](https://github.com/karpathy/nanoGPT), and trains it
on Kaggle without changing its code. nanoGPT's smallest setup trains a 10.65-million-parameter GPT to write
Shakespeare-style text one character at a time. We train it twice in one session, with two learning rates, to compare
them.

**You need:** kgpu installed and signed in (see [Install and sign in](#install-and-sign-in)), git, and Python with
`numpy` and `requests`. You don't need a GPU.

**It costs:** 0.23 GPU hours of your weekly 30, and about 14 minutes once Kaggle starts the session.

### 1. Get the code and prepare the data

```console
git clone https://github.com/karpathy/nanoGPT
cd nanoGPT
python data/shakespeare_char/prepare.py     # downloads 1 MB of Shakespeare, writes train.bin and val.bin
git add -f data/shakespeare_char            # lets kgpu send those files
```

The last line matters. In a git repository, kgpu skips files that `.gitignore` lists, and nanoGPT's lists the data files.
Adding them with `-f` includes them; you don't need to commit. If you forget, kgpu warns before the run. This suits small files like these. For bigger data, use
[`--data`](#data).

### 2. Describe the two experiments

Save this as `sweep.toml` in the `nanoGPT` folder:

```toml
script = "train.py"

[[experiment]]
name = "lr-1e-3"
args = ["config/train_shakespeare_char.py", "--dtype=float16", "--learning_rate=1e-3"]

[[experiment]]
name = "lr-3e-3"
args = ["config/train_shakespeare_char.py", "--dtype=float16", "--learning_rate=3e-3"]

[result]
name = "val loss"
best = "min"
pattern = 'step (?P<step>\d+): .*val loss (?P<value>[\d.]+)'
```

`[result]` tells kgpu to rank the experiments by the validation loss that nanoGPT prints; lower is better.

Each `args` list is what you would type after `python train.py`. The parts are nanoGPT's own options:

- `config/train_shakespeare_char.py` is nanoGPT's configuration for this model: 5,000 training iterations.
- `--learning_rate` is the one setting that differs. `1e-3` is nanoGPT's choice for this model; `3e-3` is three times higher.
- `--dtype=float16` makes training about 5 times faster on a T4. Without it nanoGPT picks bf16, because PyTorch reports
  that the T4 supports it, but the T4 has no fast bf16. We measured about 0.09 s per iteration with fp16 and 0.48 s with bf16.

### 3. Run it

```console
kgpu sweep
```

kgpu sends the project to Kaggle, starts one experiment on each T4, and prints both outputs as they arrive:

```text
[lr-1e-3] step 1750: train loss 1.0977, val loss 1.4549
[lr-1e-3] saving checkpoint to out-shakespeare-char
[lr-3e-3] step 1750: train loss 1.1527, val loss 1.4643
```

Before it starts, kgpu warns that `train.py` mentions bf16, which is slow on a T4. You can ignore that here: this check
reads the code, not the `args`, and `--dtype=float16` already avoids bf16. kgpu warns again during the run
only if the training really uses bf16.

You can press Ctrl-C or close the terminal: the run continues on Kaggle. `kgpu attach` picks it up again and downloads
the results when it ends.

### 4. Read the results

![Line chart of loss against iteration for both learning rates. Training loss falls throughout, to 0.62 and 0.70. Validation loss falls to about 1.46 near iterations 1750 to 2500, then rises to 1.69 and 1.63](https://raw.githubusercontent.com/RajashSankarBordoloi/kgpu/main/docs/nanogpt-sweep.png)

Training loss measures the text the model learns from. Validation loss measures text it has not seen, so it is the one to
compare. Lower is better. At the end kgpu prints these numbers as a table, best first (`kgpu compare` shows it again):

| Learning rate | Lowest validation loss | At iteration | Validation loss at the end (5,000) |
|---|---|---|---|
| `1e-3` | 1.4549 | 1,750 | 1.6948 |
| `3e-3` | 1.4567 | 2,500 | 1.6334 |

- **Neither learning rate wins.** The lowest losses differ by 0.002. In an earlier run of the same comparison with bf16,
  `3e-3` was ahead by 0.008. A gap that changes sign between runs is noise.
- **Both models overfit.** After about 2,000 iterations they start to memorize the training text, and validation loss
  rises. nanoGPT expects this on so little text, and saves a checkpoint only when validation loss improves, so you get
  the best model and not the last one.

### 5. Use the trained model

The results are on your machine, one folder per experiment:

```text
outputs/1-sweep/experiments/lr-1e-3/out-shakespeare-char/ckpt.pt
outputs/1-sweep/experiments/lr-3e-3/out-shakespeare-char/ckpt.pt
```

nanoGPT's `sample.py` writes new text with a checkpoint. This runs on your own computer, without a GPU. It needs
`pip install torch numpy tiktoken`. If your sweep has another number (see `kgpu runs`), change it in the path:

```console
python sample.py --out_dir=outputs/1-sweep/experiments/lr-1e-3/out-shakespeare-char --device=cpu --num_samples=1
```

Our checkpoint wrote:

```text
VOLUMNIA:
Help, till her!
Away! what hast thou spoken to tarry her with than
thou law our goodness? and what? brave me with me?

CORIOLANUS:
Good she is, I would not the people.
```

The names and the layout are right, and most of the words are real. The sentences make little sense, which is normal for a
model this small.

To try your own ideas, add more `[[experiment]]` tables with new names to `sweep.toml`. `kgpu sweep --rest` runs only the
new ones and puts them into the same table.

<details>
<summary>Exact versions and measurements</summary>

- Measured on 2026-12-22 with kgpu 0.4.0, nanoGPT commit `3adf61e`, PyTorch 2.11.0 and 2x Tesla T4.
- The program ran for 818 s and used 0.23 GPU hours for both experiments together. The same sweep without
  `--dtype=float16` ran for 4,157 s and used 1.16 GPU hours.
- Each learning rate was trained once per sweep, with nanoGPT's fixed random seed. Your numbers can differ slightly.

</details>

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
- Two experiments of a sweep run at once and share the session's 4 CPU cores and 30 GB RAM, so data loading can slow
  both. All of them share the 20 GB of output space. Each has one T4 (15 GB): a model that needs both GPUs cannot run
  in a sweep.
- CPU sessions use a CPU-only PyTorch build. `--smoke` catches import errors, wrong paths and missing files. It does
  not catch GPU-specific problems.
- The T4 has no fast bf16. Use fp16 mixed precision (`torch.autocast("cuda", torch.float16)` with a `GradScaler`).
  In our measurements this trained 2.5 to 3.9 times faster than fp32.

## Contributing and license

See [CONTRIBUTING.md](https://github.com/RajashSankarBordoloi/kgpu/blob/main/CONTRIBUTING.md). To report a security
issue, see [SECURITY.md](https://github.com/RajashSankarBordoloi/kgpu/blob/main/SECURITY.md).

Apache-2.0. kgpu is not affiliated with or endorsed by Kaggle or Google.
