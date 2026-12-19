# kgpu

Run your Python training code on Kaggle's free GPUs (2x NVIDIA T4, 30 GPU hours a week) from your own terminal,
with a live GPU dashboard, and get the results back on your machine.

```console
$ kgpu run train.py --plain
kgpu: launch: torchrun on both GPUs: Hugging Face Trainer (launched this way it uses DDP instead of the slower DataParallel)
kgpu: GPU0 98% 3.0GiB 66/70W 1020MHz [power cap] | GPU1 98% 3.0GiB 67/70W 1065MHz [power cap]
kgpu: metric step=313 eval_loss=0.4622 eval_accuracy=0.9112 eval_runtime=4.941 epoch=1
kgpu: program exited with code 0 after 134.3 s
state: COMPLETE
gpu_quota_used: 0.04 h
outputs: outputs/20261219-064740-23e7
```

(Lines from a real run of [examples/hf-text-classification](https://github.com/RajashSankarBordoloi/kgpu/blob/main/examples/hf-text-classification/train.py), shortened.
In a terminal the default view is a live dashboard with charts.)

No notebook editing, no copying files back and forth, no tunnels. kgpu uses Kaggle's official API with your own
account, so it works the same for everyone and depends on nothing else.

## Install

```console
pip install kgpu        # or: pipx install kgpu / uv tool install kgpu
kgpu login              # opens Kaggle's own sign-in page
kgpu doctor             # checks login, quota and terminal
```

Python 3.11 or newer on Windows, macOS or Linux. GPU sessions need a phone-verified Kaggle account
(kaggle.com > Settings > Phone verification).

## Start in one minute

```console
kgpu init                  # a commented kgpu.toml and a fast train.py template (ResNet-9 on CIFAR-10)
kgpu run train.py --smoke  # check it on a free CPU session: no GPU quota used
kgpu run train.py          # the real run: 93.7% test accuracy in about 3 minutes on 2x T4 (0.06 GPU hours)
```

`kgpu init my-project` starts the same in a new folder.

## Use it in your own project

Run kgpu from your project's folder, or any folder inside it: the project is the nearest folder holding
`pyproject.toml`, `.git` or `kgpu.toml` (otherwise the folder you are in). Most projects need no changes:

| Your project has | In the job |
|---|---|
| a script, a notebook or a module | `kgpu run scripts/train.py`, `kgpu run eda.ipynb`, `kgpu run -m pkg.train` |
| `requirements.txt` | installed with pip before your program starts |
| dependencies in `pyproject.toml` (uv, Poetry 2, Hatch, PDM) | `[project].dependencies` installed with pip, after `requirements.txt` |
| a src layout (`src/<package>/`) | importable: `src/` is on the import path |
| a data folder | `--data ./data` uploads it once; your code reads it from `KGPU_DATA` (see Data below) |
| tokens (Hugging Face, Weights & Biases) | Kaggle Secrets, passed by name with `--secret` (see Secrets below) |

Worth knowing:

- Your program starts in the project folder, as if you had typed `python scripts/train.py` there: open files
  relative to the project folder or to `__file__`.
- Kaggle's machines come with PyTorch, transformers and most popular packages; pip keeps them when they satisfy
  your version ranges. Pinning other versions downloads them in every run. Lock files (`uv.lock`, `poetry.lock`)
  are not used.
- Everything your program writes under the project folder in the job (`KGPU_OUTPUT_DIR`) comes back to
  `outputs/<run id>/`, except your own unchanged files.
- `KGPU_RUN_ID` is set only inside a kgpu job, and `KGPU_SMOKE=1` only in a `--smoke` run, if your code needs to
  tell where it runs.
- kgpu refuses to pack your home folder or the top of a drive, and stops at 200 MB of code: pass data with
  `--data`, or list big files in `.gitignore`.

## What `kgpu run` does

1. Packs your project: git-tracked files when it is a git repository, otherwise the folder, never virtual
   environments, caches, `outputs/` or credential files (`kaggle.json`, `.env`, `*.pem`, ...).
2. Picks how to start it, from what the code does:

   | Your code | Started with |
   |---|---|
   | DistributedDataParallel / `init_process_group`, Hugging Face Trainer, Accelerate | `torchrun`, one process per GPU |
   | PyTorch Lightning | `python` (Lightning starts its own processes) |
   | anything else | `python` on one GPU |
   | a notebook (`.ipynb`) | IPython, so `!pip` and `%magic` lines work |

   `--gpus 0|1|2` overrides it (`0` is a free CPU session).
3. Pushes it to Kaggle, installs its dependencies, streams its output with live GPU readings and your own metrics,
   and warns about common waste: one GPU idle, the GPU waiting on data, memory full, bf16 or `nn.DataParallel` on
   a T4.
4. Downloads the outputs (everything your program wrote to its working folder) to `outputs/<run id>/`.

Ctrl-C detaches and leaves the run going (`kgpu attach` follows it again; `kgpu stop` cancels it). Every run is
recorded in `.kgpu/` in your project: `kgpu runs`, `kgpu status`, `kgpu logs`, `kgpu pull`.

## Common tasks

```console
kgpu run train.py -- --epochs 5 --lr 3e-4      # arguments after -- go to your script
kgpu run -m pkg.train -- --epochs 5           # a module, as python -m runs it
kgpu run train.py --data ./data                # upload a folder once (private dataset), again only when it changes
kgpu run train.py --data competition:titanic   # or owner/dataset, or model:<owner>/<model>/<framework>/<variation>
kgpu run train.py --detach                     # start and return; kgpu attach later
kgpu run train.py --time 2h                    # Kaggle-side time limit (default and maximum 12 h)
kgpu run train.py --chain 3                    # longer than 12 h: each run resumes from the last checkpoint
kgpu run train.py --pull "*.pt"                # download only some outputs (--exclude for the opposite)
kgpu run train.py --parallel "--lr 1e-3" --parallel "--lr 3e-4"   # side by side (2 GPU sessions at a time)
kgpu run train.py --secret HF_TOKEN            # a Kaggle Secret as an environment variable
kgpu shell                                     # a terminal on a Kaggle GPU machine
kgpu quota                                     # GPU hours left this week
kgpu clean                                     # delete this project's notebook and datasets from Kaggle
```

Lasting settings go in `kgpu.toml`; `kgpu init` writes them all, commented, with their defaults. Precedence:
flags, then `KGPU_*` environment variables, then `kgpu.toml`, then defaults.

### Data

Your program finds its inputs through environment variables, so the same code runs locally and on Kaggle:

```python
import json, os

data_dir = os.environ.get("KGPU_DATA", "./data")  # the first --data input
inputs = json.loads(os.environ.get("KGPU_INPUTS", "{}"))  # all of them: {name: path}
```

Kaggle unpacks uploaded zip files, so a folder arrives as the same files you have locally. Don't change a `--data`
folder while a `--chain` is running: the next run would upload the changed copy.

### Checkpoints and runs longer than 12 hours

Kaggle stops every session at 12 hours. `kgpu.Checkpointer` saves safely, stops in time, and resumes:

```python
import kgpu

ckpt = kgpu.Checkpointer(every="30m")
start = ckpt.load_latest(model=model, optimizer=opt, scaler=scaler)  # 0 when there is nothing to resume
for step in range(start, total_steps):
    ...
    kgpu.log(step=step, loss=loss.item())  # live chart in the dashboard; saved to metrics.jsonl
    if ckpt.due(step):  # every 30 minutes, and when the time limit is near
        ckpt.save(step, model=model, optimizer=opt, scaler=scaler)
    if ckpt.should_stop():
        break
```

With `--chain N`, a run that stops at its time limit starts the next one itself (also with `--detach` and your
computer off), and `load_latest` finds the previous run's checkpoint. Saves are atomic; under
DistributedDataParallel only rank 0 writes. `import kgpu` works inside every job; outside one, the same calls
save to `./checkpoints` and print metrics.

### Secrets

Keep tokens out of your code. Kaggle keeps secrets per notebook, and your project's notebook (`kgpu-<folder>`)
exists once it has run:

1. Run once with `--secret NAME` (or `secrets = ["NAME"]` in `kgpu.toml`). kgpu warns that the secret is missing;
   your program still starts.
2. Open the notebook link kgpu printed ("pushing to ..."), then Edit > Add-ons > Secrets, and attach the secret.
3. Every later run gets it as the environment variable `NAME`.

kgpu reads secrets through Kaggle's own client inside the job; only their names appear in its logs.

### `kgpu shell`

An interactive terminal on a Kaggle machine with your project in `/kaggle/working`: run commands, `cd`, `python`,
`nvidia-smi`. `:put` and `:get` move files of any size, `:url` gives a browser link (JupyterLab), `exit` stops the session. It
stops by itself after 20 minutes without input (`shell_idle_s`), because an open GPU session uses quota.

## Quota

Kaggle allows about 30 GPU hours a week (it varies), reset every Saturday 00:00 UTC. A 2x T4 session counts once,
not twice. kgpu shows what is left before each GPU run, refuses to start when less than `min_quota_s` remains, and
reports what each run used. CPU sessions (`--gpus 0`, `--smoke`) are free.

## Scripting

`--json` prints one JSON object per line (events, metrics, alerts, the final result); `--plain` prints plain
lines. Exit codes: `0` success, `1` the program failed on Kaggle, `2` usage error, `3` login, `4` not enough
quota, `5` Kaggle refused, `6` network, `130` detached with Ctrl-C.

## Limits worth knowing

- One machine per run: 2x T4 (15 GB each), 4 CPU cores, 30 GB RAM, 20 GB of output space.
- Kaggle runs at most 2 GPU sessions at once per account; with `--parallel`, more wait for a free one.
- The CPU sessions use a CPU-only PyTorch build: `--smoke` catches import errors, wrong paths and missing files,
  not GPU-specific problems.
- The T4 has no fast bf16: use fp16 mixed precision (`torch.autocast("cuda", torch.float16)` with a `GradScaler`),
  which trained 2.5-3.9x faster than fp32 in our measurements.

## Contributing

See [CONTRIBUTING.md](https://github.com/RajashSankarBordoloi/kgpu/blob/main/CONTRIBUTING.md). Security reports: [SECURITY.md](https://github.com/RajashSankarBordoloi/kgpu/blob/main/SECURITY.md).

## License

Apache-2.0. kgpu is not affiliated with or endorsed by Kaggle or Google.
