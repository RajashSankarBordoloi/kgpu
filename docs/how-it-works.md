# How kgpu works

[Back to the README](../README.md)

## Your project

Run kgpu from your project's folder, or any folder inside it. The project is the nearest folder containing
`pyproject.toml`, `.git` or `kgpu.toml`; if there is none, it is the folder you are in.

Most projects need no changes:

| Your project has | What kgpu does |
|---|---|
| a script, a notebook or a module | `kgpu run scripts/train.py`, `kgpu run eda.ipynb`, `kgpu run -m pkg.train` |
| `requirements.txt` | installs it with pip before your program starts |
| dependencies in `pyproject.toml` (uv, Poetry 2, Hatch, PDM) | installs `[project].dependencies` with pip, after `requirements.txt` |
| a src layout (`src/<package>/`) | makes `src/` importable |
| a data folder | `--data ./data` uploads it once; your code reads it from `KGPU_DATA` (see [Data and secrets](data-and-secrets.md)) |
| packages that need special pip options | call pip yourself at the start of your script: `subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "..."], check=True)` |
| tokens (Hugging Face, Weights & Biases) | Kaggle Secrets, passed by name with `--secret` (see [Data and secrets](data-and-secrets.md)) |

Good to know:

- Your program starts in the project folder, as if you had typed `python scripts/train.py` there. Open files
  relative to the project folder or to `__file__`.
- Kaggle's machines run Python 3.13 (December 2026) and already have PyTorch, transformers and most common packages. pip keeps them when they fit
  your version ranges. Pinning other versions downloads them again on every run. Lock files (`uv.lock`,
  `poetry.lock`) are not used.
- Files your program writes to `KGPU_OUTPUT_DIR` (in the project folder on Kaggle) come back to
  `outputs/12-train/` on your machine: the run's number and the script's name. Files you didn't change are not
  copied back.
- `KGPU_RUN_ID` is set only inside a kgpu job. `KGPU_SMOKE=1` is set only by `kgpu try`. Use them if your
  code needs to know where it is running. `KGPU_DEADLINE` says [until when](long-runs.md#how-much-time-a-script-gets).
- kgpu refuses to pack your home folder or the top of a drive, and stops at 200 MB of code. For bigger data, use
  `--data`, or list the big files in `.gitignore`.

## What kgpu sends

By default, the project without what `.gitignore` lists. The project does not have to be a git repository, but git has
to be installed, because kgpu asks it what the file means. `kgpu files` shows what is left, without sending anything:

```text
63 files, 392 KB from my-project/

  lit/                27 files, 29 KB
  experiments/        18 files, 287 KB
  src/                9 files, 62 KB
  outside of folders  9 files, 14 KB
```

To choose yourself, set `send` in `kgpu.toml`:

```toml
send = ["src", "configs/*.yaml"]          # only these
send = ["!notes", "!*.pdf"]               # everything except these
send = [".", "vendor/tool"]               # everything, and a folder that git ignores
```

- A folder that git ignores goes along whole when you name it. In other folders, ignored files stay out unless you name
  them: `"src/table.npz"`. A pattern such as `"src/*.npz"` never picks up ignored files; kgpu names them if it finds
  nothing else.
- The script you start and `requirements.txt` always go along. If your script seems to use a file that your choice leaves
  out, kgpu tells you before the run.
- An entry that matches nothing stops the run, so a slip cannot send what was meant to stay. Only a pattern after `!`,
  such as `"!data*"`, may match nothing yet, so it can keep out a folder that comes later. kgpu points it out.
- Virtual environments and caches stay out, and so do the folders of coding assistants (`.claude`, `.codex`, `.cursor`,
  `.gemini`, `.remember`, `.windsurf`) unless you name them. Files that hold credentials are never sent.
- Everything goes to a private notebook or a private dataset in your Kaggle account.

## Your script's arguments

kgpu takes its own options wherever they stand, and your script gets everything else after its name:

```console
kgpu run train.py --epochs 5 --time 2h       # the script gets --epochs 5
kgpu run train.py --time 2h -- --time 5      # after -- everything is the script's
```

The first line of a run shows what the script gets. You need `--` only when your script has an option of the same name as
one of kgpu's; kgpu tells you when that is so. If an option looks like a mistyped one of kgpu's and your code does not have
it, kgpu asks instead of passing it on.

## What happens in a run

1. **Packs your project** (see [what kgpu sends](#what-kgpu-sends)). It leaves out what `.gitignore` lists, and warns
   you when your script seems to need one of these files (it reads your code and arguments, not config files). It never
   sends virtual environments, caches, `outputs/` or credential files (`kaggle.json`, `.env`, `*.pem`, and similar).
2. **Chooses how to start it** from what your code does:

   | Your code | Started with |
   |---|---|
   | DistributedDataParallel / `init_process_group`, Hugging Face Trainer, Accelerate | `torchrun`, one process per GPU |
   | Hugging Face Trainer with `device_map="auto"` | `python` (one process spreads the model over both GPUs) |
   | PyTorch Lightning, `torch.multiprocessing.spawn` | `python` (they start their own processes) |
   | starts programs with `subprocess` and gives each its GPU (`CUDA_VISIBLE_DEVICES`) | `python` |
   | anything else | `python`, on one GPU |
   | a notebook (`.ipynb`) | IPython, so `!pip` and `%magic` lines work |

   Only the code your script runs counts, not other scripts in the project. kgpu reads the code and can miss a setup
   hidden in a config file: your script then runs once, and kgpu points out the idle GPU.

   `--launch python` (one process) or `--launch torchrun` (one per GPU) replaces the choice. `--gpus 0` runs in a free
   CPU session. On [a GPU that a competition lends](competition-gpus.md), "one per GPU" is however many the machine has.

   `device_map="auto"` is one case to choose yourself: if the model fits on one GPU, use `--launch torchrun`.
3. **Runs it on Kaggle.** It pushes the project, installs the dependencies, and streams the output with live GPU
   readings and your own metrics. It also warns about common waste, such as one GPU idle, the GPU waiting on data,
   memory full, bf16 or `nn.DataParallel` on a T4. In PyTorch programs it counts which number formats the training uses
   and how long it waits for its `DataLoader`. It also notes when [programs that your script
   starts](help.md#programs-that-your-script-starts) fail. `lint = false` in `kgpu.toml` turns both off. If Kaggle starts the
   session without its GPUs, the run stops at once and queues itself again (setting `gpu_retries`, default 2) instead
   of running on CPU.
4. **Downloads the outputs** to a folder with the run's number and the script's name, such as `outputs/12-train/`.
   The log and kgpu's own files are in its `_kgpu/` folder. `--pull "out/*"` or `--exclude "*.pt"` chooses which files
   to download, also when you leave the run with `--detach` and `kgpu attach` fetches them later.

Each run of a project has a number: 1, 2, 3. `kgpu runs` shows them all, with their settings, result and cost.
`kgpu runs 12` shows one: why it failed, how busy the GPUs were, and which files changed since the run before. The
other commands take the number too, as in `kgpu logs 12`. All this is recorded in `.kgpu/` in your project.

## Settings

Settings you want to keep go in `kgpu.toml`. `kgpu init` writes every setting into it, commented, with its
default. When the same setting is given in more than one place, the order is: command-line options, then `KGPU_*`
environment variables, then `kgpu.toml`, then the defaults.
