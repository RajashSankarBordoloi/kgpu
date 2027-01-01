# kgpu

[![PyPI](https://img.shields.io/pypi/v/kgpu)](https://pypi.org/project/kgpu/)
[![Python](https://img.shields.io/pypi/pyversions/kgpu)](https://pypi.org/project/kgpu/)
[![CI](https://github.com/RajashSankarBordoloi/kgpu/actions/workflows/ci.yml/badge.svg)](https://github.com/RajashSankarBordoloi/kgpu/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/kgpu)](https://github.com/RajashSankarBordoloi/kgpu/blob/main/LICENSE)

Train your Python code on Kaggle's free GPUs, from your own terminal. Kaggle gives you two NVIDIA T4 GPUs, normally
about 30 hours a week. kgpu sends your project there privately, shows the training live, and brings the results back.

![A terminal: kgpu run train.py shows what will run and the most it can cost, then how far the training is with both GPUs at 98%, and at the end the accuracy, the GPU hours used and where the model is](https://raw.githubusercontent.com/RajashSankarBordoloi/kgpu/main/docs/demo.gif)

A real run of the example below, at 8 times the speed and without the wait for a machine: 93.3% test accuracy on CIFAR-10
for 0.05 GPU hours.

## Start

You need Python 3.11 or newer, and a Kaggle account with a verified phone number (kaggle.com > Settings), because
Kaggle gives GPUs only to those.

```console
pip install kgpu
kgpu login                  # once: opens Kaggle's own sign-in page
```

Then try it with the example project:

```console
kgpu init my-project        # writes an example train.py and the settings file
cd my-project
kgpu try train.py           # a free test without a GPU
kgpu run train.py           # the real training, about 3 minutes
```

A run can wait for a free Kaggle machine, sometimes for half an hour or more. Waiting costs nothing, and you can close
the terminal: `kgpu attach` picks the run up again.

## Use it with your own code

Go to your project's folder and run your script. Most projects need no changes.

```console
kgpu run train.py --epochs 5 --time 2h
```

- **Arguments:** kgpu takes its own options, such as `--time`, and your script gets the rest.
- **Both GPUs:** kgpu reads your code. DistributedDataParallel, the Hugging Face Trainer, Accelerate and PyTorch Lightning
  run on both GPUs. A script made for one GPU uses one.
- **Packages:** it installs what `requirements.txt` or `pyproject.toml` lists. PyTorch is already there.
- **Files:** it sends the project without what `.gitignore` lists. `kgpu files` shows what that is, and `send` in `kgpu.toml`
  [changes it](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/how-it-works.md#what-kgpu-sends). For a data
  folder, add `--data ./data`; your script finds it at `$KGPU_DATA`.
- **Results:** files your script saves come back to `outputs/12-train/`: the run's number and the script's name.

Notebooks (`kgpu run eda.ipynb`) and modules (`kgpu run -m pkg.train`) work, too.

## Everyday commands

```console
kgpu try train.py           # test for free: import errors, missing files, wrong paths
kgpu run train.py           # train on the GPUs
kgpu runs                   # everything you ran, with results and cost
kgpu runs 12                # one run: the error and its line, GPU use, what changed in the code
kgpu attach                 # watch the newest run again and fetch its results
kgpu stop                   # cancel it
kgpu quota                  # GPU hours left this week
```

`kgpu --help` shows the rest, and `kgpu run --help` explains one command.

## Compare many settings

`kgpu sweep` works through a list of experiments in one session, one on each GPU at a time. Two at once cost the same GPU
hours as one. An experiment can change anything your script takes as an argument. Put the list into `sweep.toml`:

```toml
script = "train.py"

[result]
name = "val_acc"     # a value your script gives to kgpu.log()
best = "max"

[[experiment]]
name = "small-batch"
args = ["--lr", "1e-3", "--batch-size", "64"]

[[experiment]]
name = "large-batch"
args = ["--lr", "1e-3", "--batch-size", "512"]

[[experiment]]
name = "large-batch-fast"
args = ["--lr", "4e-3", "--batch-size", "512"]
```

At the end, a table ranks them and shows the settings that differ. This one is from a small digit classifier, run for free
with `--gpus 0`:

```text
     experiment        lr    batch-size  best val_acc  at step  time
  1  small-batch       1e-3  64          0.9759        3        28 s
  2  large-batch-fast  4e-3  512         0.9714        3        12 s
  3  large-batch       1e-3  512         0.95          3        23 s
```

If your script only prints its result, a search pattern finds it. If experiments fail, `kgpu sweep --rest` runs only
those. [More about sweeps](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/sweeps.md)

## What it costs

kgpu is free, and so are Kaggle's GPUs, up to the weekly hours.

- Before a run, kgpu shows the most it can cost. `--time 2h` limits it to 2 GPU hours. Your script is asked to save and
  stop [a little earlier](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/long-runs.md#how-much-time-a-script-gets).
- After a run, it shows what it really used.
- If something wastes GPU time, such as an idle GPU or slow data loading, kgpu says what to change.

## When you don't need kgpu

Kaggle's own [command-line tool](https://github.com/Kaggle/kaggle-cli) is enough if your code is a single file or a notebook.
kgpu saves you work with projects of several files, both GPUs and many experiments.
[What each can do](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/kaggle-tools.md)

## More

- [How kgpu works](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/how-it-works.md): what it sends, how it starts your code, settings
- [Data and secrets](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/data-and-secrets.md): data folders, Kaggle datasets, tokens
- [Checkpoints and long runs](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/long-runs.md): saving progress, runs longer than Kaggle's 12 hours
- [Sweeps](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/sweeps.md): many experiments, ranking them, continuing
- [GPUs that a competition lends](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/competition-gpus.md): stronger than the T4s
- [A terminal on a Kaggle machine](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/shell.md): `kgpu shell`
- [AI coding assistants](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/ai-assistants.md): teach yours to ask before it spends GPU hours
- [Example: train nanoGPT](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/nanogpt.md): an unchanged project, for 0.23 GPU hours
- [Problems, exit codes and limits](https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/help.md): what to do when something fails, use in scripts

Something is wrong or missing? [Open an issue](https://github.com/RajashSankarBordoloi/kgpu/issues). To help, see
[CONTRIBUTING.md](https://github.com/RajashSankarBordoloi/kgpu/blob/main/CONTRIBUTING.md).

Apache-2.0. kgpu is not affiliated with or endorsed by Kaggle or Google.
