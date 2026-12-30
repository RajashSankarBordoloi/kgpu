# Sweeps: many experiments, one session

[Back to the README](../README.md)

`kgpu sweep` runs a list of experiments of one script in one Kaggle 2x T4 session. Each experiment gets one T4, and the
next one starts as soon as a T4 is free. They all wait in Kaggle's queue only once, and because Kaggle charges GPU quota
per session, two at a time cost the same as one. List them in `sweep.toml`, next to the code:

```toml
script = "train.py"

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

- **Settings:** `args` is what you would type after `python train.py`, so an experiment can change anything your script
  accepts.
- **Order:** the file's order, 2 to 100 experiments. If one fails, the others go on.
- **Limit:** `--time 2h` is also the most GPU quota the sweep can use (2 h). Near the limit, running experiments get a
  warning signal and time to save. An experiment is not started when less time is left than the shortest one took.
- **Folders:** each experiment runs in its own copy of the project folder. Relative paths work as in a normal run, and
  `kgpu.Checkpointer` and the metrics go to that experiment's own folder. When it ends, kgpu removes the project files
  it did not change from its folder, to save space.
- **Output:** every line is marked with its experiment: `[small-batch] loss 0.5`. The live view shows what runs on each GPU,
  how far it is, its newest `kgpu.log()` values, and how many experiments are done, failed or waiting.
- **Results:** `outputs/12-sweep/experiments/<name>/`, and a table of all experiments in `outputs/12-sweep/results.csv`.
  The sweep exits 0 only when all of them ran and exited 0.
- **Not possible yet:** `--chain`, `kgpu try`, a notebook as the script, or an experiment on both GPUs.
  `--gpus 0` runs the sweep on a free CPU session.
- **On another GPU:** with [a GPU that a competition lends](competition-gpus.md), one experiment runs on each GPU the machine
  has. `--rest` needs the same GPU as the first session.

At the end kgpu prints a table with each experiment's settings, values and time, and below it why any failed. To rank
it, say in `sweep.toml` which value counts and whether lower or higher is better:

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

```text
     experiment  learning_rate  best val loss  at step  time
  1  lr-1e-3     1e-3           1.4549         1750     13 min
  2  lr-3e-3     3e-3           1.4567         2500     14 min
```

Settings that differ between the experiments get a column each, if all of them fit into your window. Otherwise the
winner's settings stand below the table. `results.csv` has a column for every one. A dash means the experiment does not
set it, so your script's default applied.

`kgpu sweep --rest` continues the newest sweep in a new session. It runs only the experiments that failed, were stopped
by the time limit, never ran, or were added to `sweep.toml` since, each from its beginning. The table then covers all
sessions. If a file of the project, the arguments or the data changed, it refuses, because the results would not be
comparable. New files that your script does not use, such as notes or logs, are fine. After fixing a bug, continue with
`kgpu sweep --rest --allow-changes`.

`kgpu compare` prints the table again at any time. It reads the saved log, so you can add or change `[result]` after the
sweep. `kgpu compare 12 15` puts several sweeps or normal runs into one table. Small differences can be chance:
repeat the best ones with other random seeds before you rely on them.
