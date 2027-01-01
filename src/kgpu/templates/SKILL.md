---
name: kgpu
description: Runs Python training code on Kaggle's free GPUs (2x T4) from the terminal with the kgpu command. Use when the user wants to train or test a model on Kaggle or on a free GPU, run several experiments or a hyperparameter sweep, check a Kaggle run, or see how much GPU quota is left.
license: Apache-2.0
compatibility: Needs the kgpu command (pip install kgpu), internet access and the user's Kaggle account.
---

# Running code on Kaggle's GPUs with kgpu

kgpu packs the project folder, runs a script on Kaggle and brings the outputs back. The user's GPU quota is limited
(normally about 30 hours a week, see `kgpu quota`; charged per second while a session runs). Treat it like the user's
money.

## Rules

1. **Ask before spending GPU time.** Say what will run and the most it can cost: the `--time` value. Wait for a yes.
   Free, without asking: `kgpu try`, `--gpus 0`, `kgpu quota`, `kgpu runs`, `kgpu compare`.
2. **Test for free first.** Run `kgpu try train.py` before the first GPU run and after every code change. Of its 5
   minutes the script gets a little over 3, less the time to install packages. `--time 10m` gives more, also for free.
3. **Always set `--time`** on GPU runs, a little above what you expect. It is a hard limit on the cost. The script gets
   less: kgpu asks it to stop up to 10 minutes earlier, so that it can save. The start of a run shows the exact time.
4. **Do not run `kgpu login` yourself.** It opens the user's browser. If a command exits with code 3, ask the user to
   run it. Never print or read the files in `~/.kaggle`.
5. **Ask before `kgpu stop` and `kgpu clean`.** Stopping loses unsaved work. Cleaning deletes from the user's account.
6. **Report what happened, not what should have.** Quote the result, the error if there is one, and the GPU hours used.

## One run

```
kgpu quota                                            # hours left this week
kgpu try train.py --plain                             # free test without a GPU, at most 5 minutes (--time: more)
kgpu run train.py --epochs 5 --time 1h --detach --plain
kgpu runs 12 --json                                   # the state of run 12, without waiting
kgpu attach --plain                                   # follow it; when it is over: outputs and result
```

- kgpu takes its own options, the script gets all others. If both have one of the same name (often `--data`), write
  the script's after `--`. The first line of a run shows what the script gets.
- Use `--detach` for GPU runs. A run can wait in Kaggle's queue for minutes or hours, and following it blocks. Waiting
  in the queue costs nothing. Check `kgpu runs 12 --json` (with the run's own number) now and then, not every few seconds.
- When `state` is `COMPLETE` or `ERROR`, run `kgpu attach --plain` once: it downloads the outputs to
  `outputs/<number>-<script>/` and prints how the run ended, the GPU hours used and, if it failed, the cause.
- `kgpu logs` prints the program's output again; for a job that is still running, what it has printed until now, and
  then it stops.
- `COMPLETE` with exit code 0 can also be a run that its time limit cut off: with `--json`, `time_limit_reached` is then
  `true`. Only `false` means that it ended by itself; `null` is not known. `gpu_hours` is the cost as a number.
- "finished, but 2 of the 4 Python programs it started failed" is not a success, although the exit code is 0 (with
  `--json`: `started_programs`). Find out why before you go on, above all before a GPU run.
- `kgpu runs` lists all runs with their number, result and cost; `kgpu runs 12` shows one, with the cause if it failed.
- Every command takes `--json` (one JSON object per line) or `--plain`.

## Several experiments: one sweep, not many runs

A sweep runs a list of experiments in one session, two at a time, one on each T4, and waits in the queue only once.
Write `sweep.toml`:

```toml
script = "train.py"

[result]             # what to rank by; ask the user if it is not clear
name = "val_loss"    # a value the script gives to kgpu.log()
best = "min"         # or "max"

[[experiment]]
name = "lr-1e-3"
args = ["--lr", "1e-3"]

[[experiment]]
name = "lr-3e-4"
args = ["--lr", "3e-4"]
```

```
kgpu sweep --time 2h --detach --plain                 # costs at most 2 GPU hours, however many experiments
kgpu attach --plain                                   # follow it; ends with the results table
kgpu compare --plain                                  # the table again, from the saved log
kgpu sweep --rest --time 1h --detach --plain          # only those that failed, were stopped or never ran
```

- If the script only prints its value, add `pattern = 'val loss ([\d.]+)'` to `[result]`. It works after the sweep, too.
- `--rest` refuses when project files changed. Use `--allow-changes` only if the change cannot affect the results that
  are already there, and tell the user.
- One run per setting shows little when the differences are small. Say so, and suggest repeating the best ones with
  other seeds.

## Making the code fit

- **Use fp16, not bf16.** PyTorch says a T4 supports bf16, but it is several times slower there:
  `torch.autocast("cuda", torch.float16)` with a `GradScaler`, or `fp16=True` in a Hugging Face Trainer.
- **Both GPUs for one model** need DistributedDataParallel, a Hugging Face Trainer or Accelerate. kgpu starts these
  with torchrun by itself. In a sweep each experiment has one GPU.
- **Report progress** with `kgpu.log(step=step, total_steps=total, loss=loss)` after `import kgpu`. kgpu then shows the
  time left. The import works on the user's computer too.
  It also works in a Python that the script starts itself, such as an older one made with uv, if that program gets the
  script's environment variables. kgpu reads the values from the job's output: if you send the program's output to a
  file, print its lines that start with `KGPU ` too. Of several programs at once, let only the longest report steps.
- **What is sent:** the project folder except what `.gitignore` lists (at most 200 MB), to a private notebook. Run
  `kgpu files` before the first run: it lists this without sending anything. If private notes or large files are among
  them, ask the user and set `send` in `kgpu.toml`, e.g. `send = ["src", "configs"]` or `send = ["!notes"]`.
- **Data:** for large files, use `--data ./folder` or `--data owner/dataset`; the job finds it at the path in
  `$KGPU_DATA`.
- **Packages:** `requirements.txt` is installed in the job. Kaggle already has PyTorch and the usual libraries: do not
  pin their versions without a reason.
- **Several trainings in one script:** before each one, compare the time left with the longest so far, and stop if it does
  not fit: `float(os.environ["KGPU_DEADLINE"]) - time.time()`. What the time limit cuts off is
  lost if it was not saved, and it cost GPU time. The variable is set only inside a kgpu job.
- **A GPU that a competition lends** (`--accelerator NAME --data competition:NAME`, mostly with `--no-internet`): only if the
  user says that they joined the competition and that the work is for it. Anything else can get their account banned. Kaggle can
  count these hours faster than time passes, so `--time` is not the most it can cost: say so when you ask. If Kaggle gives T4s
  instead, kgpu stops at once (exit code 5); do not try again with the same command.
- **Longer than 12 hours,** Kaggle's limit: `kgpu.Checkpointer` in the code and `--chain N`.
- **Secrets** such as `HF_TOKEN`: `--secret HF_TOKEN`, after the user attached it to the notebook on kaggle.com. Never
  write one into a file or an argument.

## When something fails

| Exit code | Meaning | What to do |
|---|---|---|
| 1 | the program failed on Kaggle, or ended with an exit code of its own ("ended with exit code 10") | read the end of the log (`kgpu logs`). An error: fix it, `kgpu try` again. A code of its own: look up in the script what it means; the outputs are there as always |
| 2 | wrong usage | the message says how to fix it |
| 3 | not logged in | ask the user to run `kgpu login` |
| 4 | not enough quota | tell the user when it resets (`kgpu quota`) |
| 5 | Kaggle refused, had no GPU, or gave T4s instead of the `--accelerator` | read the message; at most 2 GPU sessions run at once |
| 6 | network problem | look at `kgpu runs` first: if the run is there, use `kgpu attach`; only if not, run the same command again (a second run costs quota) |
| 141 | the output was cut off, for example by `head`, before the command was done | if you were starting a run or a sweep, look at `kgpu runs` first: it may have been sent |

Take kgpu's warnings seriously: they come from what the run really does. If a run dies with an error you do not
understand, show the user the message instead of trying again and again: each try costs quota.
