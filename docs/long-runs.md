# Checkpoints and long runs

[Back to the README](../README.md)

Kaggle stops every session at 12 hours. `kgpu.Checkpointer` saves safely before the stop and resumes from there:

```python
import kgpu

ckpt = kgpu.Checkpointer(every="30m")
start = ckpt.load_latest(model=model, optimizer=opt, scaler=scaler)  # 0 when there is nothing to resume
for step in range(start, total_steps):
    ...
    kgpu.log(step=step, total_steps=total_steps, loss=loss.item())  # shown live, and saved to metrics.jsonl
    if ckpt.due(step):  # every 30 minutes, and when the time limit is near
        ckpt.save(step, model=model, optimizer=opt, scaler=scaler)
    if ckpt.should_stop():
        break
```

```console
kgpu run train.py --chain 3        # up to 3 runs of 12 hours, one after the other
```

With `--chain N`, a run that stops at its time limit starts the next one by itself. This works with `--detach`,
and with your computer off. `load_latest` finds the previous run's checkpoint. Saves are atomic. Under
DistributedDataParallel, only rank 0 writes.

With `total_steps`, kgpu shows about how long the training still needs, once a fifth of it is done and at least a minute
has passed since the first step. It warns if the time limit will come first. It never guesses the total: without
`total_steps` it shows no finish time. If a step takes much longer than those before it, kgpu says that too. If exactly
the same run (same files, arguments and data) finished before, kgpu tells you how long it took. In a sweep, each
experiment gets its own estimate.

## How much time a script gets

`--time` is the most a run can cost. A script gets a little less, so that it can save before Kaggle stops the run:

| `--time` | Asked to stop (SIGTERM) after | Ended after |
|---|---|---|
| `5m` (`kgpu try`) | 3 min 40 s | 4 min 30 s |
| `50m` | 41 min 10 s | 49 min 30 s |
| `2h` | 1 h 49 min 30 s | 1 h 59 min 30 s |
| `12h` | 11 h 49 min 30 s | 11 h 59 min 30 s |

The time counts from the start of the job on Kaggle: installing packages is part of it, waiting for a machine is not.
kgpu shows it when a run starts. If a free test needs longer: `kgpu try train.py --time 10m`.

- **To plan with it in your code**, read the environment variable `KGPU_DEADLINE`: the time by which the script should
  have saved and ended, at most a minute before the signal. It is a Unix time, as from `time.time()`. It is not set
  outside of kgpu. `kgpu.Checkpointer` already uses it.
- **To change it**, set `warn_margin_s` in `kgpu.toml`: the seconds between the signal and the end. Without it, that is a
  sixth of `--time`, and at most 10 minutes. A script that saves all the time needs less, for example `warn_margin_s = 60`.

`import kgpu` also works outside a job. There, the same calls save to `./checkpoints` and print metrics.
