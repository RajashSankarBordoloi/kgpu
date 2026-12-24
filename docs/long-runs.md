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
has passed since the first step. It warns if the time limit will come first. It never guesses the total: without `total_steps` it shows no finish time. If exactly the same
run (same files, arguments and data) finished before, kgpu tells you how long it took. In a sweep, each experiment gets
its own estimate.

`import kgpu` also works outside a job. There, the same calls save to `./checkpoints` and print metrics.
