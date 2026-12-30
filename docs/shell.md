# A terminal on a Kaggle machine

[Back to the README](../README.md)

`kgpu shell` opens a terminal on a Kaggle machine, with your project in `/kaggle/working`. The session starts in
about 15 seconds.

```console
kgpu shell              # GPU session (uses GPU quota while it is open)
kgpu shell --gpus 0     # CPU session (no GPU quota)
```

The GPU session always has the two T4s, also with `accelerator` in `kgpu.toml`.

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
