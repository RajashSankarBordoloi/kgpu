# Problems, exit codes and limits

[Back to the README](../README.md)

## Problems

Start with `kgpu doctor`. It checks your login, your GPU hours and your terminal.

| Symptom | What to do |
|---|---|
| `kgpu` is not found after installing | Reopen the terminal. With pipx or uv, run `pipx ensurepath` or check that the tool's folder is on your PATH. |
| Login fails (exit code `3`) | Run `kgpu login` again. Check that your Kaggle account is phone-verified. |
| "Only ... min of GPU quota left this week" (exit code `4`) | Wait for the weekly reset, or use `--gpus 0` for a CPU run. Check with `kgpu quota`. |
| Kaggle refuses the request (exit code `5`) | Read the message. Usually it is a limit: 2 GPU sessions at once, too many requests, a size limit or a permission. For the 2-session limit, wait for a running job to finish or stop it with `kgpu stop`. After too many requests, wait a few minutes; while kgpu follows a run, it waits and asks again by itself, for up to an hour. |
| Network error (exit code `6`) | Check your connection. If `kgpu runs` lists the run, it goes on without you: `kgpu attach` picks it up again. Run the same command again only if it is not listed; otherwise a second run would use GPU hours too. |
| "No files to send in ..." or "... is the top of a drive" | You are in an empty folder, your home folder or the top of a drive. Run kgpu from your project folder. |
| "Kaggle started this session without a GPU" | kgpu queued the run again by itself (up to `gpu_retries` times). If every attempt gets no GPU, it exits with code `5`: try again later, or use `--gpus 0` for a CPU run. |
| "Kaggle gave 2x Tesla T4, not ..." (exit code `5`) | Kaggle did not lend you the GPU you asked for with `--accelerator`: see [what to check](competition-gpus.md#if-kaggle-gives-you-t4s-instead). |
| "pip install of ... failed without internet" | The job had no internet to download the package from: [how to send it along](data-and-secrets.md#packages-without-internet). |
| A file is too large | Use `--data` for big files, or [leave them out](how-it-works.md#what-kgpu-sends). |
| A secret is missing | Attach it in the notebook's Add-ons > Secrets (see [Data and secrets](data-and-secrets.md)). |
| The run is still waiting | It is in Kaggle's queue. Use `kgpu attach` to watch it, or `kgpu stop` to cancel it. |

## Use in scripts

`--json` prints one JSON object per line: events, metrics, alerts and the final result, with `state`, `exit_code`,
`error` and, if programs that your script started have failed, `started_programs`. A run with `--accelerator` has that as
`accelerator`. `--plain` prints plain lines without the live view. Read these fields and not the words on the screen, which
can change.

These fields say what the state and the exit code do not. They are in the final result and in `kgpu runs --json`:

| Field | Meaning |
|---|---|
| `time_limit_reached` | `true`: the time limit stopped your program. Such a run can be `COMPLETE` with exit code 0, like one that finished. In a sweep: it stopped an experiment, or left no time to start one. |
| `gpu_hours` | GPU hours the run used, as a number; `0` without a GPU, `null` on [a GPU that a competition lends](competition-gpus.md) |
| `session_seconds` | how long the Kaggle session ran |
| `free_test` | whether it was a `kgpu try` |
| `passed`, `verdict` | only for a free test: whether your script is ready for a GPU run as far as the test can tell, and why. A test that got as far as its first GPU-only step has passed, although its state is `ERROR`. |

`null` means not known: the run has not ended, kgpu could not read its log to the end, or Kaggle ended the session itself.
The message that a run was sent has its `number`.

Exit codes:

| Code | Meaning |
|---|---|
| `0` | success |
| `1` | your program failed on Kaggle or ended with an exit code of its own, or an experiment of a sweep did |
| `2` | usage error |
| `3` | login problem |
| `4` | not enough quota |
| `5` | Kaggle refused the request, started every attempt of a GPU run without a GPU, or gave T4s instead of the GPU asked for with `--accelerator` |
| `6` | network problem |
| `130` | you detached with Ctrl-C |
| `141` | the program that read kgpu's output (such as `head`) ended first, so kgpu stopped before it was done. A run it had already sent goes on: see `kgpu runs` |

## Exit codes of your own

A script can end with a code that you chose, for example `sys.exit(10)` for "not finished, results saved". kgpu then says
"ended with exit code 10" and not "failed": it cannot know what your code means. The results come back as always.

- This holds for the codes 3 to 125, if there is no Python error in the log and no [program that your script
  started](#programs-that-your-script-starts) has failed. `1`, `2` and `120` are failures: Python itself uses them for
  errors.
- `kgpu run` and `kgpu try` still end with `1`, so that other programs notice. `--json` has your code as `exit_code`.
- An experiment of a sweep that ends with such a code counts as failed, because it is ranked by its result.

## Programs that your script starts

A script can start other Python programs, for example one on each GPU, and end without an error although they crashed.
kgpu notes how they end and says so: "finished, but 2 of the 4 Python programs it started failed", with their errors.

- It is a warning. The run still counts as finished and the exit code stays `0`, because kgpu cannot know whether your
  script expected the error. To make it a failure, let your script end with `sys.exit(1)`.
- It sees programs started with `subprocess`, but not `python -c`, and not those that are given an environment without
  the `PYTHONPATH` of your script.
- `lint = false` in `kgpu.toml` turns it off, together with kgpu's advice about slow code.

## GPU hours

Kaggle normally allows about 30 GPU hours a week. The amount varies, and linking a Colab Pro or Pro+ subscription to
your Kaggle account can raise it. `kgpu quota` shows your own limit, which is also the one kgpu uses. The quota resets
every Saturday at 00:00 UTC. A 2x T4 session counts once, not twice.

Before each GPU run, kgpu shows what is left. It refuses to start when less than `min_quota_s` remains, and it
reports what each run used. `kgpu try` and `--gpus 0` use no GPU quota. On a [GPU that a competition
lends](competition-gpus.md), Kaggle can count the time faster, and kgpu cannot know the hours.

## Limits

- One machine per run, unless [a competition lends you another](competition-gpus.md): 2x T4 (15 GB each), 4 CPU cores, 30 GB RAM and 20 GB of output space, with Python 3.13 (December
  2026). If a package refuses that version, `kgpu try` finds it for free.
- Kaggle runs at most 2 GPU sessions at once per account. It refuses a third.
- Two experiments of a sweep run at once and share the session's 4 CPU cores and 30 GB RAM, so data loading can slow
  both. All of them share the 20 GB of output space. Each has one T4 (15 GB): a model that needs both GPUs cannot run
  in a sweep.
- CPU sessions use a CPU-only PyTorch build. `kgpu try` catches import errors, wrong paths and missing files. It does
  not catch GPU-specific problems.
- The T4 has no fast bf16. Use fp16 mixed precision (`torch.autocast("cuda", torch.float16)` with a `GradScaler`).
  In our measurements this trained 2.5 to 3.9 times faster than fp32.
