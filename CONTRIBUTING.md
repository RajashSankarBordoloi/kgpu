# Contributing to kgpu

Bug reports, fixes and ideas are welcome. Please open an issue first for anything larger than a small fix, so the
approach can be agreed before you spend time on it.

## Set up

```console
git clone https://github.com/RajashSankarBordoloi/kgpu
cd kgpu
uv run --group dev pytest tests/unit        # creates .venv with kgpu (editable) and the dev tools
```

Add `--group torch` to also run the `kgpu.Checkpointer` tests (they are skipped without PyTorch).

## Checks

CI runs these on Linux and Windows with Python 3.11 to 3.13, and the tests on macOS with 3.11 and 3.13. Run them before
you push:

```console
uv run --group dev ruff check .
uv run --group dev ruff format --check .
uv run --group dev mypy
uv run --group dev pytest tests/unit
```

`KGPU_LIVE=1 uv run --group dev pytest tests/live` talks to the real Kaggle API with your own login. It uses free
CPU sessions only and one private notebook, `kgpu-livetest`, in your account.

## How the code is organised

- `src/kgpu/protocol.py` is the single source of truth for everything the local side and the job on Kaggle share:
  event types, environment variables, file names. Change them there, never as string literals elsewhere.
- `src/kgpu/job/` runs on Kaggle, so it uses only the standard library: `bootstrap.py` is the job, and `usage.py` and
  `started.py` watch the user's programs from inside. The same holds for the modules shipped into every job for
  `import kgpu` (`__init__`, `protocol`, `metrics`, `ckpt`).
- `kaggle_client.py` is the only module that calls Kaggle. `parser.py` defines the commands and their help, `cli.py`
  carries them out, and `runs.py` prepares, submits and downloads runs.
- What people see is in `screens.py` (a run's start and end), `overview.py` (`kgpu runs`) and `dashboard.py` (while a run
  goes on), all in the look of `style.py`. Every screen says what is happening, what it costs, where the results are
  and what to do next.
- The README stays short. Details go to a page in `docs/`.
- User-facing settings are defined once, with their help text, in `config.py`; `kgpu init` generates `kgpu.toml`
  from them.

## Pull requests

- One topic per pull request, with tests for the behaviour it changes.
- Behaviour that depends on Kaggle should be checked on Kaggle, not assumed: say in the pull request what you ran
  and what it cost in GPU time.
- Add a line to the Unreleased section of [CHANGELOG.md](CHANGELOG.md) for anything a user would notice.

By contributing you agree that your contribution is licensed under the Apache License 2.0.
