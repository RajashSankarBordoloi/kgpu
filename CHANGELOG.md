# Changelog

All notable changes to kgpu are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.13.1] - 2027-01-01

### Changed

- The end of a run lists the files in the results folder first, then each folder inside it in one line, with its number of
  files and their size. Hundreds of pictures in one folder used to hide the file with the result.
- "Last values" at the end of a run and "Values" in `kgpu runs 12` say from which step they are: `score 0  (step 13 of 13)`.
  Without it, the value of the last item looked like the result of the run. For the same reason, the table of
  `kgpu runs` now has `last score 0` instead of `score 0`.
- [GPUs that a competition lends](docs/competition-gpus.md#what-was-tested): the first real runs on one worked.
- The docs and `kgpu guide` no longer suggest that everyone has 30 GPU hours a week: `kgpu quota` shows your own limit.

## [0.13.0] - 2026-12-31

### Changed

- If a project has a `.gitignore` and git is not installed, kgpu stops and says so. Only git can tell what the file means,
  and kgpu used to send everything. A new project from `kgpu init` still needs no git.
- kgpu says when a pattern such as `"!data_*"` in `send` leaves nothing out.
- The folders of coding assistants, such as `.claude/` and `.cursor/`, are not sent any more unless `send` names them. They
  often hold private notes. kgpu warns you if your script seems to use a file in one.
- After a free test, "Next" also names `--gpus 0`, which is free, for scripts that need no GPU.
- `kgpu runs` and the end of a free test say "not finished" if the test's time limit ended the script.
- If `send` leaves out a file with a `!` and your script seems to use it, kgpu says that it will not be there on Kaggle. It
  used to advise adding it to `send`, which is wrong for a file that should stay private.

### Fixed

- `.gitignore` was not used, and nothing said so, when the project was not a git repository itself: in a plain folder, in a
  folder inside a repository, and if git could not read the repository. kgpu sent the files that it lists, to a private
  notebook or dataset. Now they stay on your computer, and kgpu warns you if your script seems to need one.
- In a git repository, `send = ["!data*"]` did not leave out a folder such as `data/`.
- `--data model:...` was not found on Kaggle if the name had capital letters, as in the model's web address (`PyTorch`).
  Capital letters no longer matter, and the error names the inputs that are there.
- When a step took longer than expected, "less than 53 s left" stood still for minutes. It now counts down, and then says
  that it is taking longer than expected.
- `kgpu.log(step=1, total_steps=6)` without a value was shown as an empty `metric step=1`. It is now `step 1 of 6`.
- A project that is not a git repository was refused as too big because of a folder that was sent with `--data`.

## [0.12.0] - 2026-12-30

### Added

- `--accelerator NAME` for `kgpu run` and `kgpu sweep` (`accelerator` in `kgpu.toml`): [a GPU that a competition
  lends you](docs/competition-gpus.md), such as an RTX Pro 6000, instead of the two T4s. It needs `--data competition:NAME`.
  Kaggle gives T4s without a word when it does not lend you the GPU: kgpu then stops before your script starts. Not yet
  tested on a lent GPU.
- kgpu says before a run without internet that pip cannot download packages, and names this as the cause if installing them
  fails. pip then gives up at once instead of after more than 3 minutes. [How to send packages
  along](docs/data-and-secrets.md#packages-without-internet).
- `--json` has `gpu_hours` and `session_seconds` as numbers, `free_test`, and for a free test `passed` and `verdict`: in the
  final result, in `kgpu runs --json` and in `kgpu runs 12 --json`. The message that a run was sent has its `number`.
  [What the fields mean](docs/help.md#use-in-scripts).

### Changed

- "Neither GPU has been used" and "One GPU is idle" are right for machines with any number of GPUs, and the advice about
  bf16 is only given on T4s.

### Fixed

- With `--json`, a run that its time limit cut off looked the same as one that finished: the state `COMPLETE` and exit
  code 0. The new field `time_limit_reached` tells them apart. The screens for people always did.

## [0.11.1] - 2026-12-30

### Changed

- The guide for coding agents explains exit code 141 (after `kgpu run ... | head`, the run may have been sent) and how a
  script with several trainings can plan with `KGPU_DEADLINE`. If you saved the guide in a project, save it again:
  `kgpu guide --save FOLDER --replace`.
- The `kgpu.toml` that `kgpu init` writes names the folder of a run's results as it is since 0.7.0 (`outputs/12-train/`),
  and says what `warn_margin_s` and `lint` really do.
- The README's demo shows the screens of 0.11.

## [0.11.0] - 2026-12-30

### Added

- The start of a run shows how long the script really has: with `--time 2h`, kgpu asks it to stop and save after 1 h
  49 min. [How much time a script gets](docs/long-runs.md) also explains `KGPU_DEADLINE`, with which a script can plan.
- kgpu says when Python programs that your script started have failed, with their errors. Until now a run could end with
  "no errors" although all of them had crashed. It is a warning: the exit code does not change.

### Changed

- `kgpu logs` for a run that is still going prints what is there and stops. To follow a run, use `kgpu attach`.
- `--plain` shows the first 20 lines of the values you give to `kgpu.log()`, then a line every 30 seconds, and always the
  last one. A script that logs every step filled the output with dozens of lines a minute. `kgpu logs` has all of them.
- `kgpu runs 12` says why a run could not start, with pip's own reason when installing packages failed.
- A script that starts its own programs and gives each a GPU is no longer said to use one GPU. It runs as before.
- A run that reached its time limit says why it was stopped before the time you gave.
- A script that ends with an exit code of its own, such as `sys.exit(10)` for "not finished, results saved", is no longer
  said to have failed: "ended with exit code 10". [Which codes](docs/help.md#exit-codes-of-your-own). kgpu's own exit
  code stays 1.
- The guide for coding agents and the docs say how much of a free test's 5 minutes the script gets.

### Fixed

- `kgpu attach` and `kgpu run` gave up when Kaggle got too many requests from your account. They now wait and ask again,
  for up to an hour.
- On Windows, `kgpu runs | head` and other commands whose reader stops early ended with "unexpected error". They now end
  quietly, with exit code 141 if kgpu had to stop before it was done. On Linux and macOS that was 0 or 1,
  depending on the command.

## [0.10.0] - 2026-12-27

### Added

- `kgpu runs` says how long a run has been waiting for a machine, and `kgpu runs 12` also what your last runs waited.

### Changed

- `kgpu logs` shows what your program printed and the values it gave to `kgpu.log()`, without the GPU readings that kgpu
  adds every two seconds. With `--json` everything is there, as before.

### Fixed

- `--pull` and `--exclude` given to a run with `--detach` were forgotten: `kgpu attach` downloaded everything. It now
  follows them and says so. What you give to `kgpu attach` itself comes first.
- `kgpu logs` for a run that was still waiting for a machine said nothing for two minutes. It now says so at once.
- Projects too large to go inside the script: the next run of a `--chain`, and a retry after Kaggle gave no GPU, stopped
  at once if you had started a run with changed code in the meantime. They now fetch the code they were sent with.
- "One GPU is idle" also appeared when two programs, one on each GPU, ended at different times. The advice is now only
  given when the second GPU was never used.
- A pattern in `send` that finds only files that git ignores was answered with "matches no file". The message now names
  the files and says how to send them.

## [0.9.1] - 2026-12-24

### Fixed

- When a script printed without a line break, as progress lines with `print(..., end="\r")` do, the next value given to
  `kgpu.log()` or the program's exit code could get lost: a sweep's table stayed empty, and a failed run showed Kaggle's
  own messages. Logs of earlier runs are read correctly now, too.
- In a sweep, redrawn progress lines lost the name of their experiment.

## [0.9.0] - 2026-12-24

### Added

- `send` in `kgpu.toml` says what goes to Kaggle: `send = ["src", "configs"]` for only these, `send = ["!notes"]` for
  everything else. A folder that git ignores goes along when it is named.
- `kgpu files` shows what a run would send, without sending anything.
- The start of a run says how much is sent, from which folders, and that it is private.

### Changed

- pip's output during a run is shown only if the installation fails. The log has all of it.
- "GPU 85% busy" in `kgpu runs 12` counts from the start of your program, not of the installation before it.
- The advice about an idle GPU also fits programs that do not train.
- The script you start is sent even if git ignores it.
- Caches of Python's tools, such as `.pytest_cache`, are no longer among the results.
- `kgpu login` ends with your GPU hours and what to do next.

### Fixed

- When a command that your script started failed, such as pip, kgpu only said "exit code 1". It now shows that command's
  own error and your line of code.

## [0.8.1] - 2026-12-24

### Changed

- The example of `kgpu init` holds back 5,000 training images for validation and shows `val_acc`, `train_loss` and
  `val_loss` while it trains. It uses the test images once, at the end. Before, it showed the test accuracy after every
  epoch, which invites choosing settings by it.

### Fixed

- `kgpu guide` told assistants to repeat a command after a network error, which could start a second run. They now look
  at `kgpu runs` first.
- A value logged without a step, such as a test accuracy at the end, was shown as `step=None`.
- A program that finished by itself in the last seconds before its time limit was reported as stopped by it, and `--chain`
  started one more run. The other way round, an experiment of a sweep that `kgpu.Checkpointer` stopped early counted as
  finished, so `kgpu sweep --rest` left it out.

## [0.8.0] - 2026-12-24

### Added

- The table of a sweep and `kgpu compare` show which settings differ between the experiments: a column for each if all of
  them fit, otherwise the winner's settings below the table. `results.csv` has a column for every one, and `--json` has
  `settings`.

### Changed

- Why experiments failed now stands below the table, each reason once.
- The example of `kgpu init` no longer prints the loading bars of the `datasets` library. They lasted a second and drew
  attention away from the training.

## [0.7.0] - 2026-12-24

kgpu does the same work as before, and is much easier to read and to type.

### Added

- Runs have numbers: 1, 2, 3 in each project. Every command takes them, as in `kgpu logs 12`. Earlier runs get numbers
  too, and the long ids still work.
- `kgpu runs` shows when each run started, its script and settings, its result or the kind of error, its time and its
  GPU hours. Runs that ended since you last looked are brought up to date.
- `kgpu try train.py` tests a script for free, without a GPU. It replaces `kgpu run --smoke`, which still works.
- Your script's arguments no longer need `--`: `kgpu run train.py --epochs 5 --time 2h` gives `--epochs 5` to the script
  and takes `--time 2h`. If an option looks like a mistyped one of kgpu's and your code does not have it, kgpu asks
  instead of passing it on. If both have an option of the same name, kgpu takes it and says so; after `--` it goes to
  the script, as before.
- A mistake on the command line gets a way out: the nearest command or option, kgpu's name for a command that other
  tools call `list` or `cancel`, or the script you probably meant.
- `kgpu pull 12 "*.pt"` downloads only some files, and `kgpu stop 12 13` stops several runs.
- Times can be written as `30min`, `2 hours`, `1.5h` or `1:30:00`.
- `kgpu runs 12` shows one run: the command as you typed it, the error and the line of your code it came from, how busy
  the GPUs were, which files changed since the run before, and for a sweep its table and why experiments failed.

### Changed

- Results are downloaded to `outputs/12-train/` (number and script) instead of `outputs/<run id>/`. The log and kgpu's
  own files are in its `_kgpu/` folder. Folders you already have stay as they are.
- Messages name runs by number. With `--json`, `run` is still the long id, and `number` is new.
- Python's `__pycache__` folders are no longer downloaded.
- New screens. A run starts with what runs where and the most it can cost. The live view shows how far it is, the GPU
  time used, each GPU and your metrics. The end says how it went, what it cost, where the results are and what to do
  next; a failure ends with its error and the line of your code. Advice such as "One GPU is idle" stays at the end.
- `kgpu` and `kgpu --help` show the commands in groups, the everyday ones first. Rare options are listed apart.
- `--time 90` is refused: kgpu took it for 90 seconds. Write `90m` or `90s`.
- `kgpu quota` and `kgpu doctor` answer in plain sentences.
- The README is a sixth of its length, with a new demo. The details are on their own pages in `docs/`.
- `kgpu status` is now `kgpu runs 12`. The old name still works.
- Options must be written in full: `--t 5` is no longer taken for `--time 5`.
- The live view has one bar: how far the run is. GPU use is in words, because a full bar looked like a finished run,
  and the small charts are quiet and stand behind the numbers.
- Two-GPU runs no longer begin with torchrun's boxed notice about `OMP_NUM_THREADS`. The value is the same as before.
- What your program writes to stderr (progress bars, warnings) is no longer red.
- Power, clocks and temperature left the live view. `kgpu runs 12` shows the highest temperature.
- Plain output (`--plain`, pipes) ends with the same text instead of `key: value` lines. Scripts should use `--json`,
  whose fields stay and which now has `error` and `error_at`.

### Removed

- `kgpu run --parallel`. `kgpu sweep` runs experiments side by side for half the GPU hours. If each one needs both
  GPUs, start them one by one with `kgpu run --detach`.

### Fixed

- `kgpu compare 12` printed nothing when the run had not reported anything yet.
- A few digits, as in `kgpu stop 2`, could match the start of a run id. They now always mean a run's number.
- Two kgpu commands on the same run at the same time, such as `kgpu runs` while another window follows it, could undo
  each other's changes to its record or damage its saved log.
- A lost connection no longer ends `kgpu run` and `kgpu attach`: they wait up to an hour for it to come back, and say so.
  If kgpu has to give up, it says how to go on with this run. Before, it said "run the command again", which would have
  started a second run and used the GPU hours twice.
- A download that breaks off begins again by itself. A full disk is named, before the download if possible. Files appear
  under their name only when they are whole, and big checkpoints no longer have to fit into memory.
- A run is no longer started when kgpu cannot note it down, for example on a full disk.
- kgpu ignores and keeps what a newer version adds to a run's record, instead of failing in the whole project.
- The log among the results had an extra line for every redraw of a progress bar.

## [0.6.0] - 2026-12-23

### Added

- `kgpu sweep` runs any number of experiments from 2 to 100, not only two. Each T4 starts the next one as soon as it is
  free, and a failed one does not stop the others. None is started when less time is left than the shortest one took.
- While a sweep runs, kgpu shows which experiments run on which GPU, how far they are, their newest `kgpu.log()` values,
  and how many are done, failed or waiting. With `total_steps`, each gets its own finish time.
- A sweep ends with a table of its results, also saved as `results.csv`. A `[result]` table in `sweep.toml` says which
  value ranks it; with a pattern, kgpu also reads values that a script only prints. `kgpu compare` shows the table again,
  or puts several runs into one.
- `kgpu sweep --rest` runs what is left of the newest sweep: experiments that failed, were stopped, never ran or were
  added. All sessions share one table. It refuses if the code, arguments or data changed;
  `--allow-changes` accepts changed files, for example a fixed bug.
- `kgpu guide` prints a guide for AI coding assistants, in the Agent Skills format; `--save` puts it where they look.
- `kgpu attach` ends a sweep with its results table, too.

### Changed

- When a sweep's experiment ends, the project files it did not change are removed from its output folder.
- Experiment names must differ in more than upper and lower case: they are folder names.

### Fixed

- A sweep that Kaggle starts without its GPUs is still followed after it queued itself again.
- Values logged with `kgpu.log()` in a sweep are shown like in a normal run, not as raw JSON.
- The last experiment of a sweep running alone no longer causes the warning that one GPU is idle.

## [0.5.0] - 2026-12-23

### Added

- `kgpu run` and `kgpu sweep` warn when your script seems to use files that git ignores. kgpu does not send those, so the
  run would stop on Kaggle with "No such file". The warning names the files and says how to send them.
- When a run fails on an error that is common on Kaggle, kgpu says how to fix it. The first ones are LoRA with Kaggle's
  outdated `torchao`, TRL's bf16, and fp16 training of a model that was loaded in bf16 or fp16.
- While a PyTorch program trains on a GPU, kgpu warns when it really trains in bf16 (slow on a T4), and when it spends
  most of its time waiting for data while the GPU is mostly idle. To know this, kgpu counts inside your program which
  number formats it uses and how long it waits for its `DataLoader`. `lint = false` turns this off.
- `kgpu.log(step=..., total_steps=...)` makes kgpu show about how long the training still needs, and warn when the time
  limit will stop it first.
- When exactly the same run finished before, kgpu says how long it took. It also shows the GPU quota left this week, and
  the live view shows the run's time limit.

### Fixed

- `kgpu.log()` no longer stops the training when `step` is a tensor or a NumPy number.
- kgpu no longer prints Python's `SyntaxWarning`s about your code, such as `invalid escape sequence`, before a run.
- The live view's clock is right when you attach to a run later.
- A git repository inside your project (a clone or a submodule) is now sent. It was left out without a message.
- Checking a large project before a run is much faster.
- `gpu_quota_used` is now the run's own GPU time. Before, it also counted other runs of your account that ran at the same
  time. Runs started with `--parallel` now each show theirs too.
- `kgpu run --smoke` no longer reports a script with `bf16=True` as broken: that error only appears on a CPU session.

## [0.4.3] - 2026-12-22

### Fixed

- A run cancelled while it was still queued (for example on kaggle.com) no longer crashes `kgpu run`, `attach`, `status`
  and `logs` with "unexpected error: JSONDecodeError". They report that the run was cancelled, and `logs` says that it
  has no log.
- A run that never started no longer shows GPU time used by other runs.
- An unreadable reply to a log request is asked for again, like other connection problems.

## [0.4.2] - 2026-12-22

### Added

- `kgpu run --launch python|torchrun` chooses how the program is started, for when the automatic choice is wrong.

### Fixed

- How a program is started now depends on the code the script itself runs. Before, any file in the project counted, even
  a comment, so a single-GPU script next to a DistributedDataParallel one was started twice on the same GPU.
- `SFTTrainer`, the other TRL trainers and your own `Trainer` subclasses are now recognized and use both GPUs.
- Scripts that would fail or run twice under `torchrun` now start with plain `python`: a Trainer with
  `device_map="auto"`, `torch.multiprocessing.spawn`, MPI (`mpi4py`), and the old `--local_rank` launcher.
- Warnings about slow code cover only the script and the project files it imports, once per kind of problem.
- A single file over 20 MB no longer stops a run. The project limit is still 200 MB, and its error now names the largest
  files.

## [0.4.1] - 2026-12-22

### Fixed

- `kgpu sweep` now gives the same warnings about code that is slow on a T4 as `kgpu run` does (bf16, `nn.DataParallel`,
  missing mixed precision). Before, a sweep started without them.

### Documentation

- README: a complete nanoGPT walkthrough, from `git clone` to generated text, with measured results.

## [0.4.0] - 2026-12-21

### Added

- `kgpu sweep sweep.toml`: two experiments of one script side by side in one Kaggle 2x T4 session (one quota charge,
  one queue). Each experiment gets its own project copy, its own T4 and its own output folder; output lines are marked
  with the experiment name; the sweep exits 0 only when both experiments do. The live view shows plain labelled lines
  (no per-experiment GPU panel yet).
- The GPU guard requires both GPUs for a sweep, as it does for torchrun runs.

## [0.3.0] - 2026-12-21

### Added

- GPU guard: when Kaggle starts a GPU run on a session without the GPUs it needs (users reported sessions with
  no GPU attached in December 2026), the run stops within seconds, before anything is unpacked, installed or run,
  instead of running on CPU until the time limit. The job then queues a copy of itself, so this works attached,
  detached and with the computer off. A run on both GPUs (torchrun) needs 2; any other GPU run needs 1, and gets a
  warning when it has only 1 of the session's 2.
- Setting `gpu_retries` (default 2, at most 5; `0` stops and reports): how many times a run queues itself again.
  Runs without internet in the job and `--parallel` runs stop and report instead. When every attempt gets no
  GPU, kgpu exits with code 5.
- `kgpu status`, `attach` and `clean` follow a run that queued itself again, like a chain's next run; `status`
  shows the attempt (`gpu_attempt: 2 of 3`). `kgpu stop` says when the run it cancelled had already queued itself
  again, and how to cancel that one too.

## [0.2.5] - 2026-12-20

### Fixed

- `kgpu clean` no longer refuses with "A run of this project is still active" after a detached run has ended:
  it asks Kaggle about each run it has recorded as active instead of trusting the record. It also follows a
  chain to its newest run, so it no longer deletes a notebook whose chain is still going on.

## [0.2.4] - 2026-12-20

### Changed

- While a run waits for a Kaggle machine, the live view shows one line with a running clock
  (`waiting for a Kaggle machine: queued 0:12:34`) instead of a new line every two minutes. The line turns into
  the run's status when the job starts. Plain and JSON output keep one line per notice.

## [0.2.3] - 2026-12-20

### Fixed

- `kgpu stop` on a run still waiting in Kaggle's queue no longer fails with "Kaggle refused the request (HTTP 400)"
  after two minutes. Kaggle can cancel a run only once it has started, so kgpu now says so, waits for the start
  (queue time uses no quota) and cancels it right away. Ctrl-C stops waiting and leaves the run queued.

## [0.2.2] - 2026-12-19

### Fixed

- Progress bars (tqdm, the Hugging Face Trainer) no longer fill the screen: kgpu shows a program's output as a
  terminal would, with each bar's last state only. Bars redrawn in place, nested bars and colour codes no longer
  turn into walls of text, and the live view applies the program's colours instead of passing raw codes to the
  terminal. `--json` and the saved log keep the output as the program wrote it.

## [0.2.1] - 2026-12-19

### Fixed

- The live view's metrics no longer vanish when a run ends: the panel closes, and a line with every metric's last
  value stays on screen (`last metrics (step 390): loss 0.1392, accuracy 0.942`).

## [0.2.0] - 2026-12-19

### Added

- Projects that list their dependencies in `pyproject.toml` (uv, Poetry 2, Hatch, PDM) work as they are: the job
  installs `[project].dependencies` with pip, after `requirements.txt` if there is one. The project itself is not
  built, so layouts that cannot be built, such as `uv init --app` with several top-level folders, work too.
- A src layout (`src/<package>/`) is importable in the job: `src/` goes on the import path.
- `kgpu run` says what the job will install, and warns when `pyproject.toml`'s dependencies are dynamic (only the
  build backend knows them).
- `kgpu run -m pkg.train` runs a module, as `python -m` does (with `torchrun --module` on both GPUs). The module
  is found in the project folder or, for a src layout, in `src/`; `kgpu runs` lists it as `-m pkg.train`.

### Fixed

- The live view no longer ends `kgpu run` when a metric is infinite or NaN. Mixed-precision training logs
  `grad_norm=inf` while its loss scaler settles (the Hugging Face example does this at step 25); the metric's
  chart now leaves a gap. If drawing the live view ever fails again, it falls back to a status line and the run
  is still followed to the end and its outputs downloaded.
- `--json` output is valid JSON for infinite and NaN metrics: they are written as `null`.
- `kgpu run`, `kgpu shell` and `kgpu init` refuse the home folder and the top of a drive, before logging in.
  Run from the home folder, 0.1.x read every file under it (it looked stuck at "checking Kaggle login") and would
  have uploaded a small one. The search for the project folder also stops below the home folder, so a dotfiles
  repository or a stray `kgpu.toml` there no longer turns it into the project.
- Packing a folder without git stops as soon as its files pass the 200 MB limit, instead of listing all of them.
- Program output with non-ASCII characters (progress bars, accents, CJK, emoji) shows correctly while a run is
  followed and in its saved log; 0.1.x decoded Kaggle's live log stream as Latin-1. `kgpu logs` was not affected.
- A script outside the project folder now gets a hint, like every other error. `kgpu doctor` no longer claims that
  kgpu switches to plain characters for a non-UTF-8 terminal; it says that such symbols print as `?` and how to
  avoid it.

### Changed

- `kgpu init my-project` creates the folder when it does not exist.
- `kgpu run` and `kgpu shell` show the project folder before they start.
- `kgpu doctor` says whether runs will show the live view or plain lines.
- README: a section on using kgpu in an existing project (layouts, dependencies, working folder, outputs), the
  order of steps for Kaggle Secrets, and links that also work on PyPI.

## [0.1.1] - 2026-12-19

### Fixed

- `--secret` now reads attached Kaggle Secrets. Kaggle points its secrets client at a host that refuses every
  request, so 0.1.0 reported attached secrets as missing; kgpu now retries with the client's own default host
  ([#1](https://github.com/RajashSankarBordoloi/kgpu/pull/1)).
- A secret that is not found is reported with Kaggle's answer, instead of only its name.

## [0.1.0] - 2026-12-19

First release.

### Added

- `kgpu run`: packs the project, runs it on a Kaggle 2x T4 GPU session (or a free CPU session with `--gpus 0`),
  streams output with a live GPU dashboard and your `kgpu.log()` metrics, and downloads the outputs. The launch
  mode is chosen from the code: torchrun on both GPUs for DistributedDataParallel, the Hugging Face Trainer and
  Accelerate; python for Lightning and everything else; IPython for notebooks.
- Runs past Kaggle's 12-hour limit with `--chain`, resuming from `kgpu.Checkpointer` checkpoints; the job starts
  the next run itself.
- `--data` for local folders (uploaded once as private datasets), Kaggle datasets, competitions and models.
- `--smoke` checks a script on a free CPU session before it spends GPU time.
- `--parallel` runs variants side by side, waiting for a free GPU session when needed.
- `--pull` / `--exclude` choose which outputs to download; `--secret` passes Kaggle Secrets.
- Live diagnoses: an idle second GPU, input-bound training, full GPU memory, the T4 power cap; warnings before a
  GPU run about bf16, `nn.DataParallel` and missing mixed precision.
- Quota checks before each GPU run and the GPU time each run used; a run waiting for a Kaggle machine is
  followed through the queue (queue time uses no quota).
- `kgpu shell`: an interactive terminal on a Kaggle machine, with file transfer.
- `kgpu init`: a commented `kgpu.toml` and a fast, checkpointing training template.
- `kgpu attach`, `status`, `logs`, `pull`, `stop`, `runs`, `quota`, `doctor`, `login`, `clean`.
- `--json` and `--plain` output for scripts and logs.

[Unreleased]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.13.1...HEAD
[0.13.1]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.2.5...v0.3.0
[0.2.5]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/RajashSankarBordoloi/kgpu/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/RajashSankarBordoloi/kgpu/releases/tag/v0.1.0
