"""The one-line cause of a failure, from the kinds of log that real runs left."""

from __future__ import annotations

from kgpu import cause


def _log(text: str, stream: str = "stderr") -> str:
    return "\n".join(f"[{stream}] {line}" for line in text.strip("\n").splitlines()) + "\n"


NAME_ERROR = """
Traceback (most recent call last):
  File "/kaggle/working/train.py", line 15, in <module>
    sched = LambdaLR(opt, lambda s: math.cos(s))
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.13/dist-packages/torch/optim/lr_scheduler.py", line 465, in get_lr
    base_lr * lmbda(self.last_epoch)
  File "/kaggle/working/train.py", line 16, in <lambda>
    sched = LambdaLR(opt, lambda s: math.cos(s))
                                    ^^^^
  File "/usr/local/lib/python3.13/dist-packages/torch/x.py", line 1, in f
    raise
NameError: name 'math' is not defined
"""


def test_the_error_and_the_users_own_line() -> None:
    found = cause.find(_log("epoch 1: loss 0.3\n" + NAME_ERROR))
    assert found is not None
    assert found.text == "NameError: name 'math' is not defined"
    assert found.place == "train.py, line 16"
    assert found.code == "sched = LambdaLR(opt, lambda s: math.cos(s))"


def test_torchrun_reports_the_failure_last_but_is_not_the_cause() -> None:
    launcher = """
Traceback (most recent call last):
  File "/usr/local/lib/python3.13/dist-packages/torch/distributed/run.py", line 9, in main
    run(args)
torch.distributed.elastic.multiprocessing.errors.ChildFailedError:
============================================================
train.py FAILED
"""
    found = cause.find(_log(NAME_ERROR + launcher))
    assert found is not None and found.kind == "NameError"


def test_the_last_of_several_errors_in_a_chain_is_the_one_that_ended_the_program() -> None:
    second = (
        "\nDuring handling of the above exception, another exception occurred:\n"
        + """
Traceback (most recent call last):
  File "/kaggle/working/data.py", line 3, in load
    raise RuntimeError("no data")
RuntimeError: no data
"""
    )
    found = cause.find(_log(NAME_ERROR + second))
    assert found is not None and (found.text, found.place) == ("RuntimeError: no data", "data.py, line 3")


def test_kaggles_own_errors_after_the_program_do_not_count() -> None:
    done = '[stdout] KGPU {"v":1,"type":"done","t":1.0,"exit":9}\n'
    assert cause.find("[stdout] hello\n" + done + _log(NAME_ERROR)) is None


def test_an_experiments_own_cause() -> None:
    lines = [f"[lr-1] {line}" for line in NAME_ERROR.replace("working/", "working/experiments/lr-1/").splitlines()]
    log = _log("\n".join(lines), "stdout") + "[stdout] [lr-2] ValueError: not a traceback\n"
    found = cause.find(log, "lr-1")
    assert found is not None and found.place == "train.py, line 16"
    assert cause.find(log, "lr-2") is None


def test_an_error_only_in_library_code_has_no_place() -> None:
    log = 'Traceback (most recent call last):\n  File "/usr/lib/x.py", line 1, in f\n    g()\nOSError: [Errno 28] full'
    found = cause.find(_log(log))
    assert found is not None and (found.text, found.place) == ("OSError: [Errno 28] full", "")


def test_wrong_script_arguments() -> None:
    found = cause.find(_log("usage: train.py [-h]\ntrain.py: error: unrecognized arguments: --epoch 1"))
    assert found is not None and found.text == "Wrong arguments: unrecognized arguments: --epoch 1"


def test_nothing_readable_means_no_cause() -> None:
    assert cause.find("") is None
    assert cause.find(_log("Error rate: 0.3\nValueError was handled")) is None
    assert cause.find(_log("Traceback (most recent call last):\n  File")) is None  # cut off


PIP = """
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed.
ERROR: Package 'lerobot' requires a different Python: 3.13.18 not in '<3.13,>=3.10'
"""
CALL = """
Traceback (most recent call last):
  File "/kaggle/working/choose.py", line 25, in main
    subprocess.run([sys.executable, "-m", "pip"], check=True)
  File "/usr/lib/python3.13/subprocess.py", line 578, in run
    raise CalledProcessError(retcode, process.args)
subprocess.CalledProcessError: Command '['/usr/bin/python3', '-m', 'pip', 'x']' returned non-zero exit status 1.
"""


def test_a_command_that_the_script_started_says_why_it_failed() -> None:
    """The first real project that used kgpu was only told "exit code 1"."""
    found = cause.find(_log(PIP + CALL))
    assert found is not None and found.place == "choose.py, line 25"
    assert found.text == "Command error: Package 'lerobot' requires a different Python: 3.13.18 not in '<3.13,>=3.10'"


def test_a_silent_command_is_named() -> None:
    found = cause.find(_log("epoch 1\n" + CALL))
    assert found is not None and found.text == "Command error: python3 -m pip x (exit status 1)"
    shell = CALL.replace("['/usr/bin/python3', '-m', 'pip', 'x']", "/opt/tool --fast")
    found = cause.find(_log(shell))
    assert found is not None and found.text == "Command error: tool --fast (exit status 1)"


def test_a_launcher_that_failed_is_still_not_the_cause() -> None:
    launcher = CALL.replace("/kaggle/working/choose.py", "/usr/local/lib/python3.13/dist-packages/accelerate/launch.py")
    assert cause.find(_log(launcher)) is None
    found = cause.find(_log(NAME_ERROR + launcher))
    assert found is not None and found.kind == "NameError"
