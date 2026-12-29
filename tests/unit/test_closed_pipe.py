"""`kgpu ... | head`: the reader closes the pipe early. That is no error, on Windows too, where Python reports it as
`OSError: [Errno 22] Invalid argument` instead of BrokenPipeError. Real processes and pipes: a fake would hide it."""

import os
import subprocess
import sys

import pytest

from kgpu.errors import EXIT_CUT_SHORT

PROGRAM = """
import sys
from kgpu import cli

def command(args):
    print("first", flush=True)
    sys.stdin.readline()  # until the reader has closed the pipe
    {body}
    return {code}

cli.cmd_guide = command
sys.exit(cli.main(["guide"]))
"""


def _run(body: str, code: int = 0, *, together: bool = False, unbuffered: bool = False) -> tuple[int, str]:
    """-> (exit code, stderr) of a command whose reader stops after the first line. `together`: 2>&1."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1" if unbuffered else ""}
    with subprocess.Popen(
        [sys.executable, "-c", PROGRAM.format(body=body, code=code)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if together else subprocess.PIPE,
        text=True,
        env=env,
    ) as process:
        assert process.stdin and process.stdout
        assert process.stdout.readline() == "first\n"
        process.stdout.close()
        process.stdin.write("\n")
        process.stdin.close()
        said = process.stderr.read() if process.stderr else ""
        return process.wait(timeout=60), said


@pytest.mark.parametrize("unbuffered", [False, True])
def test_a_reader_that_stops_early_gets_no_error_message(unbuffered: bool) -> None:
    assert _run("[print('x' * 80) for _ in range(20_000)]", unbuffered=unbuffered) == (EXIT_CUT_SHORT, "")


def test_a_command_that_got_to_its_end_keeps_its_exit_code() -> None:
    assert _run("print('more')") == (0, "")
    assert _run("print('more')", code=1) == (1, "")


def test_a_run_that_was_not_sent_is_no_success() -> None:
    code, said = _run("print('packing', flush=True); print('SENT', file=sys.stderr)")
    assert code == EXIT_CUT_SHORT and "SENT" not in said


def test_with_stderr_in_the_same_pipe_too() -> None:
    assert _run("print('note', file=sys.stderr)", together=True)[0] == EXIT_CUT_SHORT
    assert _run("raise cli.KgpuError('no such run')", together=True)[0] == EXIT_CUT_SHORT


def test_output_through_rich_too() -> None:
    """On Linux and macOS, Rich ends the program itself when the reader has gone, with exit code 1."""
    assert _run("from kgpu import style; style.say([[('x' * 80, '')]] * 20_000)") == (EXIT_CUT_SHORT, "")


def test_following_a_run_says_that_it_goes_on_and_not_that_results_were_lost() -> None:
    follow = (
        "\n    try: print('step 1', flush=True)\n    except OSError as e: raise cli._still_there(e, 7, ended=False)"
    )
    code, said = _run(follow)
    assert code == 1 and "goes on on Kaggle" in said and "kgpu attach 7" in said and "results" not in said


@pytest.mark.parametrize("error", ["OSError(22, 'Invalid argument')", "BrokenPipeError(32, 'Broken pipe')"])
def test_the_same_error_from_elsewhere_is_reported(error: str) -> None:
    """The reader is still there, so the error has another cause."""
    program = PROGRAM.format(body=f"raise {error}", code=0)
    done = subprocess.run([sys.executable, "-c", program], input="\n", capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and "unexpected error" in done.stderr
