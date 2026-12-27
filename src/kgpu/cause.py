"""Why a program failed, in one line, from its saved log: the error of its last Python traceback and the line of the
user's own code that led to it. It only repeats what the log says; without a readable traceback there is no cause."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from kgpu.events import read_line
from kgpu.protocol import EventType, JobPaths

BEGIN = "Traceback (most recent call last):"
# torchrun reports a failed process with a traceback of its own, after the program's: that is not the cause.
LAUNCHERS = ("ChildFailedError", "ProcessRaisedException", "ProcessExitedException", "CalledProcessError")
# The last of them is also what the user's own subprocess.run(..., check=True) raises. The command says why.
COMMAND = "CalledProcessError"
_SAID = re.compile(r"\s*(?:\S+: )?(?:ERROR|Error|error|fatal)(?: \S+)?: (.+)")
_EMPTY = (  # say nothing
    "pip's dependency resolver", "subprocess-exited-with-error", "metadata-generation-failed", "failed-wheel-build",
)  # fmt: skip
ABOVE = " (see the log above)"  # in the job's own message when installing packages failed
_RUN = re.compile(r"Command (.+) (?:returned non-zero exit status|died with) (.+?)\.?$")
_NEAR = 40  # lines before the traceback in which the command's own error is looked for
_STREAM = re.compile(r"\[(?:stdout|stderr)\] ")
_LABEL = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_-]{0,31})\] ")
_FRAME = re.compile(r'\s+File "([^"]+)", line (\d+)')
_ERROR = re.compile(r"(?:[A-Za-z_]\w*\.)*([A-Z]\w*)(?:: (.*))?$")
_USAGE = re.compile(r"\S+: error: (.+)$")  # argparse
_EXPERIMENT = re.compile(r"^experiments/[^/]+/")  # each experiment of a sweep runs in its own copy of the project
_MARKS = re.compile(r"[\s~^]+$")


@dataclass
class Cause:
    kind: str  # NameError
    message: str = ""
    file: str = ""  # in the project; empty when the traceback has no line of the user's own files
    line: int = 0
    code: str = ""

    @property
    def text(self) -> str:
        return f"{self.kind}: {self.message}" if self.message else self.kind

    @property
    def place(self) -> str:
        return f"{self.file}, line {self.line}" if self.file else ""


@dataclass
class _Open:
    """A traceback that is being read. Two processes of one run can print at the same time."""

    frames: list[Cause] = field(default_factory=list)
    own: bool = False  # the newest frame is in the user's files: the next line is its code


def find(log: str, experiment: str | None = None) -> Cause | None:
    """The cause in a run's whole log, or in the lines of one of a sweep's experiments."""
    lines = list(program_lines(log, experiment))
    best: Cause | None = None
    command: Cause | None = None  # the user's code started another program, and that one failed
    reading: _Open | None = None
    began = 0
    for number, line in enumerate(lines):
        if line.strip() == BEGIN:
            reading, began = _Open(), number
        elif reading is None or not line.strip():
            continue
        elif frame := _FRAME.match(line):
            path = frame[1]
            reading.own = path.startswith(JobPaths.WORK_DIR + "/") and "/site-packages/" not in path
            if reading.own:
                file = _EXPERIMENT.sub("", path[len(JobPaths.WORK_DIR) + 1 :])
                reading.frames.append(Cause("", file=file, line=int(frame[2])))
        elif line[0].isspace():
            if reading.own and not _MARKS.match(line):
                reading.frames[-1].code = line.strip()
            reading.own = False
        else:
            if (error := _ERROR.match(line)) and error[1] not in LAUNCHERS:
                last = reading.frames[-1] if reading.frames else Cause("")
                best = Cause(error[1], (error[2] or "").strip(), last.file, last.line, last.code)
            elif error and error[1] == COMMAND and reading.frames:
                last = reading.frames[-1]
                why = _why_a_command_failed(lines[max(0, began - _NEAR) : began], error[2] or "")
                command = Cause("Command error", why, last.file, last.line, last.code)
            reading = None
    if best is None and command is not None:
        return command
    if best is None:
        usage = [m for line in lines[-20:] if (m := _USAGE.match(line))]
        return Cause("Wrong arguments", usage[-1][1]) if usage else None
    return best


def of_start(message: str, log: str) -> str:
    """Why the program never started, from the job's message. Where that only points to the log, with pip's reason."""
    message = message.removeprefix("RuntimeError: ")
    if ABOVE not in message:
        return message
    reason = _last_said(list(program_lines(log)))
    return message.replace(ABOVE, f": {reason}" if reason else "")


def _last_said(lines: list[str]) -> str:
    for line in reversed(lines):
        said = _SAID.match(line)
        if said and not said[1].startswith(_EMPTY):
            return said[1].strip()
    return ""


def _why_a_command_failed(before: list[str], message: str) -> str:
    """What the command itself reported last, or else which command it was."""
    if said := _last_said(before):
        return said
    run = _RUN.search(message)
    if run is None:
        return message.strip()
    given = run[1].strip("'")  # "python x.py", or a list as Python writes it
    words = re.findall(r"'([^']*)'", given) or given.split()
    words[0] = words[0].rsplit("/", 1)[-1]
    return f"{' '.join(words)[:120]} (exit status {run[2]})"


def program_lines(log: str, experiment: str | None = None) -> Iterable[str]:
    for text in _without_stream(log):
        printed, event = read_line(text)
        if printed or event is None:
            if experiment is None:
                yield printed
            elif (label := _LABEL.match(printed)) and label[1] == experiment:
                yield printed[label.end() :]
        if event is not None and event.type == EventType.DONE:
            return  # what follows is Kaggle's own work on the ended session


def _without_stream(log: str) -> Iterator[str]:
    for raw in log.split("\n"):  # not at carriage returns: those only redraw a progress bar
        stream = _STREAM.match(raw)
        yield raw[stream.end() :] if stream else raw
