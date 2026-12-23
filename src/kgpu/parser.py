"""The command line: which commands and options there are, how help explains them, and what is said about a mistake."""

from __future__ import annotations

import argparse
import difflib
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from kgpu import __version__
from kgpu.style import QUIET, Line, complain, say

RUN_HELP = "the run's number, see `kgpu runs`"
GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("Train", (
        ("try", "test a script for free, without a GPU (a few minutes)"),
        ("run", "train on Kaggle's GPUs and bring the results back"),
        ("sweep", "many experiments in one session, one on each GPU"),
        ("attach", "watch a run again and fetch its results"),
        ("stop", "cancel a run"),
    )),
    ("Results", (
        ("runs", "everything you ran, or one run in detail"),
        ("compare", "results of a sweep or of several runs side by side"),
        ("logs", "everything a run printed"),
        ("pull", "download a run's results again"),
    )),
    ("Setup", (
        ("login", "connect your Kaggle account, once"),
        ("quota", "GPU hours left this week"),
        ("doctor", "check the login and the terminal"),
        ("init", "start a project with a fast example script"),
        ("guide", "teach your AI coding assistant to use kgpu"),
    )),
    ("More", (
        ("shell", "a terminal on a Kaggle machine"),
        ("clean", "delete what kgpu made in your Kaggle account"),
    )),
)  # fmt: skip
ABOUT = {name: text for _, commands in GROUPS for name, text in commands}
SCRIPTS = (".py", ".ipynb")
WITH_SCRIPT = ("run", "try")  # these start the user's script, so they take its arguments after --

TITLE = "Train on Kaggle's free GPUs from your terminal."
FIRST_STEPS = (
    ("kgpu login", "once, to connect your Kaggle account"),
    ("kgpu try train.py", "test your script for free, without a GPU"),
    ("kgpu run train.py", "train on the GPUs"),
    ("kgpu runs", "what you ran, the results, the cost"),
)
RUN_EXAMPLES = """examples:
  kgpu run train.py -- --epochs 5     what follows -- goes to your script
  kgpu run train.py --time 2h         use at most 2 GPU hours
  kgpu run train.py --data ./data     upload a folder once; the job finds it at $KGPU_DATA
  kgpu run train.py --detach          start it and return; kgpu attach watches it later
  kgpu run train.py --chain 3         longer than 12 h: each run goes on from the last checkpoint"""
SWEEP_EXAMPLES = """The experiments are listed in sweep.toml (see the README). examples:
  kgpu sweep --time 2h                use at most 2 GPU hours, however many experiments
  kgpu sweep --rest                   run only those that have no result yet"""


class Parser(argparse.ArgumentParser):
    """Short errors with a way out, instead of the whole usage. Options are never guessed from their first letters:
    `--t 5` may well be meant for the script."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **{"allow_abbrev": False, **kwargs})  # type: ignore[arg-type]

    def error(self, message: str) -> NoReturn:
        fail(message, f"`{self.prog} --help` explains it.")


def fail(message: str, *more: str) -> NoReturn:
    complain(message, *more)
    raise SystemExit(2)


def start() -> list[Line]:
    lines: list[Line] = [[(TITLE, "")], []]
    lines += [[(f"  {command:<20}", "bold"), (f"  {text}", QUIET)] for command, text in FIRST_STEPS]
    lines.append([])
    lines += [[(f"{title:<9} ", QUIET), ("  ".join(name for name, _ in names), "")] for title, names in GROUPS]
    return [*lines, [], [("kgpu --help explains them; kgpu run --help explains one of them.", QUIET)]]


def overview() -> list[Line]:
    lines: list[Line] = [[(TITLE, "")], []]
    for title, commands in GROUPS:
        lines += [[(title, QUIET)], *([(f"  kgpu {name:<9}", "bold"), (f" {text}", "")] for name, text in commands), []]
    return [*lines, [("kgpu run --help explains one command. kgpu --version prints the version.", QUIET)]]


def build() -> Parser:
    p = Parser(prog="kgpu", add_help=False)
    sub = p.add_subparsers(dest="command", parser_class=Parser)

    def add(name: str, usage: str = "", about: str = "", examples: str | None = None) -> Parser:
        sp = sub.add_parser(
            name, usage=f"kgpu {name}{usage and ' ' + usage} [options]", description=about or _sentence(ABOUT[name]),
            epilog=examples, formatter_class=argparse.RawDescriptionHelpFormatter,
        )  # fmt: skip
        sp._positionals.title = "arguments"
        return sp

    sp = add("login")
    sp.add_argument("--no-browser", action="store_true", help="print the sign-in address instead of opening a browser")
    sp = add("guide", about="Print a guide that teaches AI coding assistants to use kgpu well.")
    sp.add_argument("--save", metavar="FOLDER", help="write it to FOLDER/kgpu/SKILL.md, e.g. .agents/skills")
    sp.add_argument("--replace", action="store_true", help="with --save: write over a different version")
    add("doctor")
    add("quota")

    sp = add("run", "SCRIPT", "Train on Kaggle's GPUs and bring the results back.", RUN_EXAMPLES)
    _script(sp)
    _limits(sp, "stop after this long, e.g. 2h or 45m: the most GPU time it can use (default 12h, Kaggle's maximum)")
    _data(sp)
    _results(sp)
    more = sp.add_argument_group("less common")
    more.add_argument("--gpus", type=int, choices=(0, 1, 2), help="0: no GPU, free. 1 or 2 (default: automatic)")
    more.add_argument("--launch", choices=("python", "torchrun"),
                      help="one process, or one per GPU, instead of the automatic choice")  # fmt: skip
    more.add_argument("--chain", type=int, default=1, metavar="N",
                      help="up to N runs in a row: one that reaches its time limit starts the next, which goes on from "
                      "the last kgpu.Checkpointer checkpoint")  # fmt: skip
    _job(more)
    sp.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)  # `kgpu try` since 0.7.0
    sp.add_argument("--parallel", action="append", nargs="?", help=argparse.SUPPRESS)  # gone since 0.7.0

    sp = add(
        "try", "SCRIPT", "Test a script on Kaggle for free, without a GPU: finds import errors, missing files and "
        "wrong paths\nbefore a run costs GPU time. KGPU_SMOKE=1 is set, so that your code can shorten its work.",
    )  # fmt: skip
    _script(sp)
    sp.add_argument("--time", help="stop after this long (default 5m)")
    _data(sp)
    _results(sp)
    _job(sp.add_argument_group("less common"))
    # The same command with `run` instead of `try` is the real run, so its options are taken here, too (cmd_try).
    sp.add_argument("--gpus", type=int, choices=(0, 1, 2), help=argparse.SUPPRESS)
    sp.add_argument("--launch", choices=("python", "torchrun"), help=argparse.SUPPRESS)
    sp.add_argument("--chain", type=int, default=1, help=argparse.SUPPRESS)
    sp.add_argument("--detach", action="store_true", help=argparse.SUPPRESS)

    sp = add(
        "sweep", "[FILE]", "Many experiments of one script in one session, one on each GPU at a time.", SWEEP_EXAMPLES
    )
    sp.add_argument("path", nargs="?", default="sweep.toml", metavar="FILE", help="the list (default: sweep.toml)")
    _limits(sp, "stop after this long, e.g. 2h: the most GPU time all of them can use together (default 12h)")
    sp.add_argument("--rest", action="store_true",
                    help="go on with the newest sweep: only experiments that failed, were stopped, never ran or are "
                    "new")  # fmt: skip
    _data(sp)
    _results(sp)
    more = sp.add_argument_group("less common")
    more.add_argument("--allow-changes", action="store_true",
                      help="with --rest: although project files changed since, e.g. a fixed bug")  # fmt: skip
    more.add_argument("--gpus", type=int, choices=(0, 2), help="0: no GPU, free. 2: one GPU each (default)")
    _job(more)

    sp = add("compare", "[RUN ...]")
    sp.add_argument("runs", nargs="*", metavar="RUN", help="run numbers (default: this project's newest sweep)")
    sp.add_argument("--file", default="sweep.toml", help="where [result] says what to rank by (default: sweep.toml)")
    for name in ("attach", "logs", "pull", "stop", "status"):
        sp = add(name, "[RUN]", "Now called kgpu runs 12." if name == "status" else "")
        sp.add_argument("run", nargs="?", metavar="RUN", help=f"{RUN_HELP} (default: the newest)")
        if name in ("attach", "pull"):
            _results(sp)
        if name == "stop":
            sp.add_argument("--yes", action="store_true", help="do not ask")
    sp = add("runs", "[RUN]", "All runs of this project with result and cost, or one run in detail: kgpu runs 12.")
    sp.add_argument("run", nargs="?", metavar="RUN", help=RUN_HELP)
    sp.add_argument("--all", action="store_true", help="every run, not only the newest ones")
    sp = add("shell", about="A terminal on a Kaggle machine. It uses GPU time while it is open.")
    sp.add_argument("--gpus", type=int, choices=(0, 2), default=2, help="0: no GPU, free. 2: both GPUs (default)")
    sp = add("init", "[FOLDER]", "Start a project: a fast example train.py and a kgpu.toml that explains the settings.")
    sp.add_argument("folder", nargs="?", default=".", metavar="FOLDER", help="default: this folder")
    sp = add("clean", about="Delete this project's notebook and uploaded data from your Kaggle account. It asks first.")
    sp.add_argument("--all", action="store_true", help="of every project: all that kgpu made in the account")
    sp.add_argument("--yes", action="store_true", help="do not ask")
    for command in _subparsers(p).values():
        output = command.add_argument_group("output")
        output.add_argument("--json", action="store_true", help="for programs: one JSON object per line")
        output.add_argument("--plain", action="store_true", help="plain lines instead of the live view")
        output.add_argument("--debug", action="store_true", help="show network calls and full error details")
    return p


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:] + "."


def _script(sp: argparse.ArgumentParser) -> None:
    sp.usage = f"{sp.prog} SCRIPT [options] [-- the script's own arguments]"
    sp.add_argument("path", nargs="?", metavar="SCRIPT", help="a .py file or notebook of this project")
    sp.add_argument("-m", "--module", metavar="MODULE", help="a module instead, as in python -m pkg.train")


def _limits(sp: argparse.ArgumentParser, time_help: str) -> None:
    sp.add_argument("--time", help=time_help)
    sp.add_argument("--detach", action="store_true", help="start it and return at once")


def _data(sp: argparse.ArgumentParser) -> None:
    sp.add_argument(
        "--data", action="append", metavar="INPUT",
        help="a local folder (uploaded once, privately), owner/dataset, competition:NAME or model:OWNER/MODEL/"
        "FRAMEWORK/VARIATION. The job finds it at $KGPU_DATA (repeatable; all of them: $KGPU_INPUTS, as JSON)",
    )  # fmt: skip


def _results(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--pull", action="append", metavar="FILES", help='download only these, e.g. "*.pt,metrics.csv"')
    sp.add_argument("--exclude", action="append", metavar="FILES", help="do not download these")


def _job(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--secret", action="append", metavar="NAME",
        help="pass a Kaggle Secret to the program as an environment variable (repeatable; attach it to the notebook "
        "once on kaggle.com: Edit, Add-ons > Secrets)",
    )  # fmt: skip
    group.add_argument("--no-internet", action="store_true", help="no internet access in the job")


def parse(argv: Sequence[str]) -> argparse.Namespace:
    """Everything after the first "--" belongs to the user's script, untouched; kgpu reads only what comes before."""
    argv = list(argv)
    if not argv:
        say(start())
        raise SystemExit(0)
    if argv[0] == "help":
        argv = [*argv[1:2], "--help"]
    if argv[0] in ("-h", "--help"):
        say(overview())
        raise SystemExit(0)
    if argv[0] == "--version":
        print(f"kgpu {__version__}")
        raise SystemExit(0)
    typed = quoted(["kgpu", *argv])
    script_args: list[str] = []
    dashes = "--" in argv
    if dashes:
        cut = argv.index("--")
        argv, script_args = argv[:cut], argv[cut + 1 :]
    parser = build()
    _check_command(argv, script_args, _subparsers(parser))
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        _unknown(args, argv, unknown, script_args, _subparsers(parser)[args.command])
    if script_args and args.command not in WITH_SCRIPT:
        fail("arguments after -- are only for `kgpu run` and `kgpu try`.")
    if args.command in WITH_SCRIPT and bool(args.path) == bool(args.module):
        name = args.command
        fail("a script or -m MODULE, not both." if args.path else f"which script? For example: kgpu {name} train.py")
    args.script_args, args.typed = script_args, typed
    return args


def quoted(words: Sequence[str]) -> str:
    return " ".join(f'"{w}"' if not w or any(c.isspace() for c in w) else w for w in words)


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return dict(action.choices)


def _check_command(argv: Sequence[str], script_args: list[str], known: dict[str, argparse.ArgumentParser]) -> None:
    name = argv[0] if argv else ""
    if name in known:
        return
    if name.startswith("-") or not name:
        fail("the command comes first, for example: kgpu run train.py", "`kgpu` shows the commands.")
    if Path(name).suffix in SCRIPTS:
        ours = [o for action in known["run"]._actions for o in action.option_strings]
        rest = list(argv[1:])
        if rest and rest[0].split("=", 1)[0] not in ours:  # they are the script's own
            rest = ["--", *rest, *script_args]
        elif script_args:
            rest += ["--", *script_args]
        fail(f"{name} needs a command before it. Did you mean this?", f"  {quoted(['kgpu', 'run', name, *rest])}")
    near = difflib.get_close_matches(name, list(ABOUT), n=1, cutoff=0.6)
    fail(f'there is no command "{name}".' + (f" Did you mean `kgpu {near[0]}`?" if near else ""),
         "`kgpu` shows the commands.")  # fmt: skip


def _unknown(
    args: argparse.Namespace, argv: Sequence[str], unknown: list[str], script_args: list[str],
    sp: argparse.ArgumentParser,
) -> NoReturn:  # fmt: skip
    first = unknown[0]
    option = first.split("=", 1)[0]
    own = [o for action in sp._actions for o in action.option_strings if action.help != argparse.SUPPRESS]
    near = difflib.get_close_matches(option, own, n=1, cutoff=0.75) if option.startswith("--") else []
    if args.command not in WITH_SCRIPT:
        said = (
            f"{option} is not an option of `kgpu {args.command}`."
            if first.startswith("-")
            else f'"{first}" is one too many.'
        )
        fail(said + (f" Did you mean {near[0]}?" if near else ""), f"`kgpu {args.command} --help` shows what there is.")
    said = f"{option} is not an option of kgpu." if first.startswith("-") else f'"{first}" is not something kgpu knows.'
    lines = [f"Did you mean {near[0]}?"] if near else []
    whose = args.path if args.path and Path(args.path).suffix in SCRIPTS else "your script"
    lines.append(f"If it belongs to {whose}, put it after two dashes:")
    at = len(argv) - len(unknown)
    if list(argv[at:]) == unknown:  # all at the end: the whole command can be shown as it should be
        lines.append(f"  {quoted(['kgpu', *argv[:at], '--', *unknown, *script_args])}")
    else:
        lines.append(f"  kgpu {args.command} SCRIPT [kgpu's options] -- {quoted(unknown[:1])} ...")
    fail(said, *lines)
