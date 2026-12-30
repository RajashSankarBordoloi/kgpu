"""The command line: which commands and options there are, how help explains them, and what is said about a mistake."""

from __future__ import annotations

import argparse
import difflib
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from kgpu import __version__
from kgpu.style import DOCS, QUIET, Line, complain, say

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
        ("logs", "what a run has printed"),
        ("pull", "download a run's results again"),
    )),
    ("Setup", (
        ("login", "connect your Kaggle account, once"),
        ("quota", "GPU hours left this week"),
        ("doctor", "check the login and the terminal"),
        ("init", "start a project with a fast example script"),
        ("files", "what kgpu would send to Kaggle"),
        ("guide", "teach your AI coding assistant to use kgpu"),
    )),
    ("More", (
        ("shell", "a terminal on a Kaggle machine"),
        ("clean", "delete what kgpu made in your Kaggle account"),
    )),
)  # fmt: skip
ABOUT = {name: text for _, commands in GROUPS for name, text in commands}
SCRIPTS = (".py", ".ipynb")
WITH_SCRIPT = ("run", "try")  # these start the user's script, so they take its arguments, too
OTHER_NAMES = {  # what other tools call it
    **dict.fromkeys(("list", "ls", "ps", "history", "show", "info", "jobs", "results"), "runs"),
    **dict.fromkeys(("cancel", "kill", "abort", "terminate"), "stop"),
    **dict.fromkeys(("watch", "follow", "resume", "connect"), "attach"),
    **dict.fromkeys(("download", "fetch", "get", "sync"), "pull"),
    **dict.fromkeys(("test", "check", "smoke", "dryrun"), "try"),
    **dict.fromkeys(("train", "start", "launch", "submit", "exec", "push", "rerun"), "run"),
    **dict.fromkeys(("delete", "remove", "rm", "cleanup"), "clean"),
    **dict.fromkeys(("signin", "auth"), "login"), **dict.fromkeys(("whoami", "config"), "doctor"),
    **dict.fromkeys(("log", "output"), "logs"), **dict.fromkeys(("ssh", "terminal", "console"), "shell"),
    **dict.fromkeys(("new", "create"), "init"), **dict.fromkeys(("usage", "hours"), "quota"),
}  # fmt: skip
OPTION_NAMES = {  # not kgpu's names, but likely meant for kgpu unless the script has such an option
    "--cpu": "--gpus 0 (or kgpu try)", "--timeout": "--time", "--time-limit": "--time", "--background": "--detach",
}  # fmt: skip
LISTS = ("--data", "--pull", "--exclude", "--secret")  # one value each time: a second word is a mistake
LAUNCHERS = ("python", "python3", "torchrun", "accelerate", "uv", "py")

TITLE = "Train on Kaggle's free GPUs from your terminal."
FIRST_STEPS = (
    ("kgpu login", "once, to connect your Kaggle account"),
    ("kgpu try train.py", "test your script for free, without a GPU"),
    ("kgpu run train.py", "train on the GPUs"),
    ("kgpu runs", "what you ran, the results, the cost"),
)
RUN_EXAMPLES = """examples:
  kgpu run train.py --epochs 5        kgpu takes its own options, your script gets the rest
  kgpu run train.py --time 2h         use at most 2 GPU hours
  kgpu run train.py --data ./data     upload a folder once; the job finds it at $KGPU_DATA
  kgpu run train.py --detach          start it and return; kgpu attach watches it later
  kgpu run train.py --chain 3         longer than 12 h: each run goes on from the last checkpoint"""
SWEEP_EXAMPLES = f"""How to write sweep.toml: {DOCS}sweeps.md

examples:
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
    sp = add("files", about="What a run would send to Kaggle, without sending it. `send` in kgpu.toml changes it.")
    sp.add_argument("--all", "-a", action="store_true", help="every file, not only the folders")

    sp = add("run", "SCRIPT", "Train on Kaggle's GPUs and bring the results back.", RUN_EXAMPLES)
    _script(sp)
    _limits(sp, "stop after this long, e.g. 2h or 45m: the most GPU time it can use (default 12h, Kaggle's maximum)")
    _data(sp)
    _results(sp)
    more = sp.add_argument_group("less common")
    more.add_argument("--gpus", type=int, choices=(0, 1, 2), help="0: no GPU, free. 1 or 2 (default: automatic)")
    more.add_argument("--launch", choices=("python", "torchrun"),
                      help="one process, or one per GPU, instead of the automatic choice")  # fmt: skip
    _accelerator(more)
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
    sp.add_argument("--time", help="stop after this long (default 5m; the script gets a little over 3 of them)")
    _data(sp)
    _results(sp)
    _job(sp.add_argument_group("less common"))
    # The same command with `run` instead of `try` is the real run, so its options are taken here, too (cmd_try).
    sp.add_argument("--gpus", type=int, choices=(0, 1, 2), help=argparse.SUPPRESS)
    sp.add_argument("--launch", choices=("python", "torchrun"), help=argparse.SUPPRESS)
    sp.add_argument("--accelerator", help=argparse.SUPPRESS)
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
    _accelerator(more)
    _job(more)

    sp = add("compare", "[RUN ...]")
    sp.add_argument("runs", nargs="*", metavar="RUN", help="run numbers (default: this project's newest sweep)")
    sp.add_argument("--file", default="sweep.toml", help="where [result] says what to rank by (default: sweep.toml)")
    for name in ("attach", "logs", "status"):
        sp = add(name, "[RUN]", "Now called kgpu runs 12." if name == "status" else "")
        sp.add_argument("run", nargs="?", metavar="RUN", help=f"{RUN_HELP} (default: the newest)")
        if name == "attach":
            _results(sp)
    sp = add("pull", "[RUN] [FILES ...]", 'Download a run\'s results again, or only some: kgpu pull 12 "*.pt"')
    sp.add_argument("words", nargs="*", metavar="RUN FILES",
                    help=f'{RUN_HELP} (default: the newest); then which files, e.g. "*.pt" (default: all)')  # fmt: skip
    sp.add_argument("--exclude", action="append", metavar="FILES", help="do not download these")
    sp.add_argument("--pull", action="append", help=argparse.SUPPRESS)  # until 0.7.0 the way to name the files
    sp = add("stop", "[RUN ...]")
    sp.add_argument("runs", nargs="*", metavar="RUN", help="run numbers, see `kgpu runs` (default: the newest)")
    sp.add_argument("--yes", "-y", action="store_true", help="do not ask")
    sp = add("runs", "[RUN]", "All runs of this project with result and cost, or one run in detail: kgpu runs 12.")
    sp.add_argument("run", nargs="?", metavar="RUN", help=RUN_HELP)
    sp.add_argument("--all", "-a", action="store_true", help="every run, not only the newest ones")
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
    sp.usage = f"{sp.prog} SCRIPT [options and your script's own arguments]"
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


def _accelerator(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--accelerator", metavar="NAME",
        help="a GPU that a competition lends you, by Kaggle's name, e.g. NvidiaRtxPro6000, instead of the two T4s; "
        "needs --data competition:NAME",
    )  # fmt: skip


def _job(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--secret", action="append", metavar="NAME",
        help="pass a Kaggle Secret to the program as an environment variable (repeatable; attach it to the notebook "
        "once on kaggle.com: Edit, Add-ons > Secrets)",
    )  # fmt: skip
    group.add_argument("--no-internet", action="store_true", help="no internet access in the job")


def parse(argv: Sequence[str]) -> argparse.Namespace:
    argv = list(argv)
    if not argv:
        say(start())
        raise SystemExit(0)
    if argv[0] == "help":
        argv = [*argv[1:2], "--help"]
    if argv[0] in ("-h", "--help"):
        say(overview())
        raise SystemExit(0)
    if argv[0] in ("--version", "-V", "-v", "version"):
        print(f"kgpu {__version__}")
        raise SystemExit(0)
    typed = quoted(["kgpu", *argv])
    parser = build()
    known = _subparsers(parser)
    _check_command(argv, known)
    name = argv[0]
    if name in WITH_SCRIPT:
        ours, script_args, doubtful, taken = split(name, argv[1:], known[name])
        args = parser.parse_args([name, *ours])
        if not (args.path or args.module):
            fail(f"which script? For example: kgpu {name} train.py")
        args.script_args, args.doubtful, args.taken = script_args, doubtful, taken
    else:
        if "--" in argv:
            fail("-- is only for the script's arguments, in `kgpu run` and `kgpu try`.")
        args, unknown = parser.parse_known_args(argv)
        if unknown:
            _unknown(name, args, unknown, known[name])
    args.typed = typed
    return args


def split(
    command: str, words: Sequence[str], sp: argparse.ArgumentParser
) -> tuple[list[str], list[str], list[tuple[str, str]], list[str]]:
    """Whose is each word of `kgpu run ...`? kgpu takes its own options wherever they stand; every other word after the
    script, and everything after "--", goes to the script in the given order.
    -> (kgpu's words, the script's words, options that look like a mistyped one of kgpu's: (option, kgpu's),
    kgpu's options that stood after the script: it could have one of the same name)."""
    takes_value = {o: a.nargs != 0 for a in sp._actions for o in a.option_strings}
    ours: list[str] = []
    theirs: list[str] = []
    doubtful: list[tuple[str, str]] = []
    taken: list[str] = []
    script, at = False, 0
    while at < len(words):
        word, at = words[at], at + 1
        name, has_value = word.split("=", 1)[0], "=" in word
        if word == "--":
            theirs += words[at:]
            break
        if name in takes_value and not (script and name == "-m"):
            ours.append(word)
            script = script or name in ("-m", "--module")
            if script and name.startswith("--"):
                taken.append(name)
            if takes_value[name] and not has_value and at < len(words) and not words[at].startswith("-"):
                ours.append(words[at])
                at += 1
                if name in LISTS and script and at < len(words) and not words[at].startswith("-"):
                    fail(f"{name} takes one value at a time, but {quoted(words[at - 1 : at + 1])} are two.",
                         f"Repeat it: {name} {quoted([words[at - 1]])} {name} {quoted([words[at]])}",
                         "(* in quotes, or the shell replaces it by file names). "
                         "Your script's own words go right after its name.")  # fmt: skip
        elif script:
            theirs.append(word)
            if name.startswith("--") and (meant := _meant(name, sp)):
                doubtful.append((name, meant))
        elif word.startswith("-"):
            meant = _meant(name, sp)
            fail(f"{name} is not an option of kgpu." + (f" Did you mean {meant}?" if meant else ""),
                 "Your script's own options go after its name:", f"  kgpu {command} train.py {name} ...")  # fmt: skip
        elif word in LAUNCHERS and at < len(words):
            found = next((i for i in range(at, len(words)) if Path(words[i]).suffix in SCRIPTS), None)
            rest = list(words[found:]) if found is not None else ["train.py", "..."]
            fail(f"leave out {word}: kgpu chooses how to start your script.", f"  {quoted(['kgpu', command, *rest])}")
        else:
            script = True
            ours.append(word)
    return ours, theirs, doubtful, taken


def _meant(option: str, sp: argparse.ArgumentParser) -> str | None:
    """The kgpu option this one is probably a mistyped form of."""
    visible = [o for a in sp._actions if a.help != argparse.SUPPRESS for o in a.option_strings if o.startswith("--")]
    return OPTION_NAMES.get(option) or next((o for o in visible if one_slip(option, o)), None)


def one_slip(a: str, b: str) -> bool:
    """Whether one letter more, less or different, or two swapped neighbours, separate the two."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    at = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))
    x, y = a[at:], b[at:]
    return x[1:] == y or x == y[1:] or x[1:] == y[1:] or (x[:2] == y[:2][::-1] and x[2:] == y[2:])


def quoted(words: Sequence[str]) -> str:
    return " ".join(f'"{w}"' if not w or any(c.isspace() for c in w) else w for w in words)


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return dict(action.choices)


def _check_command(argv: Sequence[str], known: dict[str, argparse.ArgumentParser]) -> None:
    name = argv[0]
    if name in known:
        return
    if name.startswith("-"):
        fail("the command comes first, for example: kgpu run train.py", "`kgpu` shows the commands.")
    if Path(name).suffix in SCRIPTS:
        fail(f"{name} needs a command before it. Did you mean this?", f"  {quoted(['kgpu', 'run', *argv])}")
    near = OTHER_NAMES.get(name.lower()) or next(
        iter(difflib.get_close_matches(name, list(ABOUT), n=1, cutoff=0.6)), ""
    )
    fail(f'there is no command "{name}".' + (f" Did you mean `kgpu {near}`: {ABOUT[near]}?" if near else ""),
         "`kgpu` shows the commands.")  # fmt: skip


def _unknown(name: str, args: argparse.Namespace, unknown: list[str], sp: argparse.ArgumentParser) -> NoReturn:
    first = unknown[0]
    option = first.split("=", 1)[0]
    if name == "logs" and option in ("-f", "--follow"):
        fail("`kgpu attach` is the command that follows a run.")
    if name == "runs" and args.run and not first.startswith("-"):
        fail("one run at a time.", f"To see several side by side: kgpu compare {quoted([args.run, *unknown])}")
    said = f"{option} is not an option of `kgpu {name}`." if first.startswith("-") else f'"{first}" is one too many.'
    own = [o for a in sp._actions if a.help != argparse.SUPPRESS for o in a.option_strings]
    near = difflib.get_close_matches(option, own, n=1, cutoff=0.75) if option.startswith("--") else []
    fail(said + (f" Did you mean {near[0]}?" if near else ""), f"`kgpu {name} --help` shows what there is.")
