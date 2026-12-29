"""The look all of kgpu's screens share. A line is a list of (text, style) pairs; a style is one of rich's, and is
dropped when the output has no colours. Meaning never depends on colour alone: each outcome has a mark and a word."""

from __future__ import annotations

import textwrap
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # Rich takes a while to import, and most commands need it late or not at all
    from rich.console import Console

Line = list[tuple[str, str]]

DOCS = "https://github.com/RajashSankarBordoloi/kgpu/blob/main/docs/"
OK, BAD, PARTLY, LIVE, NEUTRAL = "ok", "bad", "partly", "live", "neutral"
DOT = "dot"  # between two facts on one line
QUIET = "grey50"  # readable on dark and on light backgrounds; "dim" is too dark in some terminals
EMPTY = "grey27"  # the part of a bar that is not filled
STYLES = {OK: "green", BAD: "red", PARTLY: "yellow", LIVE: "green", NEUTRAL: QUIET}
SYMBOLS = {OK: "✓", BAD: "✗", PARTLY: "!", LIVE: "●", NEUTRAL: "-", DOT: " · "}
WORDS = {OK: "OK", BAD: "FAILED", PARTLY: "!", LIVE: "*", NEUTRAL: "-", DOT: ", "}  # terminals without these symbols
NO_BREAK = "\u00a0"  # keeps two words on one line; shown as a space
NARROWEST = 20  # columns a value gets at least


def symbols(encoding: str | None) -> dict[str, str]:
    try:
        "".join(SYMBOLS.values()).encode(encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        return WORDS
    return SYMBOLS


def new_console(stderr: bool = False) -> Console:
    """A Rich console that leaves a closed pipe (`kgpu runs | head`) to cli.main, on every system. Rich itself would
    end the program with exit code 1 on Linux and macOS."""
    from rich.console import Console

    class PlainConsole(Console):
        def on_broken_pipe(self) -> None:
            raise  # the BrokenPipeError that Rich is handling when it calls this

    return PlainConsole(stderr=stderr, highlight=False)


def say(lines: Iterable[Line]) -> None:
    """To stdout, with colours if it is a terminal."""
    from rich.text import Text

    console = new_console()
    for line in lines:
        console.print(Text.assemble(*line), soft_wrap=True)


def complain(message: str, *more: str) -> None:
    """Something the user has to change: what is wrong, in red on a terminal, then what to do."""
    from rich.text import Text

    console = new_console(stderr=True)
    console.print(Text.assemble(("kgpu: ", QUIET), (message, STYLES[BAD])), soft_wrap=True)
    for line in more:
        console.print(Text(line), soft_wrap=True)


def wrapped(text: str, room: int) -> list[str]:
    """A word longer than the line (a link) stays whole, so it can be clicked and copied."""
    return textwrap.wrap(text, max(NARROWEST, room), break_long_words=False, break_on_hyphens=False) or [""]


def facts(items: Iterable[tuple[str, str]], width: int | None, styles: Mapping[str, str] | None = None) -> list[Line]:
    """Names in a quiet column, values beside them. Without a value, a fact is left out. `width`: the terminal's, or
    None when nothing should be cut into lines. A value may have several lines."""
    shown = [(name, text) for name, text in items if text]
    column = max((len(name) for name, _ in shown), default=0)
    lines: list[Line] = []
    for name, text in shown:
        parts = [part for line in text.split("\n") for part in (wrapped(line, width - column - 5) if width else [line])]
        for i, part in enumerate(parts):
            lines.append(
                [
                    (f"  {'' if i else name:<{column}}  ", QUIET),
                    (part.replace(NO_BREAK, " "), (styles or {}).get(name, "")),
                ]
            )
    return lines


def remark(text: str, width: int | None, mark: str = "!") -> list[Line]:
    """Something to act on: the point in bold up to the first colon, the rest below its first word."""
    point, colon, rest = text.partition(": ")
    parts = [part for line in text.split("\n") for part in (wrapped(line, width - 3) if width else [line])]
    bold = len(point) + 1 if colon and rest else 0
    lines: list[Line] = []
    for i, part in enumerate(parts):
        lead = (f"{mark} ", STYLES[PARTLY]) if i == 0 else (" " * (len(mark) + 1), "")
        lines.append([lead, (part[:bold], "bold"), (part[bold:], "")])
        bold = max(0, bold - len(part) - 1)
    return lines
