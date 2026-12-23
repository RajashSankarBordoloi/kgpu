"""The README and the pages in docs: their commands work, their links lead somewhere, and the README stays short."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from kgpu import parser
from kgpu.style import DOCS
from kgpu.sweep import read_sweep_file

ROOT = Path(__file__).parents[2]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
TEXTS = {page.name: page.read_text(encoding="utf-8") for page in PAGES}
NAMES = {"kgpu run", "kgpu try"}  # the command as a name: used on its own, it needs a script


def _commands(text: str) -> set[str]:
    blocks = re.findall(r"^ *```console\n(.*?)^ *```", text, re.DOTALL | re.MULTILINE)
    lines = {line.split("  #")[0].strip() for block in blocks for line in block.splitlines()}
    return {c for c in lines | set(re.findall(r"`(kgpu [^`\n]+)`", text)) if c.startswith("kgpu ")} - NAMES


def _anchors(text: str) -> set[str]:
    return {
        re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", text, re.MULTILINE)
    }


@pytest.mark.parametrize("command", sorted(set().union(*map(_commands, TEXTS.values())) - {"kgpu --help"}))
def test_every_command_is_accepted(command: str) -> None:
    if command.endswith("--help"):
        with pytest.raises(SystemExit) as stopped:
            parser.parse(shlex.split(command)[1:])
        assert not stopped.value.code
    else:
        parser.parse(shlex.split(command)[1:])


@pytest.mark.parametrize("name", TEXTS)
def test_every_link_to_this_project_leads_somewhere(name: str) -> None:
    main = "https://github.com/RajashSankarBordoloi/kgpu/blob/main/"
    raw = "https://raw.githubusercontent.com/RajashSankarBordoloi/kgpu/main/"
    for link in re.findall(r"\]\(([^)\s]+)\)", TEXTS[name]):
        if link.startswith((main, raw)):
            target = ROOT / link.removeprefix(main).removeprefix(raw)
        elif link.startswith("http"):
            continue
        else:
            assert name != "README.md", f"{link}: PyPI shows the README, too, and needs whole addresses"
            target = ROOT / "docs" / link.split("#")[0] if not link.startswith("#") else ROOT / "docs" / name
        path, _, anchor = str(target).partition("#")
        assert Path(path).is_file(), link
        if anchor := anchor or link.partition("#")[2]:
            assert anchor in _anchors(Path(path).read_text(encoding="utf-8")), link


def test_every_page_is_linked_from_the_readme() -> None:
    for page in PAGES[1:]:
        assert f"{DOCS}{page.name}" in TEXTS["README.md"], page.name


def test_the_pages_that_kgpu_itself_points_to_exist() -> None:
    for source in (ROOT / "src" / "kgpu").glob("*.py"):
        for page in re.findall(r"DOCS\}([\w-]+\.md)", source.read_text(encoding="utf-8")):
            assert (ROOT / "docs" / page).is_file(), (source.name, page)


def test_the_example_sweep_files_are_valid(tmp_path: Path) -> None:
    checked = 0
    for text in TEXTS.values():
        for block in re.findall(r"^```toml\n(.*?)^```", text, re.DOTALL | re.MULTILINE):
            if "[[experiment]]" in block:
                (tmp_path / "sweep.toml").write_text(block, encoding="utf-8")
                assert len(read_sweep_file(tmp_path / "sweep.toml").experiments) >= 2
                checked += 1
    assert checked >= 3


def test_the_readme_stays_short() -> None:
    assert len(TEXTS["README.md"].split()) < 900  # it was 4,400 words: details belong on their own page
