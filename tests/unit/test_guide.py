"""The guide for AI assistants must say only what this kgpu really does."""

import re
import shlex
from importlib import resources
from pathlib import Path

import pytest

from kgpu import cli, errors, parser
from kgpu.config import KAGGLE_MAX_SESSION_S
from kgpu.packing import MAX_TOTAL_BYTES
from kgpu.runs import SMOKE_TIME_S
from kgpu.sweep import read_sweep_file

GUIDE = resources.files("kgpu").joinpath("templates", "SKILL.md").read_text(encoding="utf-8")
BLOCKS = re.findall(r"^```(\w*)\n(.*?)^```", GUIDE, re.DOTALL | re.MULTILINE)
FULL_COMMANDS = [
    line.split("  #")[0].strip()
    for language, block in BLOCKS
    if not language
    for line in block.splitlines()
    if line.startswith("kgpu ")
]
MENTIONED = [m for m in re.findall(r"`(kgpu [^`]+)`", GUIDE)]


def test_there_are_commands_to_check() -> None:
    assert len(FULL_COMMANDS) >= 9 and len(MENTIONED) >= 8


@pytest.mark.parametrize("command", sorted({*FULL_COMMANDS, *MENTIONED} - {"kgpu command", "kgpu try"}))
def test_every_command_in_the_guide_is_accepted(command: str) -> None:
    parser.parse(shlex.split(command)[1:])


README = (Path(__file__).parents[2] / "README.md").read_text(encoding="utf-8")
NAMES = {"kgpu run", "kgpu try"}  # the command as a name: used on its own, it needs a script
IN_README = {
    line.split("  #")[0].strip()
    for block in re.findall(r"^```console\n(.*?)^```", README, re.DOTALL | re.MULTILINE)
    for line in block.splitlines()
    if line.startswith("kgpu ")
} | set(re.findall(r"`(kgpu [^`\n]+)`", README))


@pytest.mark.parametrize("command", sorted(IN_README - NAMES))
def test_every_command_in_the_readme_is_accepted(command: str) -> None:
    parser.parse(shlex.split(command)[1:])


def test_every_option_in_the_guide_exists() -> None:
    known = Path(parser.__file__).read_text(encoding="utf-8")
    for option in set(re.findall(r"(?<![\w-])--[a-z][a-z-]+", GUIDE)) - {"--lr", "--epochs"}:
        assert f'"{option}"' in known, option


def test_the_example_sweep_file_is_valid(tmp_path: Path) -> None:
    (example,) = [block for language, block in BLOCKS if language == "toml"]
    (tmp_path / "sweep.toml").write_text(example, encoding="utf-8")
    sweep = read_sweep_file(tmp_path / "sweep.toml")
    assert sweep.result is not None and len(sweep.experiments) == 2
    pattern = re.search(r"`(pattern = [^`]+)`", GUIDE)
    assert pattern is not None
    with_pattern = example.replace('best = "min"', f'best = "min"\n{pattern.group(1)}\n')
    (tmp_path / "sweep.toml").write_text(with_pattern, encoding="utf-8")
    result = read_sweep_file(tmp_path / "sweep.toml").result
    assert result is not None and result.pattern is not None and result.pattern.search("val loss 1.25")


def test_exit_codes_and_limits_are_the_real_ones() -> None:
    codes = {int(m) for m in re.findall(r"^\| (\d) \|", GUIDE, re.MULTILINE)}
    assert codes == {e.exit_code for e in vars(errors).values() if isinstance(e, type) and issubclass(e, Exception)}
    assert "at most 5 minutes" in GUIDE and SMOKE_TIME_S == 300
    assert "at most 200 MB" in GUIDE and MAX_TOTAL_BYTES == 200 * 1024 * 1024
    assert "Longer than 12 hours" in GUIDE and KAGGLE_MAX_SESSION_S == 12 * 3600


def test_it_follows_the_agent_skills_format() -> None:
    match = re.match(r"---\n(.*?)\n---\n", GUIDE, re.DOTALL)
    assert match is not None
    fields = dict(line.split(": ", 1) for line in match.group(1).splitlines())
    assert fields["name"] == "kgpu" and 0 < len(fields["description"]) <= 1024
    assert len(fields["compatibility"]) <= 500
    assert ": " not in fields["description"]  # it would no longer be a plain YAML value
    assert len(GUIDE) < 5000 * 3  # well under the 5,000 tokens the format recommends


def test_guide_prints_and_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main(["guide"]) == 0
    assert capsys.readouterr().out == GUIDE
    saved = tmp_path / ".agents" / "skills" / "kgpu" / "SKILL.md"
    assert cli.main(["guide", "--save", ".agents/skills"]) == 0
    assert saved.read_bytes() == GUIDE.encode("utf-8")
    assert cli.main(["guide", "--save", ".agents/skills"]) == 0  # the same again: nothing to complain about
    saved.write_text("the user's own version", encoding="utf-8")
    assert cli.main(["guide", "--save", ".agents/skills"]) == 2
    assert saved.read_text(encoding="utf-8") == "the user's own version"
    assert "--replace" in capsys.readouterr().err
    assert cli.main(["guide", "--save", ".agents/skills", "--replace"]) == 0
    assert saved.read_text(encoding="utf-8") == GUIDE
