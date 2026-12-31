"""`send` in kgpu.toml: the user decides what goes to Kaggle, and can check it before anything is sent."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from kgpu import cli, packing
from kgpu.errors import UsageError
from kgpu.not_sent import find_not_sent
from kgpu.packing import collect_files
from kgpu.screens import sending

FILES = {
    "train.py": "import lib.model\n", "lib/model.py": "X = 1\n", "lib/big.npz": "x", "notes/idea.md": "secret plan",
    "notes/deep/more.md": "x", "README.md": "x", "configs/a.yaml": "a: 1", "vendor/tool/core.py": "Y = 1",
    "vendor/tool/old.pyc": "x", "vendor/.env": "TOKEN=1", "requirements.txt": "einops",
}  # fmt: skip


@pytest.fixture(params=["git", "plain"])
def project(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """The same project as a git repository that ignores vendor/ and *.npz, and as a plain folder."""
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    if request.param == "git":
        (tmp_path / ".gitignore").write_text("vendor/\n*.npz\n")
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    return tmp_path


def _sent(project: Path, *send: str, also: tuple[str, ...] = ()) -> set[str]:
    return set(collect_files(project, send=send, also=also)) - {".gitignore"}


def test_only_what_is_listed(project: Path) -> None:
    assert _sent(project, "train.py", "configs/") == {"train.py", "configs/a.yaml"}
    assert _sent(project, "./configs\\a.yaml") == {"configs/a.yaml"}


def test_a_folder_that_git_ignores_goes_along_when_it_is_named(project: Path) -> None:
    assert _sent(project, "vendor") == {"vendor/tool/core.py"}  # without caches and credentials
    assert _sent(project, "vendor/tool") == {"vendor/tool/core.py"}
    everything = _sent(project, ".", "vendor")
    assert {"train.py", "notes/idea.md", "vendor/tool/core.py"} <= everything


def test_ignored_files_of_a_named_folder_stay_unless_named_too(project: Path) -> None:
    git = (project / ".git").exists()
    assert _sent(project, "lib") == {"lib/model.py"} | (set() if git else {"lib/big.npz"})
    assert _sent(project, "lib", "lib/big.npz") == {"lib/model.py", "lib/big.npz"}


def test_everything_except(project: Path) -> None:
    sent = _sent(project, "!notes", "!*.md", "!vendor", "!*.npz")
    assert sent == {"train.py", "lib/model.py", "configs/a.yaml", "requirements.txt"}
    assert _sent(project, "notes", "!notes/deep") == {"notes/idea.md"}


def test_patterns(project: Path) -> None:
    assert {"train.py", "lib/model.py"} <= _sent(project, "*.py")
    assert _sent(project, "configs/*.yaml") == {"configs/a.yaml"}


@pytest.mark.parametrize(
    ("entry", "said"),
    [("lbi", "matches no file"), ("!note", "no 'note' to leave out"), ("../other", "not inside"),
     ("C:/x", "not inside"),
     ("/etc", "not inside"), ("vendor/.env", "never sends vendor/.env")],
)  # fmt: skip
def test_a_slip_stops_the_run(project: Path, entry: str, said: str) -> None:
    with pytest.raises(UsageError, match=said):
        collect_files(project, send=("train.py", entry))


def test_what_the_run_needs_always_goes_along(project: Path) -> None:
    also = ("train.py", "requirements.txt", "missing.py")
    assert _sent(project, "lib/model.py", also=also) == {"lib/model.py", "train.py", "requirements.txt"}


def test_results_of_an_earlier_run_can_be_sent(project: Path) -> None:
    (project / "outputs/3-train").mkdir(parents=True)
    (project / "outputs/3-train/model.pt").write_bytes(b"w")
    assert "outputs/3-train/model.pt" not in _sent(project, ".")
    assert _sent(project, "outputs/3-train") == {"outputs/3-train/model.pt"}


def test_the_spelling_of_the_disk_counts(project: Path) -> None:
    """Windows and macOS accept LIB for lib, but on Kaggle `import lib` would not find it."""
    assert "lib/model.py" in _sent(project, "LIB") and "lib/model.py" in _sent(project, "Lib/Model.PY")
    assert not any(name.startswith("notes/") for name in _sent(project, "!Notes"))


def test_a_big_folder_left_out_is_not_read(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (project / "data").mkdir()
    (project / "data/big.bin").write_bytes(b"x" * 5000)
    if (project / ".git").exists():
        return  # git lists without reading; the size is checked when the files are packed
    monkeypatch.setattr(packing, "MAX_TOTAL_BYTES", 2000)
    with pytest.raises(UsageError, match="is over"):
        collect_files(project)
    assert "train.py" in _sent(project, "!data")
    assert _sent(project, "lib/model.py") == {"lib/model.py"}


def test_a_module_that_the_choice_leaves_out_is_pointed_out(project: Path) -> None:
    sent = collect_files(project, send=("train.py",))
    found = find_not_sent(project, sent, "train.py", left_out=collect_files(project))
    assert found is not None and found.files == ("lib/model.py",)
    assert "add it to `send` in kgpu.toml" in str(found) and "git add" not in str(found)


def test_the_files_command_sends_nothing(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(project)
    monkeypatch.setattr(cli, "_connect", lambda rep: pytest.fail("it needs no connection"))
    (project / "kgpu.toml").write_text('send = ["lib/model.py", "configs"]\n')
    assert cli.main(["files", "--plain"]) == 0
    out = capsys.readouterr().out
    assert "3 files" in out and "configs/" in out and "outside of folders" in out and "private notebook" in out
    assert cli.main(["files", "--all", "--plain"]) == 0
    assert "lib/model.py" in capsys.readouterr().out
    assert cli.main(["files", "--json"]) == 0
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["files"] == ["configs/a.yaml", "lib/model.py", "requirements.txt"] and result["bytes"] == 16


def test_a_file_kept_out_on_purpose_is_not_advised_to_be_sent(project: Path) -> None:
    """Such as the answers of a test: an assistant that follows the advice would upload them."""
    from kgpu.cli import _not_sent
    from kgpu.config import Settings

    script = "open('notes/idea.md')\nopen('configs/a.yaml')\n"
    (project / "train.py").write_text(script)

    def said(*send: str) -> list[str]:
        bundle = packing.build_bundle(project, send=send, also=("train.py",))
        prepared = SimpleNamespace(bundle=bundle, entry="train.py", args=[], config={}, inputs=[])
        return _not_sent(project, prepared, Settings(send=send))  # type: ignore[arg-type]

    for entry in ("!notes", "!notes*", "!notes/idea.md"):
        (text,) = said(entry)
        assert text.startswith("notes/idea.md (") and "will not be there on Kaggle" in text and "add it" not in text
    (text,) = said("train.py", "notes")  # forgotten, not kept out
    assert text.startswith("configs/a.yaml") and "add it to `send`" in text
    forgotten, kept = said("train.py", "lib", "!notes")
    assert forgotten.startswith("configs/a.yaml") and "add it to `send`" in forgotten
    assert kept.startswith("notes/idea.md") and "add it" not in kept


def test_folders_of_other_tools_stay_unless_they_are_named(project: Path) -> None:
    """Notes and settings of coding assistants. They were sent, and only `kgpu files` showed it."""
    for name in (".claude/settings.local.json", ".remember/now.md", "lib/.cursor/rules.md", ".streamlit/config.toml"):
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text("x")
    assert {name for name in _sent(project) if "/." in f"/{name}"} == {".streamlit/config.toml"}
    assert {name for name in _sent(project, "!lib") if "/." in f"/{name}"} == {".streamlit/config.toml"}
    assert _sent(project, ".claude") == {".claude/settings.local.json"}
    assert {"train.py", ".remember/now.md"} <= _sent(project, ".", ".remember")
    assert _sent(project, "lib", "lib/.cursor/rules.md") >= {"lib/model.py", "lib/.cursor/rules.md"}


def test_a_script_that_reads_a_file_of_another_tool_is_told(project: Path) -> None:
    for name in (".claude/skills/a.md", ".claude/skills/b.md", ".claude/copy/lib/model.py", ".claude/copy/README.md"):
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text("x")
    for script in (
        "import lib.model\nopen('README.md')\n",  # not the copies in .claude
        "SKIP = {'.git', '.claude'}\nopen('lib/model.py')\nopen('configs/a.yaml')\n",
    ):
        (project / "train.py").write_text(script)
        assert find_not_sent(project, collect_files(project), "train.py") is None
    (project / "train.py").write_text("import os\nopen(os.path.join('.claude', 'skills', 'a.md'))\n")
    found = find_not_sent(project, collect_files(project), "train.py")
    assert found is not None and found.files == (".claude/skills/a.md",)
    assert "ignored" not in str(found) and 'send = [".", ".claude/skills/a.md"]' in str(found)
    assert ".claude/skills/a.md" in _sent(project, ".", ".claude/skills/a.md")  # what it says works
    (project / "train.py").write_text("import glob\nglob.glob('.claude/skills/*.md')\n")
    found = find_not_sent(project, collect_files(project), "train.py")
    assert found is not None and len(found.files) == 2 and 'send = [".", ".claude/skills"]' in str(found)
    assert {".claude/skills/a.md", ".claude/skills/b.md"} <= _sent(project, ".", ".claude/skills")


def test_a_data_folder_is_uploaded_with_them(tmp_path: Path) -> None:
    """There, such a folder can be the data."""
    from kgpu.inputs import folder_files

    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude/a.md").write_text("x")
    assert folder_files(tmp_path) == [".claude/a.md"]


def test_the_start_line() -> None:
    assert sending(["train.py"], 900) == "1 file, 900 bytes, privately"
    many = [*(f"lit/{i}.md" for i in range(9)), "src/a.py", "src/b.py", "docs/x", "tests/t.py", "train.py"]
    assert sending(many, 392_000) == "14 files, 392 KB, privately (lit/ 9, src/ 2, docs/ 1, ...)"


def test_files_that_git_ignores_are_named_when_a_pattern_finds_nothing_else(project: Path) -> None:
    if not (project / ".git").exists():
        assert _sent(project, "lib/*.npz") == {"lib/big.npz"}  # nothing is ignored
        return
    for entry, name in (("lib/*.npz", "lib/big.npz"), ("vendor/tool/*.py", "vendor/tool/core.py")):
        with pytest.raises(UsageError, match="git ignores") as caught:
            collect_files(project, send=("train.py", entry))
        assert name in caught.value.message and "one by one" in caught.value.hint
        assert _sent(project, name) == {name}  # what the hint says works
    (project / "tables").mkdir()
    for name in ("a", "b"):
        (project / f"tables/{name}.npz").write_text("x")
    with pytest.raises(UsageError, match=r"ignores: tables/a\.npz, tables/b\.npz\.$"):  # each one once
        collect_files(project, send=("tables/*.npz",))
    for i in range(5):
        (project / f"lib/more{i}.npz").write_text("x")
    with pytest.raises(UsageError, match=r"lib/big\.npz, lib/more0\.npz, lib/more1\.npz and 3 more"):
        collect_files(project, send=("lib/*.npz",))
    with pytest.raises(UsageError, match="matches no file"):  # credentials are not offered
        collect_files(project, send=("vendor/.e*",))
