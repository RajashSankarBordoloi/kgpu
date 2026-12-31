"""What .gitignore lists stays on the computer, also where the project is no git repository of its own."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from kgpu import cli, packing
from kgpu.errors import UsageError
from kgpu.not_sent import find_not_sent
from kgpu.packing import build_bundle, collect_files, idle_exclusions, ignored_files

KEPT = {".gitignore", "train.py", "lib/model.py"}


def _git(folder: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True)


def _write(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8", newline="\n")
    return root


def _project(root: Path) -> Path:
    return _write(root, {
        ".gitignore": "data/\n*.npz\n", "train.py": "import lib.model\nopen('data/deep/a.csv')\n",
        "lib/model.py": "X = 1\n", "lib/big.npz": "x", "data/deep/a.csv": "private",
    })  # fmt: skip


def _plain(tmp_path: Path) -> Path:
    return _project(tmp_path / "proj")


def _repository(tmp_path: Path) -> Path:
    root = _project(tmp_path / "proj")
    _git(root, "init", "-q")
    return root


def _below_a_repository(tmp_path: Path) -> Path:
    root = _project(tmp_path / "all" / "proj")
    _git(tmp_path / "all", "init", "-q")
    return root


def _damaged_repository(tmp_path: Path) -> Path:
    root = _repository(tmp_path)
    (root / ".git" / "HEAD").write_text("garbage")
    return root


def _ignored_as_a_whole(tmp_path: Path) -> Path:
    """The repository around it does not want the project; git then lists none of its files."""
    root = _below_a_repository(tmp_path)
    (root.parent / ".gitignore").write_text("proj/\n")
    return root


KINDS = [_plain, _repository, _below_a_repository, _damaged_repository, _ignored_as_a_whole]


@pytest.fixture(params=KINDS, ids=lambda make: make.__name__.strip("_"))
def project(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    make: Callable[[Path], Path] = request.param
    return make(tmp_path)


@pytest.fixture
def no_git(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))


def test_what_gitignore_lists_is_not_sent(project: Path) -> None:
    assert set(collect_files(project)) == KEPT
    assert set(build_bundle(project).files) == KEPT  # what a run really packs


def test_the_choice_in_kgpu_toml_keeps_to_gitignore_too(project: Path) -> None:
    assert set(collect_files(project, send=("!lib",))) == {".gitignore", "train.py"}
    assert set(collect_files(project, send=("lib",))) == {"lib/model.py"}
    assert set(collect_files(project, send=(".", "data"))) == KEPT | {"data/deep/a.csv"}  # named: goes along
    with pytest.raises(UsageError, match="git ignores"):
        collect_files(project, send=("lib/*.npz",))


def test_ignored_files_the_script_needs_are_pointed_out_with_a_way_that_works(project: Path) -> None:
    assert set(ignored_files(project)) == {"lib/big.npz", "data/deep/a.csv"}
    found = find_not_sent(project, collect_files(project), "train.py")
    assert found is not None and found.files == ("data/deep/a.csv",)
    try:
        _git(project, "add", "-f", "data/deep/a.csv")
        git_can = "data/deep/a.csv" in collect_files(project)
    except subprocess.CalledProcessError:
        git_can = False
    assert ("git add -f data/deep/a.csv" in str(found)) == git_can
    if not git_can:
        assert 'send = [".", "data/deep/a.csv"]' in str(found)
        assert "data/deep/a.csv" in collect_files(project, send=(".", "data/deep/a.csv"))


def test_rules_of_the_repository_around_the_project_count(tmp_path: Path) -> None:
    root = _below_a_repository(tmp_path)
    (root.parent / ".gitignore").write_text("lib/\n")
    _write(root.parent, {"other/secret.txt": "x"})
    assert set(collect_files(root)) == {".gitignore", "train.py"}


def test_files_that_git_tracks_go_along_although_ignored(tmp_path: Path) -> None:
    root = _below_a_repository(tmp_path)
    _git(root, "add", "-f", "lib/big.npz")
    assert set(collect_files(root)) == KEPT | {"lib/big.npz"}


def test_a_repository_that_ignores_the_project_but_tracks_one_file_of_it(tmp_path: Path) -> None:
    """git then lists this one file only."""
    root = _ignored_as_a_whole(tmp_path)
    _git(root, "add", "-f", "train.py")
    assert set(collect_files(root)) == KEPT


def test_a_dotfiles_repository_in_the_home_folder_does_not_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _below_a_repository(tmp_path)
    (root.parent / ".gitignore").write_text("lib/\n")
    assert "lib/model.py" not in collect_files(root)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: root.parent))
    assert set(collect_files(root)) == KEPT


def test_gitignore_files_further_down_count(tmp_path: Path) -> None:
    root = _write(tmp_path, {"train.py": "", "a.bin": "", "lib/.gitignore": "*.bin\n!keep.bin\n", "lib/a.bin": "",
                             "lib/keep.bin": ""})  # fmt: skip
    assert collect_files(root) == ["a.bin", "lib/.gitignore", "lib/keep.bin", "train.py"]


def test_a_clone_inside_a_plain_folder_keeps_its_own_rules(tmp_path: Path) -> None:
    root = _write(tmp_path, {"train.py": "", "libs/tool/tool.py": "", "libs/tool/old.log": "",
                             "libs/tool/.gitignore": "*.log\n"})  # fmt: skip
    _git(root / "libs/tool", "init", "-q")
    assert collect_files(root) == ["libs/tool/.gitignore", "libs/tool/tool.py", "train.py"]


def test_another_repository_named_in_the_environment_is_not_asked(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git sets GIT_DIR for the hooks and aliases it starts."""
    other = _write(tmp_path / "other", {"x.py": ""})
    _git(other, "init", "-q")
    (other / ".git/info").mkdir(exist_ok=True)
    (other / ".git/info/exclude").write_text("lib/\n")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "nothing"))
    assert set(collect_files(project)) == KEPT


@pytest.mark.usefixtures("no_git")
def test_without_git_a_project_with_a_gitignore_is_not_sent_blindly(tmp_path: Path) -> None:
    root = _write(tmp_path / "p", {"lib/.gitignore": "*.npz\n", "lib/big.npz": "x", "train.py": "", "data/x": ""})
    for send in ((), ("!data",), ("*.py",), (".",)):
        with pytest.raises(UsageError, match=r"lib/\.gitignore") as caught:
            collect_files(root, send=send)
        assert "Install git" in str(caught.value.hint)
    # the other way out that the message names
    assert collect_files(root, send=("train.py", "data")) == ["data/x", "train.py"]


@pytest.mark.usefixtures("no_git")
def test_without_git_the_repository_around_the_project_can_have_the_rules(tmp_path: Path) -> None:
    root = _write(tmp_path / "all", {".git/HEAD": "", ".gitignore": "data/\n", "p/train.py": ""}) / "p"
    with pytest.raises(UsageError, match=r"\.gitignore"):
        collect_files(root)


def test_git_is_not_started_for_a_folder_that_ignores_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a Mac without git, starting it opens a window that wants to install the developer tools."""
    root = _write(tmp_path, {"train.py": "open('data/x')", "data/x": ""})
    monkeypatch.setattr(packing.subprocess, "run", lambda *args, **kwargs: pytest.fail("git was started"))
    assert collect_files(root, send=(".", "!data*")) == ["train.py"]
    assert find_not_sent(root, ["train.py"], "train.py", left_out=["data/x"]) is not None


def test_a_clone_that_git_cannot_read_is_sent_too(tmp_path: Path) -> None:
    root = _write(tmp_path, {".gitignore": "*.log\n", "train.py": "", "libs/tool/tool.py": ""})
    _git(root / "libs/tool", "init", "-q")
    real = packing._git

    def git(folder: Path | str, *args: str) -> str | None:
        return None if Path(folder).name == "tool" else real(folder, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(packing, "_git", git)
        assert collect_files(root) == [".gitignore", "libs/tool/tool.py", "train.py"]


@pytest.mark.parametrize("send", [(), ("!notes*",), ("*.py", "*.bin"), ("train.py", "all")])
@pytest.mark.parametrize("rules", ["", "*.log\n"])
def test_the_size_limit_does_not_count_what_goes_along_as_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, send: tuple[str, ...], rules: str
) -> None:
    """kgpu refused such a project, and advised to use --data for the folder that was given with --data."""
    monkeypatch.setattr(packing, "MAX_TOTAL_BYTES", 1000)
    root = _write(tmp_path, {"train.py": "", "all/data/x.bin": "x" * 5000, "all/m.py": ""})
    if rules:
        _write(root, {".gitignore": rules})
    with pytest.raises(UsageError, match="is over"):
        build_bundle(root, send=send)
    sent = build_bundle(root, skip=(root / "all/data",), send=send).files
    assert set(sent) - {".gitignore"} == {"train.py", "all/m.py"}
    assert not idle_exclusions(root, ("!*.bin",))


def test_the_rest_of_a_big_folder_does_not_matter_to_unused_patterns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packing, "MAX_TOTAL_BYTES", 1000)
    root = _write(tmp_path, {"train.py": "", "data/x.bin": "x" * 5000})
    assert idle_exclusions(root, ("!data*", "!notes*")) == ["!notes*"]


@pytest.mark.usefixtures("no_git")
def test_a_new_project_from_kgpu_init_needs_no_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init", "first", "--plain"]) == 0
    assert (tmp_path / "first/.gitignore").is_file()
    monkeypatch.chdir(tmp_path / "first")
    assert cli.main(["files", "--all", "--plain"]) == 0
    assert "train.py" in capsys.readouterr().out
    for line in ("data/", "!outputs/", "outputs/*.pt", "env"):  # anything else needs git
        (tmp_path / "first/.gitignore").write_text(f"# mine\n\n.kgpu/\n{line}\n")
        with pytest.raises(UsageError, match="git does not run here"):
            collect_files(tmp_path / "first")


@pytest.mark.usefixtures("no_git")
def test_without_git_and_without_rules_everything_works_as_before(tmp_path: Path) -> None:
    # tools leave a .gitignore of their own in folders that kgpu never sends
    root = _write(tmp_path / "p", {"train.py": "", ".venv/.gitignore": "*", ".pytest_cache/.gitignore": "*"})
    assert collect_files(root) == ["train.py"]


def test_git_that_does_not_answer_stops_the_run(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def hangs(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired("git", 1)

    monkeypatch.setattr(packing.subprocess, "run", hangs)
    with pytest.raises(UsageError, match="git"):
        collect_files(project)


@pytest.mark.skipif(os.name != "nt", reason="the disk minds capital letters")
def test_capital_letters_as_git_sees_them_on_this_disk(tmp_path: Path) -> None:
    root = _write(tmp_path, {".gitignore": "DATA/\n", "data/x": "", "train.py": ""})
    assert collect_files(root) == [".gitignore", "train.py"]


@pytest.mark.parametrize("entry", ["!data*", "!dat?", "!data", "!data/*", "!d[a]ta"])
@pytest.mark.parametrize("make", [_plain, _repository])
def test_a_folder_left_out_with_a_pattern_stays(tmp_path: Path, make: Callable[[Path], Path], entry: str) -> None:
    """In a git repository "!data*" was compared with the names of files only, and the folder was sent."""
    project = make(tmp_path)
    (project / ".gitignore").write_text("*.npz\n")
    assert set(collect_files(project, send=(entry,))) == KEPT
    _write(project, {"lib/data1/x.txt": ""})  # as a pattern without "/" does for files: in any folder
    assert ("lib/data1/x.txt" in collect_files(project, send=(entry,))) == (entry != "!data*")


def test_a_pattern_that_leaves_nothing_out_is_said(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert idle_exclusions(project, ("!notes*", "!lib", "!*.py", "lib/*.py")) == ["!notes*"]
    assert idle_exclusions(project, ("!*.npz", "!data*", "!data/*")) == []  # git ignores them, too: nothing to say
    (project / "kgpu.toml").write_text('send = ["!notes*"]\n')
    monkeypatch.chdir(project)
    assert cli.main(["files", "--plain"]) == 0
    assert '"!notes*" in send leaves nothing out' in " ".join(capsys.readouterr().out.split())
    (project / "kgpu.toml").write_text('send = ["!lib*"]\n')
    assert cli.main(["files", "--plain"]) == 0
    assert "leaves nothing out" not in capsys.readouterr().out
