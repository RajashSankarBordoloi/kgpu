import base64
import io
import subprocess
import zipfile
from pathlib import Path

import pytest

from kgpu import packing
from kgpu.errors import UsageError
from kgpu.packing import (
    KAGGLE_SCRIPT_LIMIT,
    build_bundle,
    check_project_folder,
    collect_files,
    find_project_root,
    inline_script,
    notebook_slug,
    render_job_script,
    utf16_units,
)


def make_project(root: Path) -> None:
    (root / "pkg").mkdir()
    (root / "train.py").write_bytes(b"print('hi')\n")
    (root / "pkg" / "model.py").write_text("X = 1\n")
    (root / ".venv").mkdir()
    (root / ".venv" / "lib.py").write_text("")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "a.pyc").write_bytes(b"\0")
    (root / ".env").write_text("SECRET=1\n")
    (root / "kaggle.json").write_text("{}")
    (root / "outputs").mkdir()
    (root / "outputs" / "old.pt").write_bytes(b"x")


def test_collect_excludes_envs_caches_outputs_and_secrets(tmp_path: Path) -> None:
    make_project(tmp_path)
    assert collect_files(tmp_path) == ["pkg/model.py", "train.py"]


def test_a_git_repository_inside_the_project_is_sent(tmp_path: Path) -> None:
    """git lists a clone or a submodule as one folder name; its files were left out."""
    for folder in (tmp_path, tmp_path / "libs" / "tool"):
        subprocess.run(["git", "init", "-q", str(folder)], check=True)
    (tmp_path / "train.py").write_text("print(1)\n")
    tool = tmp_path / "libs" / "tool"
    (tool / "tool.py").write_text("X = 1\n")
    (tool / ".gitignore").write_text("*.log\n")
    (tool / "old.log").write_text("x")
    (tool / ".env").write_text("SECRET=1\n")
    assert collect_files(tmp_path) == ["libs/tool/.gitignore", "libs/tool/tool.py", "train.py"]


def test_bundle_is_deterministic(tmp_path: Path) -> None:
    make_project(tmp_path)
    a, b = build_bundle(tmp_path), build_bundle(tmp_path)
    assert a.zip_bytes == b.zip_bytes and a.sha256 == b.sha256
    with zipfile.ZipFile(io.BytesIO(a.zip_bytes)) as zf:
        assert zf.read("train.py") == b"print('hi')\n"


def test_project_root_marker(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "src" / "deep").mkdir(parents=True)
    assert find_project_root(tmp_path / "src" / "deep") == tmp_path.resolve()


def test_utf16_units_counts_like_kaggle() -> None:
    assert utf16_units("abc") == 3
    assert utf16_units("é") == 1
    assert utf16_units("\U0001f600") == 2  # outside the BMP: a surrogate pair


def _config(sha: str) -> dict[str, object]:
    return {
        "run_id": "r1",
        "entry": "train.py",
        "args": [],
        "launch": "python",
        "nproc": 1,
        "time_limit_s": 3600,
        "warn_margin_s": 60,
        "code": {"kind": "inline", "sha256": sha},
        "requirements": True,  # JSON true/false/null must survive into the script (a live run caught this)
        "mounts": [],
        "docker": None,
    }


def test_rendered_script_compiles_and_carries_payload(tmp_path: Path) -> None:
    make_project(tmp_path)
    bundle = build_bundle(tmp_path)
    script = inline_script(_config(bundle.sha256), bundle)
    assert script is not None and utf16_units(script) <= KAGGLE_SCRIPT_LIMIT
    compile(script, "<job>", "exec")
    namespace: dict[str, object] = {"__name__": "not_main"}
    exec(script, namespace)  # defines everything without running main()
    assert base64.b64decode(str(namespace["KGPU_PAYLOAD"])) == bundle.zip_bytes
    assert namespace["EVENT_PREFIX"] == "KGPU "
    shipped = {"__init__.py", "protocol.py", "metrics.py", "ckpt.py", "job/usage.py", "job/started.py"}
    assert set(namespace["KGPU_RUNTIME"]) == shipped  # type: ignore[arg-type]
    config = namespace["KGPU_CONFIG"]
    assert isinstance(config, dict) and config["code"]["sha256"] == bundle.sha256
    assert config["requirements"] is True and config["docker"] is None


def test_inline_script_none_when_too_big(tmp_path: Path) -> None:
    import os

    (tmp_path / "blob.py").write_bytes(os.urandom(900_000))  # incompressible
    bundle = build_bundle(tmp_path)
    assert inline_script(_config(bundle.sha256), bundle) is None
    assert render_job_script(_config(bundle.sha256), "")  # still renders without a payload


@pytest.mark.parametrize(
    ("name", "slug"),
    [("My Project", "kgpu-my-project"), ("world_model_v2", "kgpu-world-model-v2"), ("!!!", "kgpu-project")],
)
def test_notebook_slug(name: str, slug: str) -> None:
    assert notebook_slug(name) == slug


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fake = tmp_path / "home"
    fake.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake))
    return fake


def test_project_root_search_stops_below_the_home_folder(home: Path) -> None:
    # a dotfiles repository makes the home folder a git repository: it is still not the project
    (home / ".git").mkdir()
    (home / "scratch").mkdir()
    assert find_project_root(home / "scratch") == (home / "scratch").resolve()


def test_home_folder_is_never_packed(home: Path) -> None:
    (home / "train.py").write_text("print(1)\n")
    with pytest.raises(UsageError) as err:
        build_bundle(home)
    assert "home folder" in err.value.message and "kgpu init" in (err.value.hint or "")


def test_a_filesystem_root_is_refused_without_reading_it() -> None:
    with pytest.raises(UsageError) as err:
        check_project_folder(Path(Path.cwd().anchor))
    assert "top of a drive" in err.value.message


def test_listing_stops_once_the_files_pass_the_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import kgpu.packing as packing

    monkeypatch.setattr(packing, "MAX_TOTAL_BYTES", 10)
    for name in ("a.py", "b.py", "c.py"):
        (tmp_path / name).write_bytes(b"x" * 8)
    with pytest.raises(UsageError) as err:
        collect_files(tmp_path)
    assert "over" in err.value.message


def test_one_large_file_does_not_stop_a_project_that_fits(tmp_path: Path) -> None:  # facebookresearch/dino's 21 MB GIF
    (tmp_path / "train.py").write_text("print(1)\n")
    (tmp_path / "demo.gif").write_bytes(b"\0" * (21 * 2**20))
    assert packing.build_bundle(tmp_path).files == ("demo.gif", "train.py")


def test_a_project_over_the_limit_names_its_largest_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(packing, "MAX_TOTAL_BYTES", 3 * 2**20)
    (tmp_path / "train.py").write_text("print(1)\n")
    (tmp_path / "weights.pt").write_bytes(b"\0" * (4 * 2**20))
    with pytest.raises(UsageError, match=r"over 3 MB") as error:
        packing.build_bundle(tmp_path)
    assert "weights.pt (4 MB)" in str(error.value) + str(error.value.hint)
