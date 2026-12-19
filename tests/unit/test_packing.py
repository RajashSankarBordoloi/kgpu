import base64
import io
import zipfile
from pathlib import Path

import pytest

from kgpu.errors import UsageError
from kgpu.packing import (
    KAGGLE_SCRIPT_LIMIT,
    build_bundle,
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


def test_big_file_rejected(tmp_path: Path) -> None:
    (tmp_path / "data.bin").write_bytes(b"\0" * (20 * 1024 * 1024 + 1))
    with pytest.raises(UsageError) as err:
        build_bundle(tmp_path)
    assert err.value.hint is not None and "--data" in err.value.hint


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
    assert set(namespace["KGPU_RUNTIME"]) == {"__init__.py", "protocol.py", "metrics.py", "ckpt.py"}  # type: ignore[arg-type]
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
    [("My Project", "kgpu-my-project"), ("jepa_plannable", "kgpu-jepa-plannable"), ("!!!", "kgpu-project")],
)
def test_notebook_slug(name: str, slug: str) -> None:
    assert notebook_slug(name) == slug
