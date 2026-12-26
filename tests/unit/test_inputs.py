import zipfile
from pathlib import Path
from typing import Any

import pytest

from kgpu import inputs
from kgpu.errors import UsageError
from kgpu.packing import build_bundle


def test_parse_input_kinds(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "file.csv").write_text("x")
    local = inputs.parse_input("data", tmp_path)
    assert (local.kind, local.ref, local.name) == ("local", str((tmp_path / "data").resolve()), "data")
    assert inputs.parse_input("alice/cats", tmp_path) == inputs.Input("dataset", "alice/cats", ("cats",), "cats")
    assert inputs.parse_input("competition:titanic", tmp_path).mount == ("titanic",)
    model = inputs.parse_input("model:keras/bert/keras/bert_tiny_en_uncased", tmp_path)
    assert model.mount == ("models", "keras", "bert", "keras", "bert_tiny_en_uncased") and model.name == "bert"
    assert inputs.parse_input("model:keras/bert/keras/tiny/3", tmp_path).ref == "keras/bert/keras/tiny/3"
    for bad in ("file.csv", "nothing-here", "competition:", "competition:a/b", "model:a/b", "model:a/b/c/d/x"):
        with pytest.raises(UsageError):
            inputs.parse_input(bad, tmp_path)


def test_a_local_folder_wins_over_an_owner_slug_look_alike(tmp_path: Path) -> None:
    (tmp_path / "alice" / "cats").mkdir(parents=True)
    assert inputs.parse_input("alice/cats", tmp_path).kind == "local"


def test_dataset_slug_respects_kaggle_limits() -> None:
    assert inputs.dataset_slug("My Project", "Train Data") == "kgpu-my-project-train-data"
    long = inputs.dataset_slug("p" * 40, "d" * 40)
    assert len(long) <= 50 and not long.endswith("-")
    assert len(inputs.dataset_slug("", "")) >= 6


def _tree(root: Path) -> Path:
    data = root / "data"
    for rel, text in {
        "a.csv": "a",
        "sub/b.txt": "b",
        "sub/deep/c.txt": "c",
        "img/1.png": "1",
        ".git/config": "x",
        "kaggle.json": "{}",
        "sub/__pycache__/m.pyc": "x",
    }.items():
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).write_text(text)
    return data


def test_folder_files_skip_secrets_and_caches(tmp_path: Path) -> None:
    assert inputs.folder_files(_tree(tmp_path)) == ["a.csv", "img/1.png", "sub/b.txt", "sub/deep/c.txt"]


def test_upload_parts_zip_each_subfolder(tmp_path: Path) -> None:
    data = _tree(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    parts = inputs.upload_parts(data, inputs.folder_files(data), work)
    assert [p.name for p in parts] == ["a.csv", "img.zip", "sub.zip"]
    with zipfile.ZipFile(work / "sub.zip") as zf:
        assert sorted(zf.namelist()) == ["b.txt", "deep/c.txt"]  # Kaggle unpacks sub.zip into sub/


def test_upload_parts_refuse_a_name_clash(tmp_path: Path) -> None:
    data = _tree(tmp_path)
    (data / "sub.zip").write_text("x")
    with pytest.raises(UsageError, match="collide"):
        inputs.upload_parts(data, inputs.folder_files(data), tmp_path)


def test_hash_cache_reuses_unchanged_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _tree(tmp_path)
    cache = inputs.HashCache(tmp_path / "cache.json")
    files = inputs.folder_files(data)
    first = inputs.folder_digest(data, files, cache)
    cache.save()
    reads: list[Path] = []
    original = Path.open

    def counting_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        reads.append(self)
        return original(self, *args, **kwargs)

    again = inputs.HashCache(tmp_path / "cache.json")
    monkeypatch.setattr(Path, "open", counting_open)
    assert inputs.folder_digest(data, files, again) == first and reads == []
    monkeypatch.undo()
    (data / "a.csv").write_text("changed!")
    assert inputs.folder_digest(data, files, again) != first


class FakeKaggle:
    username = "alice"

    def __init__(self) -> None:
        self.status: dict[str, str] = {}
        self.version: dict[str, int] = {}
        self.uploaded: list[str] = []
        self.created: list[tuple[str, int]] = []

    def dataset_status(self, ref: str) -> str | None:
        return self.status.get(ref)

    def dataset_version(self, ref: str) -> int | None:
        return self.version.get(ref)

    def upload_blob(self, path: Path, on_bytes: Any = None) -> str:
        self.uploaded.append(path.name)
        return f"token-{path.name}"

    def create_dataset(self, ref: str, title: str, files: list[Any], notes: str) -> None:
        self.created.append((ref, len(files)))
        self.status[ref] = "READY"
        self.version[ref] = self.version.get(ref, 0) + 1


def test_resolve_uploads_once_then_skips_unchanged(tmp_path: Path) -> None:
    data = _tree(tmp_path)
    kaggle = FakeKaggle()
    specs = [inputs.parse_input("data", tmp_path), inputs.parse_input("competition:titanic", tmp_path)]
    cache = inputs.HashCache(tmp_path / ".kgpu" / "inputs.json")
    messages: list[str] = []
    out = inputs.resolve(kaggle, specs, "proj", cache, messages.append)  # type: ignore[arg-type]
    assert kaggle.created == [("alice/kgpu-proj-data", 3)] and sorted(kaggle.uploaded) == [
        "a.csv",
        "img.zip",
        "sub.zip",
    ]
    assert out.dataset_sources == ["alice/kgpu-proj-data"] and out.competition_sources == ["titanic"]
    assert out.mounts == [{"name": "data", "path": ["kgpu-proj-data"]}, {"name": "titanic", "path": ["titanic"]}]
    assert out.provenance[0]["version"] == 1 and len(out.provenance[0]["sha256"]) == 64
    assert out.local_folders == [data.resolve()]

    kaggle.uploaded.clear()
    again = inputs.resolve(kaggle, specs, "proj", inputs.HashCache(cache.path), messages.append)  # type: ignore[arg-type]
    assert kaggle.uploaded == [] and "unchanged" in messages[-1] and again.provenance[0]["version"] == 1

    kaggle.status.clear()  # deleted on Kaggle: upload again even though the content is the same
    inputs.resolve(kaggle, specs, "proj", inputs.HashCache(cache.path), messages.append)  # type: ignore[arg-type]
    assert len(kaggle.created) == 2


def test_code_upload_says_which_version_holds_it(tmp_path: Path) -> None:
    kaggle, said = FakeKaggle(), []  # type: tuple[FakeKaggle, list[str]]
    cache = inputs.HashCache(tmp_path / "inputs.json")

    def upload(archive: bytes, sha: str) -> tuple[str, str, int | None]:
        return inputs.upload_code(kaggle, archive, sha, "proj", cache, said.append)  # type: ignore[arg-type]

    ref = "alice/kgpu-proj-code"
    assert upload(b"one", "a" * 64) == (ref, f"kgpu_code_{'a' * 16}.bin", 1)
    assert upload(b"two", "b" * 64) == (ref, f"kgpu_code_{'b' * 16}.bin", 2)
    assert upload(b"two", "b" * 64)[2] == 2 and len(kaggle.created) == 2  # not changed: not sent again
    cache.datasets[ref]["version"] = None  # Kaggle had not said the number yet at the upload
    assert upload(b"two", "b" * 64)[2] == 2


def test_local_data_is_not_also_packed_as_code(tmp_path: Path) -> None:
    _tree(tmp_path)
    (tmp_path / "train.py").write_text("print(1)")
    assert "data/a.csv" in build_bundle(tmp_path).files
    assert build_bundle(tmp_path, skip=(tmp_path / "data",)).files == ("train.py",)
