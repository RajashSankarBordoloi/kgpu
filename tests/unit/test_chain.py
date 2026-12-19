import hashlib
import zipfile
from pathlib import Path
from typing import Any

import pytest

from kgpu.job import bootstrap
from kgpu.runs import checkpoint_files


def test_checkpoint_files_picks_newest_with_hash(tmp_path: Path) -> None:
    ckdir = tmp_path / "checkpoints"
    ckdir.mkdir()
    (ckdir / "ckpt-000000010.pt").write_bytes(b"old")
    (ckdir / "ckpt-000000200.pt").write_bytes(b"new")
    (ckdir / "notes.txt").write_bytes(b"ignored")
    assert checkpoint_files(tmp_path) == {"checkpoints/ckpt-000000200.pt": hashlib.sha256(b"new").hexdigest()}
    assert checkpoint_files(tmp_path / "nothing-here") == {}


def _fake_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: bytes) -> dict[str, Any]:
    def fake_download(url: str, dest: str, token: str | None, body: bytes | None, attempts: int = 5) -> None:
        assert url.endswith("DownloadKernelOutputZip") and token == "in-job-token"
        assert body == b'{"kernelSessionId": 123}'
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr("checkpoints/ckpt-000000005.pt", content)
            zf.writestr("train.py", "print(1)")

    monkeypatch.setattr(bootstrap, "_download", fake_download)
    token_file = tmp_path / "token"
    token_file.write_text("in-job-token\n")
    monkeypatch.setenv("KAGGLE_API_V1_TOKEN", str(token_file))  # Kaggle sets the path of a token file
    monkeypatch.setattr(bootstrap.JobPaths, "RESUME_DIR", str(tmp_path / "resume"))
    return {"session_id": 123, "files": {"checkpoints/ckpt-000000005.pt": hashlib.sha256(b"weights").hexdigest()}}


def test_fetch_resume_verifies_and_extracts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    resume = _fake_outputs(monkeypatch, tmp_path, b"weights")
    monkeypatch.setattr(bootstrap, "_PREVIOUS_ZIP", str(tmp_path / "prev.zip"))
    assert bootstrap.fetch_resume(resume) == ["checkpoints/ckpt-000000005.pt"]
    assert (tmp_path / "resume" / "checkpoints" / "ckpt-000000005.pt").read_bytes() == b"weights"


def test_fetch_resume_refuses_a_changed_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    resume = _fake_outputs(monkeypatch, tmp_path, b"tampered")
    monkeypatch.setattr(bootstrap, "_PREVIOUS_ZIP", str(tmp_path / "prev.zip"))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        bootstrap.fetch_resume(resume)


def test_fetch_resume_needs_the_job_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KAGGLE_API_V1_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="KAGGLE_API_V1_TOKEN"):
        bootstrap.fetch_resume({"session_id": 1, "files": {}})
