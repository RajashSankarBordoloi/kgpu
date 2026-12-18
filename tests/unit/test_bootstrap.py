from pathlib import Path

import pytest

from kgpu.job import bootstrap


def test_session_id_from_container_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_CONTAINER_NAME", "kaggle_abc123-384719688-webtier")
    assert bootstrap.session_id() == 384719688
    monkeypatch.setenv("KAGGLE_CONTAINER_NAME", "garbage")
    assert bootstrap.session_id() is None


@pytest.mark.parametrize("layout", ["{slug}", "datasets/alice/{slug}"])
def test_find_mounts_both_layouts_seen_on_kaggle(tmp_path: Path, layout: str) -> None:
    target = tmp_path / layout.format(slug="mydata")
    target.mkdir(parents=True)
    assert bootstrap.find_mounts(["mydata"], root=str(tmp_path)) == {"mydata": str(target)}


def test_child_command_modes() -> None:
    base = {"entry": "train.py", "args": ["--lr", "1"], "nproc": 2}
    plain = bootstrap.child_command({**base, "launch": "python"})
    assert plain[1:] == ["/kaggle/working/train.py", "--lr", "1"]
    dist = bootstrap.child_command({**base, "launch": "torchrun"})
    assert dist[1:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    assert dist[-3:] == ["/kaggle/working/train.py", "--lr", "1"]


def test_identity_env_drops_secret_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    monkeypatch.setenv("KAGGLE_API_V1_TOKEN", "should-not-appear")
    env = bootstrap.identity_env()
    assert env.get("KAGGLE_KERNEL_RUN_TYPE") == "Batch" and "KAGGLE_API_V1_TOKEN" not in env
