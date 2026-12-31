import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, ClassVar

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
    (target / "sub" / "mydata").mkdir(parents=True)  # a deeper folder of the same name must not win
    spec = [{"name": "data", "path": ["mydata"]}, {"name": "gone", "path": ["missing"]}]
    assert bootstrap.find_mounts(spec, root=str(tmp_path)) == {"data": str(target)}


def test_find_mount_models_resolve_to_the_newest_version(tmp_path: Path) -> None:
    variation = tmp_path / "models" / "keras" / "bert" / "keras" / "bert_tiny_en_uncased"
    for version in ("2", "10"):
        (variation / version).mkdir(parents=True)
    parts = ["models", "keras", "bert", "keras", "bert_tiny_en_uncased"]
    found = bootstrap.find_mount(parts, root=str(tmp_path))
    assert found is not None and Path(found) == variation / "10"
    assert Path(bootstrap.find_mount([*parts, "2"], root=str(tmp_path)) or "") == variation / "2"


@pytest.mark.parametrize("version", [None, "2"])
def test_a_model_is_found_as_its_web_address_spells_it(tmp_path: Path, version: str | None) -> None:
    """kaggle.com writes .../PyTorch/small-cnn, and the folder on the machine is .../pytorch/small-cnn."""
    folder = tmp_path / "models/alice/cnn/pytorch/small-cnn/2"
    folder.mkdir(parents=True)
    parts = ["models", "alice", "cnn", "PyTorch", "small-cnn", *([version] if version else [])]
    assert Path(bootstrap.find_mount(parts, root=str(tmp_path)) or "") == folder
    assert bootstrap.find_mount(["models", "alice", "cnn", "keras", "small-cnn"], root=str(tmp_path)) is None


def test_the_exact_name_is_preferred(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Linux can have both. (Windows and macOS cannot, so the folders are made up.)"""
    tree = [("/in", ["DATA", "deep"], []), ("/in/DATA", [], ["x"]), ("/in/deep", ["data"], []),
            ("/in/deep/data", [], ["x"])]  # fmt: skip
    monkeypatch.setattr(bootstrap.os, "walk", lambda root: iter(tree))
    monkeypatch.setattr(bootstrap.os, "listdir", lambda path: ["x"])
    assert bootstrap.find_mount(["data"], root="/in") == "/in/deep/data"
    assert bootstrap.find_mount(["DATA"], root="/in") == "/in/DATA"
    assert bootstrap.find_mount(["Data"], root="/in") == "/in/DATA"  # neither: the shallowest, as before


def test_what_is_there_is_named_when_an_input_is_missing(tmp_path: Path) -> None:
    assert bootstrap.mounted(str(tmp_path)) == "nothing is there"
    for name in ("models/alice/cnn/keras/small/1", "titanic/sub/deeper"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "a.csv").write_text("x")
    (tmp_path / "titanic/train.csv").write_text("x")  # an input's own folders are not listed
    assert bootstrap.mounted(str(tmp_path)) == "found there: models/alice/cnn/keras/small/1, titanic"
    for i in range(9):
        (tmp_path / f"zz{i}").mkdir()
        (tmp_path / f"zz{i}/a").write_text("x")
    assert bootstrap.mounted(str(tmp_path)).endswith("zz0, zz1, zz2 and 6 more")


def _code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int | None = 3) -> tuple[bytes, dict[str, Any]]:
    """A code archive, and the config of a run that was sent with it as version 3 of the code dataset."""
    monkeypatch.setattr(bootstrap, "INPUT_DIR", str(tmp_path / "input"))
    monkeypatch.setattr(bootstrap, "WORK_DIR", str(tmp_path / "working"))
    monkeypatch.setattr(bootstrap, "_CODE_ARCHIVE", str(tmp_path / "fetched.bin"))
    monkeypatch.setattr(bootstrap, "job_token", lambda: "secret")
    (tmp_path / "input" / "kgpu-demo-code").mkdir(parents=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("train.py", "print('sent')")
    blob = buffer.getvalue()
    code = {"kind": "dataset", "slug": "kgpu-demo-code", "file": "kgpu_code_a.bin", "ref": "alice/kgpu-demo-code"}
    return blob, {"code": {**code, "version": version, "sha256": hashlib.sha256(blob).hexdigest()}}


def _answers(monkeypatch: pytest.MonkeyPatch, content: bytes) -> list[tuple[str, str | None, dict[str, Any]]]:
    asked: list[tuple[str, str | None, dict[str, Any]]] = []

    def download(url: str, dest: str, token: str | None, body: bytes | None) -> None:
        asked.append((url, token, json.loads(body or b"{}")))
        Path(dest).write_bytes(content)

    monkeypatch.setattr(bootstrap, "_download", download)
    return asked


def test_code_that_was_mounted_is_not_downloaded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    blob, config = _code(tmp_path, monkeypatch)
    (tmp_path / "input" / "kgpu-demo-code" / "kgpu_code_a.bin").write_bytes(blob)
    asked = _answers(monkeypatch, blob)
    assert bootstrap.unpack(config, "") == ["train.py"]
    assert asked == []


def test_a_run_whose_code_was_replaced_fetches_the_version_it_was_sent_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A chain's next run is pushed hours later; Kaggle then mounts what a newer `kgpu run` has uploaded meanwhile.
    blob, config = _code(tmp_path, monkeypatch)
    (tmp_path / "input" / "kgpu-demo-code" / "kgpu_code_b.bin").write_bytes(b"newer code")
    asked = _answers(monkeypatch, blob)
    assert bootstrap.unpack(config, "") == ["train.py"]
    assert (tmp_path / "working" / "train.py").read_text(encoding="utf-8") == "print('sent')"
    [(url, token, body)] = asked
    assert url == "https://api.kaggle.com/v1/datasets.DatasetApiService/DownloadDataset" and token == "secret"
    assert body == {
        "ownerSlug": "alice",
        "datasetSlug": "kgpu-demo-code",
        "fileName": "kgpu_code_a.bin",
        "datasetVersionNumber": 3,
    }


def test_downloaded_code_is_checked_too(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _, config = _code(tmp_path, monkeypatch)
    _answers(monkeypatch, b"something else")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        bootstrap.unpack(config, "")
    assert not (tmp_path / "working" / "train.py").exists()


@pytest.mark.parametrize("lacks", ["token", "version"])
def test_replaced_code_that_cannot_be_fetched_says_what_happened(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lacks: str
) -> None:
    _, config = _code(tmp_path, monkeypatch, version=None if lacks == "version" else 3)
    if lacks == "token":
        monkeypatch.setattr(bootstrap, "job_token", lambda: None)
    asked = _answers(monkeypatch, b"")
    with pytest.raises(RuntimeError, match="replaced by newer code"):
        bootstrap.unpack(config, "")
    assert asked == []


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


def test_child_pids_parses_proc_stat(tmp_path: Path) -> None:
    def proc(pid: int, name: str, ppid: int) -> None:
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "stat").write_text(f"{pid} ({name}) S {ppid} {pid} 0 0\n")

    proc(10, "python3", 1)
    proc(11, "pt_main_thread", 10)
    proc(12, "odd name) with paren", 10)  # names may contain spaces and ')'
    proc(13, "loader", 11)  # grandchild: not a direct child
    (tmp_path / "self").mkdir()
    assert bootstrap.child_pids(10, proc_root=str(tmp_path)) == [11, 12]


def test_warn_targets_plain_python_is_only_the_script() -> None:
    assert bootstrap.warn_targets(4242, "python") == [4242]


def test_program_deadline_comes_before_the_fallback_signal() -> None:
    assert bootstrap.program_deadline(deadline=1000.0, warn_at=970.0) == 960.0  # short run: a third of the margin
    assert bootstrap.program_deadline(deadline=10_000.0, warn_at=9_400.0) == 9_340.0  # long run: at most 60 s


def test_notebook_script_keeps_code_cells_in_order() -> None:
    import json

    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Title"]},
            {"cell_type": "code", "source": ["!pip --version\n", "x = 1"]},
            {"cell_type": "raw", "source": "ignored"},
            {"cell_type": "code", "source": "%time print(x)"},
        ]
    }
    script = bootstrap.notebook_script(json.dumps(nb))
    assert script == "# --- cell 2 ---\n!pip --version\nx = 1\n\n# --- cell 4 ---\n%time print(x)\n"
    command = bootstrap.child_command({"entry": "nb.ipynb", "args": ["--a"], "launch": "ipython", "nproc": 1})
    assert command[1:3] == ["-m", "IPython"] and command[-3:] == [bootstrap.NOTEBOOK_SCRIPT, "--", "--a"]


def test_secrets_reach_only_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import types

    class Client:
        def get_secret(self, name: str) -> str:
            if name == "HF_TOKEN":
                return "hf_secretvalue123"
            raise KeyError(name)

    monkeypatch.setitem(sys.modules, "kaggle_secrets", types.SimpleNamespace(UserSecretsClient=Client))
    found = bootstrap.load_secrets(["HF_TOKEN", "WANDB_API_KEY"])
    assert found == {"HF_TOKEN": "hf_secretvalue123"}
    out = capsys.readouterr().out
    assert '"loaded":["HF_TOKEN"]' in out and '"missing":["WANDB_API_KEY"]' in out
    assert '"errors":{"WANDB_API_KEY":"KeyError: ' in out  # Kaggle's answer, kept for diagnosis
    assert "hf_secretvalue123" not in out  # names only in the log
    assert bootstrap.load_secrets([]) == {}


class _HostClient:
    """Like kaggle_secrets.UserSecretsClient: reads KAGGLE_URL_BASE when created; only the default host answers."""

    created: ClassVar[list[str]] = []

    def __init__(self) -> None:
        import os

        self.host = os.environ.get("KAGGLE_URL_BASE") or "https://www.kaggle.com"
        _HostClient.created.append(self.host)

    def get_secret(self, name: str) -> str:
        if self.host != "https://www.kaggle.com":
            raise ConnectionError("Connection error trying to communicate with service.")
        if name == "HF_TOKEN":
            return "hf_secretvalue123"
        raise RuntimeError(f"No user secrets exist for kernel id 1 and label {name}.")


def test_secrets_fall_back_to_the_clients_default_host(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import os
    import types

    _HostClient.created = []
    monkeypatch.setenv("KAGGLE_URL_BASE", "https://api.kaggle.com")
    monkeypatch.setitem(sys.modules, "kaggle_secrets", types.SimpleNamespace(UserSecretsClient=_HostClient))
    found = bootstrap.load_secrets(["HF_TOKEN", "WANDB_API_KEY"])
    assert found == {"HF_TOKEN": "hf_secretvalue123"}
    assert _HostClient.created == ["https://api.kaggle.com", "https://www.kaggle.com"]
    assert os.environ["KAGGLE_URL_BASE"] == "https://api.kaggle.com"  # restored for the user's program
    out = capsys.readouterr().out
    assert '"default_host":["HF_TOKEN"]' in out and '"missing":["WANDB_API_KEY"]' in out
    assert "ConnectionError: Connection error" in out and "No user secrets exist" in out  # both answers kept
    assert "hf_secretvalue123" not in out


def test_secrets_use_one_client_without_a_host_override(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import types

    _HostClient.created = []
    monkeypatch.delenv("KAGGLE_URL_BASE", raising=False)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", types.SimpleNamespace(UserSecretsClient=_HostClient))
    assert bootstrap.load_secrets(["HF_TOKEN"]) == {"HF_TOKEN": "hf_secretvalue123"}
    assert _HostClient.created == ["https://www.kaggle.com"]
    assert '"default_host":[]' in capsys.readouterr().out


def test_secrets_missing_outside_kaggle(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setitem(sys.modules, "kaggle_secrets", None)  # import fails, as outside Kaggle's image
    assert bootstrap.load_secrets(["HF_TOKEN"]) == {}
    out = capsys.readouterr().out
    assert '"missing":["HF_TOKEN"]' in out and '"client_error":' in out


# -- the GPU guard at the start of main() ---------------------------------------------------------------------------


Events = list[tuple[str, dict[str, Any]]]


def _guard_job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gpus: int, **config: Any) -> tuple[Events, dict]:
    events: Events = []
    monkeypatch.setattr(bootstrap, "emit", lambda kind, **fields: events.append((kind, fields)))
    monkeypatch.setattr(bootstrap, "WORK_DIR", str(tmp_path))
    monkeypatch.setattr(bootstrap.time, "sleep", lambda _s: None)  # the re-probe before a no-GPU stop
    monkeypatch.setattr(bootstrap, "gpus_static", lambda: [{"index": i, "name": "Tesla T4"} for i in range(gpus)])
    base = {
        "run_id": "20261221-000000-aaaa",
        "code": {"kind": "inline", "sha256": "0" * 64},
        "entry": "train.py",
        "args": [],
        "launch": "python",
        "nproc": 1,
        "time_limit_s": 3600,
        "warn_margin_s": 300,
        "gpu": True,
        "gpu_retry": {"attempt": 1, "max": 2, "min_quota_s": 600},
    }
    return events, {**base, **config}


def test_main_stops_before_unpacking_when_gpus_are_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events, config = _guard_job(monkeypatch, tmp_path, gpus=0)
    pushed = {"ok": True, "retry": True, "attempt": 2, "max": 2, "run_id": "r2", "version": 6}
    monkeypatch.setattr(bootstrap, "requeue", lambda config, path: pushed)
    for step in ("unpack", "install_runtime", "install_dependencies", "run_child"):
        monkeypatch.setattr(bootstrap, step, lambda *a, _s=step, **k: pytest.fail(f"{_s} ran on a GPU-less session"))
    assert bootstrap.main(config, "", {}, "script.py") == 1
    kinds = [kind for kind, _ in events]
    assert kinds.index("session") < kinds.index("no_gpu") < kinds.index("handoff") < kinds.index("done")
    no_gpu = dict(events)["no_gpu"]
    assert no_gpu == {"needed": 1, "found": 0, "action": "stop", "attempt": 1, "max": 2}
    assert dict(events)["handoff"] == pushed
    done = dict(events)["done"]
    assert done["exit"] == 1 and done["no_gpu"] is True
    manifest = (tmp_path / "kgpu_manifest.json").read_text(encoding="utf-8")
    assert '"no_gpu": true' in manifest


def _stub_run(monkeypatch: pytest.MonkeyPatch, ran: list[str]) -> None:
    monkeypatch.setattr(bootstrap, "unpack", lambda config, payload: [])
    monkeypatch.setattr(bootstrap, "install_runtime", lambda files: None)
    monkeypatch.setattr(bootstrap, "install_dependencies", lambda config: None)
    monkeypatch.setattr(bootstrap, "load_secrets", lambda names: {})
    monkeypatch.setattr(bootstrap.Sampler, "start", lambda self: None)

    def child(*a: Any, **k: Any) -> tuple[int, bool]:
        ran.append("child")
        return 0, False

    monkeypatch.setattr(bootstrap, "run_child", child)


def test_main_warns_and_continues_with_one_of_two_gpus(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events, config = _guard_job(monkeypatch, tmp_path, gpus=1)
    ran: list[str] = []
    _stub_run(monkeypatch, ran)
    assert bootstrap.main(config, "", {}, "script.py") == 0 and ran == ["child"]
    assert dict(events)["no_gpu"]["action"] == "warn" and "no_gpu" not in dict(events)["done"]


def test_cpu_runs_are_not_checked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events, config = _guard_job(monkeypatch, tmp_path, gpus=0, gpu=False)
    ran: list[str] = []
    _stub_run(monkeypatch, ran)
    assert bootstrap.main(config, "", {}, "script.py") == 0 and ran == ["child"]
    assert "no_gpu" not in [kind for kind, _ in events]


def test_one_failed_gpu_probe_is_not_taken_for_a_session_without_gpus(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events, config = _guard_job(monkeypatch, tmp_path, gpus=0)
    answers = [[], [{"index": 0, "name": "Tesla T4"}, {"index": 1, "name": "Tesla T4"}]]  # nvidia-smi timed out once
    monkeypatch.setattr(bootstrap, "gpus_static", lambda: answers.pop(0) if len(answers) > 1 else answers[0])
    ran: list[str] = []
    _stub_run(monkeypatch, ran)
    assert bootstrap.main(config, "", {}, "script.py") == 0 and ran == ["child"]
    assert "no_gpu" not in [kind for kind, _ in events]
    assert len(dict(events)["session"]["gpus"]) == 2


@pytest.mark.parametrize("told", [True, False])
def test_ending_near_the_time_limit_is_not_being_stopped_by_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, told: bool
) -> None:
    """A training that was simply done in the last seconds was once reported as stopped, and a chain went on."""
    events, config = _guard_job(monkeypatch, tmp_path, gpus=0, gpu=False)
    config["time_limit_s"] = 10  # its last moment has passed already when the program ends
    monkeypatch.setattr(bootstrap.JobPaths, "STOP_DIR", str(tmp_path / "stopped"))
    _stub_run(monkeypatch, [])
    if told:
        note = Path(bootstrap.stop_note(None))
        note.parent.mkdir()
        note.touch()
    assert bootstrap.main(config, "", {}, "script.py") == 0
    assert dict(events)["done"]["time_limit_reached"] is told
