"""`kgpu clean`: deleting this project's notebook and datasets from Kaggle, never under a run still going on."""

from pathlib import Path
from typing import Any

import pytest

from kgpu import cli
from kgpu.errors import UsageError
from kgpu.kaggle_client import OwnItem

NOTEBOOK = "alice/kgpu-demo"


class Account:
    """Kaggle's listing/status/delete surface for an account holding one kgpu notebook."""

    username = "alice"

    def __init__(self, state_on_kaggle: str, versions: dict[int, tuple[str, list[str]]] | None = None) -> None:
        self.state_on_kaggle = state_on_kaggle
        self.versions = versions or {}  # version -> (state, log lines), for chains
        self.deleted: list[str] = []

    def own_notebooks(self, prefix: str) -> list[OwnItem]:
        return [OwnItem("notebook", NOTEBOOK, "2026-12-19", None)]

    def own_datasets(self, prefix: str) -> list[OwnItem]:
        return []

    def status(self, ref: Any, version: int) -> tuple[str, str]:
        return self.versions.get(version, (self.state_on_kaggle, []))[0], ""

    def stream_logs(self, ref: Any, version: int) -> Any:
        from kgpu.kaggle_client import LogLine

        for i, text in enumerate(self.versions.get(version, ("", []))[1]):
            yield LogLine(i, "stdout", text, None)

    def delete(self, item: OwnItem) -> None:
        self.deleted.append(item.ref)


def _project_with_run(project: Path, recorded_state: str, **fields: Any) -> Any:
    from kgpu.config import Settings
    from kgpu.runs import RunRecord, RunStore

    (project / "kgpu.toml").write_text('notebook = "kgpu-demo"\n')
    record = RunRecord(
        run_id="20261219-000000-aaaa", notebook=NOTEBOOK, version=3, entry="train.py", args=[],
        gpu=False, launch="python", nproc=1, launch_reason="CPU", time_limit_s=3600,
        bundle_sha256="0" * 64, bundle_files={}, **{"chain_total": 1, **fields},
    )  # fmt: skip
    record.state = recorded_state
    store = RunStore(project, Settings())
    store.save(record)
    return store


def test_clean_asks_kaggle_before_refusing_over_a_run_recorded_as_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a detached run ended on Kaggle, and no kgpu command has looked at it since: the local record still says PUSHED
    store = _project_with_run(tmp_path, recorded_state="PUSHED")
    account = Account(state_on_kaggle="COMPLETE")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: account)

    assert cli.main(["clean", "--yes", "--plain"]) == 0
    assert account.deleted == [NOTEBOOK]
    assert store.find(None).state == "COMPLETE"  # the record is brought up to date as well


def test_clean_still_refuses_while_a_run_is_going_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _project_with_run(tmp_path, recorded_state="PUSHED")
    account = Account(state_on_kaggle="RUNNING")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: account)

    with pytest.raises(UsageError, match="still active"):
        cli.cmd_clean(cli.build_parser().parse_args(["clean", "--yes", "--plain"]))
    assert account.deleted == []


def _event_line(kind: str, **data: Any) -> str:
    import json

    from kgpu import protocol

    return protocol.EVENT_PREFIX + json.dumps({"v": 1, "type": kind, "t": 0, **data})


@pytest.mark.parametrize("recorded_state", ["RUNNING", "COMPLETE"])
def test_clean_follows_a_chain_to_the_run_going_on_now(
    recorded_state: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # run 1 of a 3-run chain ended and pushed run 2 itself; only run 1 is recorded here, as still running or
    # (seen ending by `kgpu status`) as complete, without its successor
    _project_with_run(tmp_path, recorded_state=recorded_state, chain_total=3)
    handoff = _event_line("handoff", ok=True, index=2, total=3, run_id="20261219-010000-bbbb", version=4, files={})
    account = Account("COMPLETE", versions={3: ("COMPLETE", [handoff]), 4: ("RUNNING", [])})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: account)

    with pytest.raises(UsageError, match="still active"):
        cli.cmd_clean(cli.build_parser().parse_args(["clean", "--yes", "--plain"]))
    assert account.deleted == []
