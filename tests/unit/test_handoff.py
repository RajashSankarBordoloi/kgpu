"""The unattended chain: a job pushing its own successor, and the client following the chain."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from kgpu import protocol
from kgpu.dashboard import chain_notices
from kgpu.events import Event
from kgpu.job import bootstrap
from kgpu.packing import render_job_script

NOTEBOOK = "alice/kgpu-demo"
IMAGE = "gcr.io/kaggle-gpu-images/python@sha256:" + "ab" * 32


def _config(index: int = 1, total: int = 3) -> dict[str, Any]:
    push = {"slug": NOTEBOOK, "newTitle": "kgpu-demo", "enableGpu": True, "machineShape": "NvidiaTeslaT4"}
    return {
        "run_id": "20261219-000000-aaaa",
        "code": {"kind": "inline", "sha256": "0" * 64},
        "chain": {"index": index, "total": total, "min_quota_s": 600},
        "push": push,
    }


def _config_of(script: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(next(line for line in script.splitlines() if line.startswith("KGPU_CONFIG")), {"_kgpu_json": json}, namespace)
    return dict(namespace["KGPU_CONFIG"])


# -- protocol rules -------------------------------------------------------------------------------------------------


def test_chain_continues_only_after_a_clean_stop_at_the_limit() -> None:
    assert protocol.chain_continues(0, True, 1, 3)
    assert not protocol.chain_continues(0, True, 3, 3)  # chain used up
    assert not protocol.chain_continues(0, False, 1, 3)  # finished on its own
    assert not protocol.chain_continues(1, True, 1, 3)  # failed
    assert not protocol.chain_continues(None, True, 1, 3)


def test_list_checkpoints_orders_by_step(tmp_path: Path) -> None:
    for name in ("ckpt-000000200.pt", "ckpt-000000010.pt", "ckpt-1000000000.pt", "ckpt-1.pt", "x.pt"):
        (tmp_path / name).write_bytes(b"")
    assert protocol.list_checkpoints(str(tmp_path)) == ["ckpt-000000010.pt", "ckpt-000000200.pt", "ckpt-1000000000.pt"]
    assert protocol.list_checkpoints(str(tmp_path / "missing")) == []


def test_successor_script_changes_only_the_config_line() -> None:
    source = render_job_script(_config(), "UEsFBgAAAAAAAAAAAAAAAAAAAAAAAA==")
    changed = {**_config(), "run_id": "next", "resume": {"session_id": 7, "ok": True, "none": None}}
    out = bootstrap.successor_script(source, changed)
    assert _config_of(out) == changed
    before, after = source.splitlines(), out.splitlines()
    assert len(before) == len(after)
    assert [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b] == [
        next(i for i, line in enumerate(before) if line.startswith(protocol.CONFIG_ASSIGNMENT))
    ]


# -- the job's hand-off -------------------------------------------------------------------------------------------


class FakeKaggle:
    """Answers the job's RPCs like Kaggle did in the probes (raw JSON wire fields)."""

    def __init__(self, source: str, own_version: int = 4, newest: int = 5, quota_used: str = "100s") -> None:
        self.versions = {v: f"other code {v}" for v in range(1, newest + 1)}
        self.versions[own_version] = source
        self.newest = newest
        self.quota_used = quota_used
        self.saved: list[dict[str, Any]] = []
        self.save_failures: list[Exception] = []

    def __call__(self, method: str, body: dict[str, Any], token: str, attempts: int = 5) -> dict[str, Any]:
        assert token == "in-job-token"
        if method == protocol.KaggleJobApi.GET_KERNEL:
            if "versionLabel" in body:
                return {"blob": {"source": self.versions[int(body["versionLabel"][1:])]}}
            return {"metadata": {"currentVersionNumber": self.newest}}
        if method == protocol.KaggleJobApi.QUOTA:
            return {"gpuQuota": {"timeUsed": self.quota_used, "totalTimeAllowed": "108000s"}}
        if method == protocol.KaggleJobApi.SAVE_KERNEL:
            assert attempts == 1  # a push is never retried blindly
            self.saved.append(body)
            self.newest += 1
            if self.save_failures:
                raise self.save_failures.pop(0)
            return {"versionNumber": self.newest}
        raise AssertionError(method)


@pytest.fixture
def job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    work = tmp_path / "working"
    (work / "checkpoints").mkdir(parents=True)
    (work / "checkpoints" / "ckpt-000000191.pt").write_bytes(b"weights")
    monkeypatch.setattr(bootstrap, "WORK_DIR", str(work))
    token = tmp_path / "token"
    token.write_text("in-job-token\n")
    monkeypatch.setenv("KAGGLE_API_V1_TOKEN", str(token))
    monkeypatch.setenv("KAGGLE_CONTAINER_NAME", "kaggle_abc-384000001-webtier")
    monkeypatch.setenv("KAGGLE_DOCKER_IMAGE", IMAGE)
    script = tmp_path / "script.py"
    script.write_text(render_job_script(_config(), "UEsFBgAAAAAAAAAAAAAAAAAAAAAAAA=="), encoding="utf-8")
    monkeypatch.setattr(bootstrap.time, "sleep", lambda _s: None)
    return work, script


def test_handoff_pushes_the_next_run(monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]) -> None:
    _work, script = job
    fake = FakeKaggle(script.read_text(encoding="utf-8"))
    monkeypatch.setattr(bootstrap, "rpc", fake)
    result = bootstrap.handoff(_config(), 0, True, str(script))
    assert result is not None and result["ok"], result
    assert result["index"] == 2 and result["version"] == 6
    (body,) = fake.saved
    assert body["slug"] == NOTEBOOK and body["machineShape"] == "NvidiaTeslaT4" and body["dockerImage"] == IMAGE
    nxt = _config_of(body["text"])
    assert nxt["run_id"] == result["run_id"] != _config()["run_id"]
    assert nxt["chain"]["index"] == 2 and nxt["chain"]["total"] == 3
    digest = hashlib.sha256(b"weights").hexdigest()
    assert nxt["resume"] == {
        "session_id": 384000001,
        "notebook": NOTEBOOK,
        "version": 4,  # found by matching this job's own script, not by assuming the newest version
        "image": IMAGE,
        "files": {"checkpoints/ckpt-000000191.pt": digest},
    }


def test_handoff_gives_the_next_link_fresh_gpu_retries(monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]) -> None:
    _work, script = job
    fake = FakeKaggle(script.read_text(encoding="utf-8"))
    monkeypatch.setattr(bootstrap, "rpc", fake)
    config = {**_config(), "gpu": True, "gpu_retry": {"attempt": 3, "max": 2, "min_quota_s": 600}}
    result = bootstrap.handoff(config, 0, True, str(script))
    assert result is not None and result["ok"], result
    assert _config_of(fake.saved[0]["text"])["gpu_retry"] == {"attempt": 1, "max": 2, "min_quota_s": 600}


@pytest.mark.parametrize(
    ("exit_code", "reached", "index"),
    [(0, False, 1), (1, True, 1), (0, True, 3)],
)
def test_no_handoff_unless_the_chain_continues(
    monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path], exit_code: int, reached: bool, index: int
) -> None:
    monkeypatch.setattr(bootstrap, "rpc", lambda *a, **k: pytest.fail("no Kaggle call expected"))
    assert bootstrap.handoff(_config(index=index), exit_code, reached, str(job[1])) is None
    assert bootstrap.handoff({"run_id": "x"}, 0, True, str(job[1])) is None  # not a chain


def test_handoff_reports_why_it_did_not_push(monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]) -> None:
    work, script = job
    fake = FakeKaggle(script.read_text(encoding="utf-8"), quota_used="107900s")
    monkeypatch.setattr(bootstrap, "rpc", fake)
    result = bootstrap.handoff(_config(), 0, True, str(script))
    assert result is not None and not result["ok"] and "GPU quota" in result["reason"] and not fake.saved

    (work / "checkpoints" / "ckpt-000000191.pt").unlink()
    result = bootstrap.handoff(_config(), 0, True, str(script))
    assert result is not None and not result["ok"] and "no checkpoint" in result["reason"]


def test_handoff_after_a_network_error_never_pushes_twice(
    monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]
) -> None:
    _work, script = job
    fake = FakeKaggle(script.read_text(encoding="utf-8"))
    fake.save_failures.append(bootstrap._Transient("connection reset"))  # the push landed, the answer was lost
    monkeypatch.setattr(bootstrap, "rpc", fake)
    result = bootstrap.handoff(_config(), 0, True, str(script))
    assert result is not None and result["ok"] and result["version"] == 6 and len(fake.saved) == 1


def test_handoff_fails_when_this_run_is_not_among_the_versions(
    monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]
) -> None:
    monkeypatch.setattr(bootstrap, "rpc", FakeKaggle("some other script"))
    result = bootstrap.handoff(_config(), 0, True, str(job[1]))
    assert result is not None and not result["ok"] and "could not find this run" in result["reason"]


# -- re-queue when the session has no GPU -------------------------------------------------------------------------


def _retry_config(attempt: int = 1, most: int = 2, chain: bool = False, **extra: Any) -> dict[str, Any]:
    base = {k: v for k, v in _config().items() if chain or k != "chain"}
    retry = {"attempt": attempt, "max": most, "min_quota_s": 600}
    return {**base, "gpu": True, "launch": "python", "nproc": 1, "gpu_retry": retry, **extra}


def test_gpus_needed_and_verdict() -> None:
    torchrun = {"gpu": True, "launch": "torchrun", "nproc": 2}
    assert bootstrap.gpus_needed(torchrun) == 2
    assert [bootstrap.gpu_verdict(torchrun, n) for n in (0, 1, 2)] == ["stop", "stop", "ok"]
    for launch in ("python", "ipython"):
        single = {"gpu": True, "launch": launch, "nproc": 1}
        assert bootstrap.gpus_needed(single) == 1
        assert [bootstrap.gpu_verdict(single, n) for n in (0, 1, 2)] == ["stop", "warn", "ok"]
    cpu = {"gpu": False, "launch": "python", "nproc": 1}
    assert bootstrap.gpus_needed(cpu) == 0 and bootstrap.gpu_verdict(cpu, 0) == "ok"
    assert bootstrap.gpus_needed({"launch": "python", "nproc": 1}) == 0  # configs from before the guard


def test_requeue_pushes_a_copy_with_the_next_attempt(monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]) -> None:
    _work, script = job
    fake = FakeKaggle(script.read_text(encoding="utf-8"))
    monkeypatch.setattr(bootstrap, "rpc", fake)
    config = _retry_config()
    result = bootstrap.requeue(config, str(script))
    assert result["ok"] and result["retry"] and result["attempt"] == 2 and result["max"] == 2, result
    assert result["version"] == 6 and "index" not in result
    (body,) = fake.saved
    assert "dockerImage" not in body and body["slug"] == NOTEBOOK
    nxt = _config_of(body["text"])
    assert nxt["run_id"] == result["run_id"] != config["run_id"]
    assert nxt == {**config, "run_id": result["run_id"], "gpu_retry": {**config["gpu_retry"], "attempt": 2}}


def test_requeue_keeps_chain_index_and_resume(monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]) -> None:
    _work, script = job
    fake = FakeKaggle(script.read_text(encoding="utf-8"))
    monkeypatch.setattr(bootstrap, "rpc", fake)
    resume = {"session_id": 9, "notebook": NOTEBOOK, "version": 3, "image": IMAGE, "files": {"a": "b"}}
    config = _retry_config(chain=True, resume=resume)
    config["chain"] = {**config["chain"], "index": 2}
    result = bootstrap.requeue(config, str(script))
    assert result["ok"] and result["index"] == 2 and result["total"] == 3
    nxt = _config_of(fake.saved[0]["text"])
    assert nxt["chain"] == config["chain"] and nxt["resume"] == resume


def test_requeue_refuses_and_says_why(monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]) -> None:
    _work, script = job
    fake = FakeKaggle(script.read_text(encoding="utf-8"), quota_used="107900s")
    monkeypatch.setattr(bootstrap, "rpc", fake)
    cases = [
        (_retry_config(attempt=3, most=2), "retries used up"),
        (_retry_config(most=0), "re-queue is off"),
        ({k: v for k, v in _retry_config().items() if k != "push"}, "internet"),
        (_retry_config(), "GPU quota"),
    ]
    for config, words in cases:
        result = bootstrap.requeue(config, str(script))
        assert not result["ok"] and words in result["reason"] and result["retry"], (words, result)
    monkeypatch.delenv("KAGGLE_API_V1_TOKEN")
    result = bootstrap.requeue(_retry_config(), str(script))
    assert not result["ok"] and "token" in result["reason"]
    assert not fake.saved


def test_requeue_after_a_network_error_never_pushes_twice(
    monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]
) -> None:
    _work, script = job
    fake = FakeKaggle(script.read_text(encoding="utf-8"))
    fake.save_failures.append(bootstrap._Transient("connection reset"))  # the push landed, the answer was lost
    monkeypatch.setattr(bootstrap, "rpc", fake)
    result = bootstrap.requeue(_retry_config(), str(script))
    assert result["ok"] and result["version"] == 6 and len(fake.saved) == 1


def test_wait_for_previous(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bootstrap.time, "sleep", lambda _s: None)
    answers = iter([{"status": "RUNNING"}, {"status": "RUNNING"}, {"status": "COMPLETE"}])
    monkeypatch.setattr(bootstrap, "rpc", lambda *a, **k: next(answers))
    bootstrap.wait_for_previous(NOTEBOOK, 4, "t")
    monkeypatch.setattr(bootstrap, "rpc", lambda *a, **k: {"status": "ERROR"})
    with pytest.raises(RuntimeError, match="ended ERROR"):
        bootstrap.wait_for_previous(NOTEBOOK, 4, "t")
    monkeypatch.setattr(bootstrap, "rpc", lambda *a, **k: {"status": "RUNNING"})
    with pytest.raises(RuntimeError, match="still RUNNING"):
        bootstrap.wait_for_previous(NOTEBOOK, 4, "t", timeout_s=-1)


# -- the client's view of a chain ---------------------------------------------------------------------------------


def test_chain_notices() -> None:
    def ev(kind: str, **data: Any) -> Event:
        return Event(kind, {"v": 1, "type": kind, **data})

    ok = chain_notices(ev("handoff", ok=True, index=2, total=3, version=6))
    assert ok == [("info", "time limit reached; the job started chain run 2/3 (version 6)")]
    failed = chain_notices(ev("handoff", ok=False, index=2, total=3, reason="RuntimeError: busy"))
    assert failed[0][0] == "warn" and "busy" in failed[0][1]
    changed = chain_notices(ev("resumed", from_session=1, files=["a"], image_from="x" * 20, image_to="y" * 20))
    assert [level for level, _ in changed] == ["info", "warn"]
    assert chain_notices(ev("sample")) == []
    secrets = chain_notices(ev("secrets", loaded=["A"], missing=["B"], errors={"B": "RuntimeError: No user secrets"}))
    assert secrets[0] == ("info", "secrets: A")
    assert "secrets not found: B" in secrets[1][1] and "Add-ons > Secrets" in secrets[1][1]
    assert secrets[2] == ("warn", "  B: Kaggle answered RuntimeError: No user secrets")
    broken = chain_notices(ev("secrets", loaded=[], missing=["B"], client_error="ImportError: x"))
    assert broken == [("warn", "Kaggle's secrets client did not load (ImportError: x); secrets not set")]


def _record(**overrides: Any) -> Any:
    from kgpu.runs import RunRecord

    fields: dict[str, Any] = {
        "run_id": "20261219-000000-aaaa",
        "notebook": NOTEBOOK,
        "version": 4,
        "entry": "train.py",
        "args": [],
        "gpu": True,
        "launch": "torchrun",
        "nproc": 2,
        "launch_reason": "DDP",
        "time_limit_s": 3600,
        "bundle_sha256": "0" * 64,
        "bundle_files": {},
        "chain_total": 3,
    }
    return RunRecord(**{**fields, **overrides})


class FakeClient:
    """kgpu.kaggle_client.Kaggle's status/log surface, over scripted versions."""

    def __init__(self, logs: dict[int, list[str]], states: dict[int, str]) -> None:
        self.logs, self.states = logs, states
        self.log_reads: list[int] = []

    def status(self, ref: Any, version: int) -> tuple[str, str]:
        return self.states[version], ""

    def stream_logs(self, ref: Any, version: int) -> Any:
        from kgpu.kaggle_client import LogLine

        self.log_reads.append(version)
        for i, text in enumerate(self.logs.get(version, [])):
            yield LogLine(i, "stdout", text, None)


def _event_line(kind: str, **data: Any) -> str:
    return protocol.EVENT_PREFIX + json.dumps({"v": 1, "type": kind, "t": 0, **data})


def test_latest_link_walks_a_detached_chain(tmp_path: Path) -> None:
    from kgpu.config import Settings
    from kgpu.runs import RunStore, latest_link

    store = RunStore(tmp_path, Settings())
    first = _record()
    store.save(first)
    logs = {
        4: [
            _event_line("session", session_id=11, env={"KAGGLE_DOCKER_IMAGE": IMAGE}),
            _event_line("handoff", ok=True, index=2, total=3, run_id="20261219-010000-bbbb", version=6, files={}),
            _event_line("done", exit=0, time_limit_reached=True),
        ],
        6: [_event_line("session", session_id=12)],
    }
    client = FakeClient(logs, {4: "COMPLETE", 6: "RUNNING"})
    newest = latest_link(client, store, store.find(None))  # type: ignore[arg-type]
    assert (newest.run_id, newest.version, newest.chain_index, newest.chain_parent) == (
        "20261219-010000-bbbb",
        6,
        2,
        first.run_id,
    )
    assert newest.state == "RUNNING" and newest.session_id is None and newest.history[0]["by_run"] == first.run_id
    saved_first = store.find(first.run_id)
    assert saved_first.successor == newest.run_id and saved_first.image == IMAGE and saved_first.log_read
    assert saved_first.state == "COMPLETE"  # replaying its log (session event) must not make it RUNNING again
    # second walk: no log is read again, the running link is the answer
    client.log_reads.clear()
    assert latest_link(client, store, store.find(first.run_id)).run_id == newest.run_id  # type: ignore[arg-type]
    assert client.log_reads == []


def test_latest_link_stops_at_a_failed_handoff(tmp_path: Path) -> None:
    from kgpu.config import Settings
    from kgpu.runs import RunStore, latest_link

    store = RunStore(tmp_path, Settings())
    store.save(_record())
    logs = {4: [_event_line("handoff", ok=False, index=2, total=3, reason="RuntimeError: busy")]}
    newest = latest_link(FakeClient(logs, {4: "COMPLETE"}), store, store.find(None))  # type: ignore[arg-type]
    assert newest.version == 4 and newest.successor is None and newest.handoff["reason"] == "RuntimeError: busy"
    assert newest.log_read


class _Login:
    username = "alice"

    from kgpu.kaggle_client import Kaggle

    save_fields = staticmethod(Kaggle.save_fields)


def test_prepare_and_client_side_next_link(tmp_path: Path) -> None:
    from kgpu.config import Settings
    from kgpu.errors import UsageError
    from kgpu.runs import next_link, prepare, stage

    (tmp_path / "train.py").write_text("print('hi')\n")
    settings = Settings(time_limit_s=3600, notebook="kgpu-demo")
    prepared = prepare(_Login(), tmp_path, tmp_path / "train.py", [], 0, settings, chain=3)  # type: ignore[arg-type]
    assert prepared.script == "" and "push" not in prepared.config  # offline until staged
    prepared = stage(_Login(), prepared, settings, lambda _m: None)  # type: ignore[arg-type]
    assert not (tmp_path / ".kgpu").exists()  # nothing to upload, nothing cached
    chain, push = prepared.config["chain"], prepared.config["push"]
    assert chain["index"] == 1 and chain["total"] == 3 and chain["min_quota_s"] == settings.min_quota_s
    assert "push" not in chain and push["slug"] == NOTEBOOK and push["sessionTimeoutSeconds"] == 3600
    assert "text" not in push and _config_of(prepared.script)["chain"] == chain
    assert _config_of(prepared.script)["push"] == push

    previous = _record(version=4, session_id=11, image=IMAGE, chain_index=1)
    nxt = next_link(prepared, previous, {"checkpoints/ckpt-000000191.pt": "f" * 64})
    resume = _config_of(nxt.script)["resume"]
    assert resume == {
        "session_id": 11,
        "notebook": NOTEBOOK,
        "version": 4,
        "image": IMAGE,
        "files": {"checkpoints/ckpt-000000191.pt": "f" * 64},
    }
    assert _config_of(nxt.script)["chain"]["index"] == 2 and nxt.run_id != prepared.run_id

    with pytest.raises(UsageError, match="internet"):
        prepare(_Login(), tmp_path, tmp_path / "train.py", [], 0, Settings(internet=False), chain=2)  # type: ignore[arg-type]


def _staged(tmp_path: Path, gpus: int, settings: Any) -> Any:
    from kgpu.runs import prepare, stage

    (tmp_path / "train.py").write_text("print('hi')\n")
    prepared = prepare(_Login(), tmp_path, tmp_path / "train.py", [], gpus, settings)  # type: ignore[arg-type]
    return stage(_Login(), prepared, settings, lambda _m: None)  # type: ignore[arg-type]


def test_gpu_run_config_carries_retry_and_push(tmp_path: Path) -> None:
    from kgpu.config import Settings

    config = _staged(tmp_path, 1, Settings(notebook="kgpu-demo")).config
    assert config["gpu"] is True and config["gpu_retry"] == {"attempt": 1, "max": 2, "min_quota_s": 600}
    assert config["push"]["enableGpu"] is True and _config_of(_staged(tmp_path, 1, Settings()).script)["gpu"]
    assert "push" not in _staged(tmp_path, 1, Settings(gpu_retries=0)).config
    offline = _staged(tmp_path, 1, Settings(internet=False)).config
    assert offline["gpu_retry"]["max"] == 0 and "push" not in offline
    cpu = _staged(tmp_path, 0, Settings()).config
    assert cpu["gpu"] is False and "gpu_retry" not in cpu and "push" not in cpu


def test_parallel_variants_turn_retries_off(tmp_path: Path) -> None:
    from kgpu.config import Settings
    from kgpu.runs import variant

    staged = _staged(tmp_path, 1, Settings(notebook="kgpu-demo"))
    one = variant(staged, ["--lr", "1e-3"])
    assert one.config["gpu_retry"]["max"] == 0 and "push" not in one.config
    assert _config_of(one.script)["gpu_retry"]["max"] == 0


def test_attached_chain_reports_its_total_gpu_quota(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from kgpu import cli
    from kgpu.config import Settings
    from kgpu.runs import RunStore

    store = RunStore(tmp_path, Settings())
    first = _record(state="COMPLETE", session_id=1, session_s=3600.0, successor="20261219-010000-bbbb")
    second = _record(run_id="20261219-010000-bbbb", version=6, chain_index=2, chain_total=2)
    first.chain_total = 2
    store.save(first)
    store.save(second)

    def fake_follow(kaggle: Any, store_: Any, record: Any, *rest: Any) -> tuple[int, None]:
        record.exit_code = 0
        if record.run_id == second.run_id:
            record.state, record.session_id, record.session_s = "COMPLETE", 2, 252.0
        return 0, None

    monkeypatch.setattr(cli, "_follow_to_end", fake_follow)

    class Rep:
        def __init__(self) -> None:
            self.results: list[dict[str, Any]] = []

        def info(self, message: str) -> None: ...

        def result(self, data: dict[str, Any]) -> None:
            self.results.append(data)

    rep = Rep()
    assert cli._follow_chain(None, store, first, rep, tmp_path, Settings()) == 0  # type: ignore[arg-type]
    assert rep.results == [{"chain_runs": "1-2 of 2", "chain_gpu_quota_used": cli._fmt_hours(3852.0)}]


def test_gpu_time_is_unknown_rather_than_guessed() -> None:
    from kgpu.runs import total_gpu_time

    ended = {"state": "COMPLETE", "session_id": 1}
    assert _record(**ended, session_s=100.0).gpu_time_s == 100.0
    assert _record(**ended, session_s=100.0, gpu=False).gpu_time_s is None  # a CPU run uses none
    assert _record(state="RUNNING", session_id=1, session_s=50.0).gpu_time_s is None  # more to come
    assert _record(**ended).gpu_time_s is None  # its log was not read
    assert _record(state="CANCEL_ACKNOWLEDGED").gpu_time_s == 0.0  # never started
    known = _record(**ended, session_s=100.0)
    assert total_gpu_time([known, known]) == 200.0
    assert total_gpu_time([known, _record(**ended)]) is None and total_gpu_time([]) is None


def test_smoke_verdict() -> None:
    from kgpu.runs import smoke_verdict

    done = {"at": "t", "what": "done", "seconds": 12.0}
    ok, why = smoke_verdict(_record(state="COMPLETE", exit_code=0, history=[done]), "")
    assert ok and "finished" in why and "12 s" in why
    ok, why = smoke_verdict(_record(state="COMPLETE", exit_code=0, time_limit_reached=True), "")
    assert ok and "time limit" in why
    gpu_only = "Traceback ...\nAssertionError: Torch not compiled with CUDA enabled\n"
    ok, why = smoke_verdict(_record(state="ERROR", exit_code=1), gpu_only)
    assert ok and "first GPU-only step" in why
    bf16 = "ValueError: Your setup doesn't support bf16/gpu. You need to assign use_cpu if you want to train on CPU.\n"
    assert smoke_verdict(_record(state="ERROR", exit_code=1), bf16)[0]  # bf16=True: says nothing about the GPU run
    stopped = _record(state="ERROR", exit_code=-15, deadline_signal_sent=True)
    ok, why = smoke_verdict(stopped, "downloading...\n")
    assert ok and "did not finish" in why
    assert not smoke_verdict(stopped, "Traceback (most recent call last):\nKeyError: 'x'\n")[0]
    ok, why = smoke_verdict(_record(state="ERROR", exit_code=1), "ModuleNotFoundError: No module named 'foo'")
    assert not ok and "would also stop" in why


def test_parallel_variants_and_waiting_for_a_gpu_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from kgpu import runs
    from kgpu.config import Settings
    from kgpu.errors import GpuSlotsBusyError

    (tmp_path / "train.py").write_text("print('hi')\n")
    settings = Settings(notebook="kgpu-demo")
    prepared = runs.prepare(_Login(), tmp_path, tmp_path / "train.py", ["--epochs", "2"], 0, settings)  # type: ignore[arg-type]
    prepared = runs.stage(_Login(), prepared, settings, lambda _m: None)  # type: ignore[arg-type]
    a, b = runs.variant(prepared, ["--lr", "1e-3"]), runs.variant(prepared, ["--lr", "3e-4"])
    assert a.run_id != b.run_id != prepared.run_id
    assert _config_of(a.script)["args"] == ["--epochs", "2", "--lr", "1e-3"] and a.args == _config_of(a.script)["args"]
    assert _config_of(b.script)["run_id"] == b.run_id and prepared.config["args"] == ["--epochs", "2"]

    calls: list[str] = []

    def fake_submit(kaggle: Any, store: Any, prep: Any, s: Any) -> str:
        calls.append("try")
        if len(calls) < 3:
            raise GpuSlotsBusyError("busy")
        return "record"

    monkeypatch.setattr(runs, "submit", fake_submit)
    waits: list[int] = []
    assert runs.submit_when_free(None, None, a, settings, lambda: waits.append(1), poll_s=0) == "record"  # type: ignore[arg-type]
    assert calls == ["try"] * 3 and waits == [1]  # told once, asked again until a session was free


def test_parallel_argument_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kgpu import cli
    from kgpu.errors import UsageError

    (tmp_path / "train.py").write_text("print(1)\n")
    monkeypatch.chdir(tmp_path)
    for argv, words in (
        (["run", "train.py", "--parallel", "--lr 1"], "two or more"),
        (["run", "train.py", "--parallel", "a", "--parallel", "b", "--chain", "2"], "--chain"),
        (["run", "train.py", "--parallel", "a", "--parallel", "b", "--smoke"], "--smoke"),
    ):
        args = cli.build_parser().parse_args(argv)
        args.script_args = []
        with pytest.raises(UsageError, match=words):
            cli.cmd_run(args)


# -- the client's view of a GPU retry -----------------------------------------------------------------------------


def test_old_records_load_with_retry_defaults(tmp_path: Path) -> None:
    from dataclasses import asdict

    from kgpu.config import Settings
    from kgpu.runs import RunStore

    store = RunStore(tmp_path, Settings())
    data = asdict(_record())
    for key in ("gpu_attempt", "gpu_retries", "no_gpu"):
        data.pop(key)
    store.dir.mkdir(parents=True)
    store.record_path(data["run_id"]).write_text(json.dumps(data), encoding="utf-8")
    loaded = store.find(None)
    assert (loaded.gpu_attempt, loaded.gpu_retries, loaded.no_gpu) == (1, 0, None)


def test_latest_link_follows_a_gpu_retry(tmp_path: Path) -> None:
    from kgpu.config import Settings
    from kgpu.runs import RunStore, latest_link

    store = RunStore(tmp_path, Settings())
    first = _record(chain_total=1, gpu_retries=2, launch="python", nproc=1)
    store.save(first)
    logs = {
        4: [
            _event_line("session", session_id=11, gpus=[]),
            _event_line("no_gpu", needed=1, found=0, action="stop", attempt=1, max=2),
            _event_line("handoff", ok=True, retry=True, attempt=2, max=2, run_id="20261221-010000-bbbb", version=6),
            _event_line("done", exit=1, no_gpu=True),
        ],
        6: [_event_line("session", session_id=12)],
    }
    newest = latest_link(FakeClient(logs, {4: "ERROR", 6: "QUEUED"}), store, store.find(None))  # type: ignore[arg-type]
    assert (newest.run_id, newest.version, newest.gpu_attempt) == ("20261221-010000-bbbb", 6, 2)
    assert newest.chain_index == 1 and newest.chain_parent is None and newest.no_gpu is None
    assert newest.history[0]["retry_of"] == first.run_id
    saved_first = store.find(first.run_id)
    assert saved_first.no_gpu == {"needed": 1, "found": 0, "action": "stop", "attempt": 1, "max": 2}
    assert saved_first.successor == newest.run_id


def test_a_finished_attached_gpu_run_is_not_read_again(tmp_path: Path) -> None:
    from kgpu.config import Settings
    from kgpu.runs import RunStore, latest_link

    store = RunStore(tmp_path, Settings())
    store.save(_record(chain_total=1, gpu_retries=2, session_id=11, state="COMPLETE", exit_code=0))  # followed
    client = FakeClient({}, {4: "COMPLETE"})
    assert latest_link(client, store, store.find(None)).version == 4  # type: ignore[arg-type]
    assert client.log_reads == []


def test_follow_links_returns_5_when_retries_run_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from kgpu import cli
    from kgpu.config import Settings
    from kgpu.runs import RunStore

    store = RunStore(tmp_path, Settings())
    last = _record(chain_total=1, gpu_retries=2, gpu_attempt=3, no_gpu={"needed": 1, "found": 0, "action": "stop"})
    store.save(last)
    monkeypatch.setattr(cli, "_follow_to_end", lambda *a, **k: (1, None))

    class Rep:
        def __init__(self) -> None:
            self.warnings: list[str] = []

        def info(self, message: str) -> None: ...

        def warn(self, message: str) -> None:
            self.warnings.append(message)

        def result(self, data: dict[str, Any]) -> None: ...

    rep = Rep()
    assert cli._follow_chain(None, store, last, rep, tmp_path, Settings()) == 5  # type: ignore[arg-type]
    assert rep.warnings == ["Kaggle gave no GPU after 3 attempt(s); try again later, or use --gpus 0 for a CPU run"]


def test_a_project_just_over_the_limit_with_the_push_spec_goes_up_as_a_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from kgpu import packing, runs
    from kgpu.config import Settings
    from kgpu.packing import utf16_units

    settings = Settings(notebook="kgpu-demo")
    inline = _staged(tmp_path, 1, settings)
    assert inline.config["code"]["kind"] == "inline" and "push" in inline.config
    # a limit that the script fits under without the push spec, but not with it (the push spec counts too)
    monkeypatch.setattr(packing, "KAGGLE_SCRIPT_LIMIT", utf16_units(inline.script) + runs.CHAIN_CONFIG_HEADROOM - 1)
    monkeypatch.setattr(runs, "upload_code", lambda *a: ("alice/kgpu-demo-code", "code.zip"))
    staged = _staged(tmp_path, 1, settings)
    assert staged.config["code"]["kind"] == "dataset"
    assert "alice/kgpu-demo-code" in staged.config["push"]["datasetDataSources"]


def test_a_retry_is_still_found_when_the_client_stopped_reading_after_the_session_event() -> None:
    # detached or `kgpu stop` mid-follow: session seen, no_gpu and done not yet
    cut_short = _record(chain_total=1, gpu_retries=2, session_id=11, state="ERROR")
    assert cut_short.may_have_successor
    assert not _record(chain_total=1, gpu_retries=2, session_id=11, state="ERROR", exit_code=0).may_have_successor


def test_status_of_a_dead_attempt_shows_its_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from kgpu import cli
    from kgpu.config import Settings
    from kgpu.runs import RunStore

    (tmp_path / "kgpu.toml").write_text("")
    store = RunStore(tmp_path, Settings())
    no_gpu = {"needed": 1, "found": 0, "action": "stop", "attempt": 1, "max": 2}
    handoff = {"ok": True, "retry": True, "attempt": 2, "max": 2, "run_id": "20261221-010000-bbbb", "version": 6}
    first = _record(chain_total=1, gpu_retries=2, state="ERROR", exit_code=1, no_gpu=no_gpu, log_read=True,
                    successor=handoff["run_id"], handoff=handoff)  # fmt: skip
    store.save(first)
    store.add_successor(first)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: FakeClient({}, {6: "QUEUED"}))
    assert cli.main(["status", first.run_id, "--plain"]) == 0
    out = capsys.readouterr().out
    assert "run: 20261221-010000-bbbb" in out and "state: QUEUED" in out and "gpu_attempt: 2 of 3" in out, out
    assert "chain_stopped" not in out


def test_follow_links_names_why_a_run_was_not_queued_again(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from kgpu import cli
    from kgpu.config import Settings
    from kgpu.runs import RunStore

    store = RunStore(tmp_path, Settings())
    reason = "RuntimeError: only 4 min of GPU quota left"
    refused = {"ok": False, "retry": True, "attempt": 2, "max": 2, "reason": reason}
    last = _record(chain_total=1, gpu_retries=2, no_gpu={"needed": 1, "found": 0, "action": "stop"}, handoff=refused)
    store.save(last)
    monkeypatch.setattr(cli, "_follow_to_end", lambda *a, **k: (1, None))

    class Rep:
        def __init__(self) -> None:
            self.warnings: list[str] = []

        def info(self, message: str) -> None: ...

        def warn(self, message: str) -> None:
            self.warnings.append(message)

        def result(self, data: dict[str, Any]) -> None: ...

    rep = Rep()
    assert cli._follow_chain(None, store, last, rep, tmp_path, Settings()) == 5  # type: ignore[arg-type]
    assert rep.warnings == [
        "Kaggle started this session without a GPU and kgpu did not queue it again (RuntimeError: only 4 min of GPU "
        "quota left); try again later, or use --gpus 0 for a CPU run"
    ]


def test_a_push_answer_without_a_version_number_is_looked_up(
    monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]
) -> None:
    _work, script = job

    class Terse(FakeKaggle):
        def __call__(self, method: str, body: dict[str, Any], token: str, attempts: int = 5) -> dict[str, Any]:
            answer = super().__call__(method, body, token, attempts)
            return {} if method == protocol.KaggleJobApi.SAVE_KERNEL else answer

    fake = Terse(script.read_text(encoding="utf-8"))
    monkeypatch.setattr(bootstrap, "rpc", fake)
    result = bootstrap.requeue(_retry_config(), str(script))
    assert result["ok"] and result["version"] == 6, result


def test_sweep_needs_both_gpus() -> None:
    sweep = {"gpu": True, "launch": "sweep", "nproc": 2}
    assert bootstrap.gpus_needed(sweep) == 2
    assert [bootstrap.gpu_verdict(sweep, n) for n in (0, 1, 2)] == ["stop", "stop", "ok"]
    cpu = {"gpu": False, "launch": "sweep", "nproc": 2}
    assert bootstrap.gpus_needed(cpu) == 0 and bootstrap.gpu_verdict(cpu, 0) == "ok"


def test_sweep_requeue_keeps_the_sweep_block(monkeypatch: pytest.MonkeyPatch, job: tuple[Path, Path]) -> None:
    _work, script = job
    fake = FakeKaggle(script.read_text(encoding="utf-8"))
    monkeypatch.setattr(bootstrap, "rpc", fake)
    sweep_block = {"experiments": [{"name": "a", "args": [], "dir": "experiments/a", "gpu": 0}]}
    config = {**_retry_config(), "launch": "sweep", "nproc": 2, "sweep": sweep_block}
    result = bootstrap.requeue(config, str(script))
    assert result["ok"] and result["attempt"] == 2, result
    (body,) = fake.saved
    nxt = _config_of(body["text"])
    assert nxt["sweep"] == sweep_block and nxt["launch"] == "sweep" and nxt["nproc"] == 2
    assert nxt == {**config, "run_id": result["run_id"], "gpu_retry": {**config["gpu_retry"], "attempt": 2}}
