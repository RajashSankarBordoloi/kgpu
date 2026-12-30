"""--accelerator: a GPU that a competition lends. Kaggle accepts any name and gives 2x T4 for one it does not honour
(seen 2026-12-18 with five real names and a made-up one), so what arrived is checked in the job. How many GPUs such a
machine has and how fast it uses quota is not known: kgpu must not need it, and must not claim it."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console
from test_bootstrap import _guard_job, _stub_run
from test_overview import IDS, NOW, _add, _event, _text
from test_sweep_run import _sweep_job

from kgpu import cli, overview, parser, runs, screens, style
from kgpu.config import Settings, load_settings
from kgpu.dashboard import JsonReporter, PlainReporter, RichReporter, chain_notices
from kgpu.diagnose import Diagnoser
from kgpu.errors import UsageError
from kgpu.events import Event, parse_event
from kgpu.job import bootstrap
from kgpu.kaggle_client import Kaggle
from kgpu.kaggle_types import KernelRef, PushSpec
from kgpu.launch import plan_launch, plan_sweep
from kgpu.sweep import Experiment, SweepFile

LENT = "NvidiaRtxPro6000"
COMPETITION = "competition:some-prize"
RTX = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
DDP = "import torch.distributed as dist\ndist.init_process_group('nccl')\n"
SWEEP = SweepFile("train.py", (Experiment("a", ()), Experiment("b", ()), Experiment("c", ())))


class _Login:
    username = "alice"
    save_fields = staticmethod(Kaggle.save_fields)


def _prepare(root: Path, code: str = "print('x')\n", gpus: int | None = None, **settings: Any) -> runs.Prepared:
    (root / "train.py").write_text(code, encoding="utf-8")
    given = Settings(**{"accelerator": LENT, "data": (COMPETITION,), "internet": False, **settings})
    return runs.prepare(_Login(), root, root / "train.py", [], gpus, given)  # type: ignore[arg-type]


def _gpus(count: int, name: str = RTX) -> list[dict[str, Any]]:
    return [{"index": i, "name": name, "mem_total_mib": 97887.0} for i in range(count)]


# -- the setting --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["NvidiaTeslaT4", "nvidiateslat4", "T4", "t4x2", "", " "])
def test_a_t4_by_any_name_is_the_normal_run(tmp_path: Path, name: str) -> None:
    assert load_settings(tmp_path, {"accelerator": name}).accelerator is None


@pytest.mark.parametrize(
    ("name", "said"),
    [("TpuV6E8", "GPU"), ("tpuv5e8", "GPU"), ("Nvidia L4", "name"), ("L4;x", "name"), ("--time", "name")],
)
def test_what_cannot_be_a_gpu_name_is_refused(tmp_path: Path, name: str, said: str) -> None:
    with pytest.raises(UsageError, match=said):
        load_settings(tmp_path, {"accelerator": name})


def test_file_and_environment_give_it_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "kgpu.toml").write_text(f'accelerator = "{LENT}"\n')
    assert load_settings(tmp_path).accelerator == LENT
    assert load_settings(tmp_path, {"accelerator": "NvidiaL4"}).accelerator == "NvidiaL4"
    monkeypatch.setenv("KGPU_ACCELERATOR", "")
    assert load_settings(tmp_path).accelerator is None  # switched off for one command


# -- what is asked of Kaggle ---------------------------------------------------------------------------------------


def test_the_request_names_the_gpu() -> None:
    ref = KernelRef("alice", "kgpu-x")
    asked = {gpu: Kaggle.save_request(PushSpec(ref, "", gpu, accelerator=LENT)).machine_shape for gpu in (True, False)}
    assert asked[True] == LENT and not asked[False]
    assert Kaggle.save_request(PushSpec(ref, "", True)).machine_shape == "NvidiaTeslaT4"


def test_the_jobs_own_new_try_asks_for_the_same_gpu(tmp_path: Path) -> None:
    settings = {"accelerator": LENT, "data": (COMPETITION,), "internet": True}
    prepared = _prepare(tmp_path, **settings)
    spec = runs.push_spec(prepared.ref, "", prepared.plan, Settings(**settings))
    assert Kaggle.save_fields(spec)["machineShape"] == LENT and prepared.config["accelerator"] == LENT


def test_a_normal_run_is_sent_as_before(tmp_path: Path) -> None:
    config = _prepare(tmp_path, DDP, accelerator=None, data=(), internet=True).config
    assert not {"accelerator", "offline"} & config.keys() and config["nproc"] == 2


@pytest.mark.parametrize("data", [(), ("owner/dataset",)])
def test_without_a_competition_nothing_is_sent(tmp_path: Path, data: tuple[str, ...]) -> None:
    with pytest.raises(UsageError, match="competition") as refused:
        _prepare(tmp_path, data=data)
    assert "--data competition:NAME" in (refused.value.hint or "") and "banned" in (refused.value.hint or "")


def test_a_cpu_run_does_not_need_a_competition(tmp_path: Path) -> None:
    prepared = _prepare(tmp_path, gpus=0, data=())
    assert not prepared.plan.gpu and prepared.plan.accelerator is None and "accelerator" not in prepared.config


def test_gpus_two_means_the_two_t4s(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="--gpus 2"):
        _prepare(tmp_path, gpus=2)
    assert _prepare(tmp_path, DDP, gpus=1).plan.launch == "python"


def test_internet_is_warned_about(tmp_path: Path) -> None:
    assert any("--no-internet" in text for text in _prepare(tmp_path, internet=True).warnings)
    assert not _prepare(tmp_path, internet=False).warnings
    assert not _prepare(tmp_path, internet=True, accelerator=None).warnings


# -- how many processes ---------------------------------------------------------------------------------------------


def test_the_plan_does_not_claim_a_number_of_gpus(tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text(DDP)
    (tmp_path / "map.py").write_text(
        "from transformers import AutoModelForCausalLM, Trainer\n"
        "AutoModelForCausalLM.from_pretrained('x', device_map='auto')\nTrainer()\n"
    )
    (tmp_path / "plain.py").write_text("print('x')\n")
    files = ("map.py", "plain.py", "train.py")
    ddp = plan_launch(tmp_path, files, None, "train.py", accelerator=LENT)
    assert (ddp.launch, ddp.nproc, ddp.accelerator) == ("torchrun", 0, LENT)
    plans = [ddp, plan_sweep(3, True, LENT), plan_launch(tmp_path, files, None, "train.py", "torchrun", LENT)]
    plans += [plan_launch(tmp_path, files, None, entry, accelerator=LENT) for entry in ("plain.py", "map.py")]
    for plan in plans:
        for words in (plan.reason, screens.gpus(plan)):
            assert not any(wrong in words for wrong in ("both", "T4", "two")), words
        assert screens.gpus(plan).startswith(LENT)
    cpu = plan_launch(tmp_path, files, 0, "train.py", accelerator=LENT)
    assert cpu.accelerator is None and plan_sweep(3, False, LENT).accelerator is None


@pytest.mark.parametrize("count", [1, 2, 4])
def test_torchrun_starts_one_process_on_each_gpu_there_is(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, count: int
) -> None:
    events, config = _guard_job(monkeypatch, tmp_path, 0, launch="torchrun", nproc=0, accelerator=LENT)
    monkeypatch.setattr(bootstrap, "gpus_static", lambda: _gpus(count))
    _stub_run(monkeypatch, [])
    ran: list[list[str]] = []

    def child(config: dict[str, Any], *_: Any) -> tuple[int, bool]:
        ran.append(bootstrap.child_command(config))
        return 0, False

    monkeypatch.setattr(bootstrap, "run_child", child)
    assert bootstrap.main(config, "", {}, "script.py") == 0
    assert f"--nproc-per-node={count}" in ran[0]
    assert "no_gpu" not in dict(events) and dict(events)["session"]["asked"] == LENT
    manifest = json.loads((tmp_path / "kgpu_manifest.json").read_text(encoding="utf-8"))
    assert manifest["accelerator"] == LENT and len(manifest["gpus"]) == count


@pytest.mark.parametrize("count", [1, 4])
def test_a_sweep_runs_one_experiment_on_each_gpu_there_is(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, count: int
) -> None:
    (tmp_path / "train.py").write_text("print('x')\n", encoding="utf-8")
    _events, config = _sweep_job(monkeypatch, tmp_path, gpus=0)
    config.update(nproc=0, accelerator=LENT)
    monkeypatch.setattr(bootstrap, "gpus_static", lambda: _gpus(count))
    slots: list[int] = []

    def queue(items: list[Any], at_once: int, *_: Any) -> dict[str, Any]:
        slots.append(at_once)
        return {item.name: bootstrap.Outcome(0) for item in items}

    monkeypatch.setattr(bootstrap, "run_queue", queue)
    assert bootstrap.main(config, "", {}, "script.py") == 0 and slots == [count]


def test_one_process_on_one_lent_gpu_is_no_reason_to_warn() -> None:
    one = {"gpu": True, "launch": "python", "nproc": 1}
    assert bootstrap.gpu_verdict({**one, "accelerator": LENT}, 1) == "ok"
    assert bootstrap.gpu_verdict(one, 1) == "warn"
    for launch in ("torchrun", "sweep"):
        lent = {"gpu": True, "launch": launch, "nproc": 0, "accelerator": LENT}
        assert [bootstrap.gpu_verdict(lent, n) for n in (0, 1, 4)] == ["stop", "ok", "ok"]


# -- T4s instead of the GPU asked for ------------------------------------------------------------------------------


def test_t4s_instead_stop_the_run_before_anything_starts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events, config = _guard_job(monkeypatch, tmp_path, gpus=2, accelerator=LENT)
    for step in ("requeue", "unpack", "install_runtime", "install_dependencies", "run_child", "handoff"):
        monkeypatch.setattr(bootstrap, step, lambda *a, _s=step, **k: pytest.fail(f"{_s} ran on the wrong GPU"))
    assert bootstrap.main(config, "", {}, "script.py") == 1
    found = dict(events)
    assert found["no_gpu"] == {
        "needed": 1, "found": 2, "action": "stop", "attempt": 1, "max": 2, "asked": LENT, "got": "2x Tesla T4",
    }  # fmt: skip
    assert "handoff" not in found and found["done"]["exit"] == 1 and found["done"]["no_gpu"] is True


def test_no_gpu_at_all_is_tried_again_as_always(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events, config = _guard_job(monkeypatch, tmp_path, gpus=0, accelerator=LENT)
    monkeypatch.setattr(bootstrap, "requeue", lambda config, path: {"ok": True, "retry": True})
    assert bootstrap.main(config, "", {}, "script.py") == 1
    assert "asked" not in dict(events)["no_gpu"] and dict(events)["handoff"]["ok"]


def test_only_t4s_are_taken_for_the_wrong_gpu() -> None:
    """The names nvidia-smi gives for lent GPUs were never seen: a guess here would stop a good run."""
    config = {"gpu": True, "accelerator": "NvidiaH100"}
    for name in (RTX, "NVIDIA H100 80GB HBM3", "NVIDIA L4", "NVIDIA A100-SXM4-40GB", "NVIDIA T400"):
        assert bootstrap.wrong_gpus(config, _gpus(1, name)) == "", name
    assert bootstrap.wrong_gpus(config, _gpus(2, "Tesla T4")) == "2x Tesla T4"
    assert bootstrap.wrong_gpus(config, []) == "" and bootstrap.wrong_gpus({"gpu": True}, _gpus(2, "Tesla T4")) == ""


WRONG = {"needed": 1, "found": 2, "action": "stop", "attempt": 1, "max": 2, "asked": LENT, "got": "2x Tesla T4"}


@pytest.fixture
def store(tmp_path: Path) -> runs.RunStore:
    return runs.RunStore(tmp_path, Settings())


def _lent(store: runs.RunStore, run_id: str = IDS[0], log: str = "", **fields: Any) -> runs.RunRecord:
    day = run_id[6:8]
    history = [
        {"at": f"2026-12-{day}T12:00:00+00:00", "what": "pushed", "accelerator": LENT},
        {"at": f"2026-12-{day}T12:01:00+00:00", "what": "session", "gpus": _gpus(1)},
        {"what": "done", "seconds": 200},
    ]
    return _add(store, run_id, log, **{"history": history, **fields})


def test_the_end_says_which_gpu_came_and_what_to_check(store: runs.RunStore) -> None:
    record = _lent(store, state="ERROR", exit_code=1, no_gpu=WRONG)
    text = _text(screens.end(store, record, style.SYMBOLS, 80))
    assert f"Run 1 got 2x Tesla T4, not {LENT}" in text and "Your program did not start." in text
    assert "joined" in text and "--no-internet" in text and "0.06 GPU hours" in text  # T4 hours: their rate is known
    assert overview.why(record, "") == f"Kaggle gave 2x Tesla T4, not {LENT}"
    assert max(map(len, text.splitlines())) <= 80
    table = _text(overview.table(store, [record], style.SYMBOLS, NOW, 80))
    assert "not the GPU asked for" in table and "0.06?" not in table
    assert not record.may_have_successor  # the job does not try again, so there is nothing to look for


def test_following_it_ends_with_the_code_for_no_gpu(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    record = _lent(store, state="ERROR", exit_code=1, no_gpu=WRONG)
    monkeypatch.setattr(cli, "_follow_to_end", lambda *a: (1, None))
    for reporter in (JsonReporter(), PlainReporter()):
        code, _ = cli._follow_links(None, store, record, reporter, store.root, Settings(), None)  # type: ignore[arg-type]
        assert code == 5
    said = capsys.readouterr()
    assert "without a GPU" not in said.out + said.err and "joined" in said.out


def test_the_notice_while_it_runs() -> None:
    [(level, text)] = chain_notices(Event("no_gpu", {"type": "no_gpu", **WRONG}))
    assert level == "warn" and text == f"Kaggle gave 2x Tesla T4, not {LENT}"


def test_every_view_says_which_gpu_came() -> None:
    session = parse_event(_event("session", session_id=1, gpus=_gpus(1), asked=LENT).split("] ", 1)[1].strip())
    assert session is not None
    out, err = io.StringIO(), io.StringIO()
    PlainReporter(out=out, err=err).event(session)
    assert f"started on 1 {RTX} GPU" in out.getvalue() + err.getvalue()
    live, shown = RichReporter(), io.StringIO()
    live.err = live.console = Console(file=shown, width=100, force_terminal=True)
    live.event(session)
    live.close()
    assert RTX in shown.getvalue()


# -- the hours: never more than is known ---------------------------------------------------------------------------


def test_time_on_a_lent_gpu_is_not_called_gpu_hours(store: runs.RunStore) -> None:
    record = _lent(store)
    assert record.lent == LENT and record.gpu_time_s is None and runs.total_gpu_time([record]) is None
    end = _text(screens.end(store, record, style.SYMBOLS, 80))
    assert "0.06 h of machine time" in end and "0.06 GPU hours" not in end and "kgpu quota" in end
    page = _text(overview.details(store, record, style.SYMBOLS, NOW, 80))
    assert "0.06 h of machine time" in page and "kgpu quota" in page and RTX in " ".join(page.split())
    assert "0.06?" in _text(overview.table(store, [record], style.SYMBOLS, NOW, 80))
    never = _lent(store, IDS[1], state="CANCEL_ACKNOWLEDGED", session_id=None, session_s=None, exit_code=None)
    assert never.gpu_time_s == 0.0 and "no GPU time used" in _text(screens.end(store, never, style.SYMBOLS, 80))


def test_the_start_does_not_promise_a_cost(store: runs.RunStore, tmp_path: Path) -> None:
    record = _lent(store, state="PUSHED", quota_left_s=91656.0, time_limit_s=7200)
    text = _text(screens.start(record, 1, plan_sweep(3, True, LENT), "", "1 file", "", "outputs/1/", 80, 600))
    flat = " ".join(text.split())
    assert "at most 2 h of your" not in flat and "25.5 GPU hours left" in flat and "faster" in flat
    assert max(map(len, text.splitlines())) <= 80


def test_runs_explains_the_question_mark(
    store: runs.RunStore, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (store.root / "kgpu.toml").write_text("")
    monkeypatch.chdir(store.root)
    _add(store, IDS[0])
    assert cli.main(["runs", "--plain"]) == 0
    assert "?" not in capsys.readouterr().out
    _lent(store, IDS[1])
    assert cli.main(["runs", "--plain"]) == 0
    assert "?  time on a lent GPU" in capsys.readouterr().out


def test_json_says_what_is_known(store: runs.RunStore, capsys: pytest.CaptureFixture[str]) -> None:
    record = _lent(store)
    cli._report_end(JsonReporter(), store, record, None)
    answer = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert answer["gpu_quota_used"] is None and answer["accelerator"] == LENT and answer["session_seconds"] == 216.0
    assert cli._status(store, record)["accelerator"] == LENT
    cli._report_end(JsonReporter(), store, _add(store, IDS[2]), None)
    normal = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert normal["gpu_quota_used"] == "0.06 h" and "accelerator" not in normal and "session_seconds" not in normal


# -- runs are compared with runs on the same GPU --------------------------------------------------------------------


def test_the_gpu_is_kept_with_the_run_and_its_new_try(store: runs.RunStore) -> None:
    record = _lent(store, state="ERROR", exit_code=1)
    record.successor = IDS[1]
    record.handoff = {"ok": True, "retry": True, "attempt": 2, "max": 2, "version": 2, "run_id": IDS[1]}
    assert store.add_successor(record).accelerator == LENT and store.find("1").accelerator == LENT


def test_submit_notes_the_gpu_and_asks_for_it(tmp_path: Path) -> None:
    pushed: list[PushSpec] = []

    class Account(_Login):
        def push(self, spec: PushSpec) -> int:
            pushed.append(spec)
            return 1

        def quota(self) -> Any:
            left = SimpleNamespace(total_seconds=lambda: 90000.0)
            return SimpleNamespace(remaining=left, used=SimpleNamespace(total_seconds=lambda: 0.0))

    store = runs.RunStore(tmp_path, Settings())
    for accelerator in (LENT, None):
        prepared = _prepare(tmp_path, accelerator=accelerator)
        settings = Settings(accelerator=accelerator, data=(COMPETITION,), internet=False)
        prepared = runs.replace(prepared, script="x", sources={"competition": ["some-prize"]})
        assert runs.submit(Account(), store, prepared, settings).accelerator == accelerator  # type: ignore[arg-type]
    assert [spec.accelerator for spec in pushed] == [LENT, "NvidiaTeslaT4"]
    assert pushed[0].competition_sources == ["some-prize"] and pushed[0].internet is False


def test_times_and_waits_of_another_gpu_say_nothing(store: runs.RunStore, tmp_path: Path) -> None:
    prepared = _prepare(tmp_path)
    same = {"bundle_sha256": prepared.bundle.sha256, "inputs": []}
    _add(store, IDS[0], **same)
    assert runs.times_before(store, prepared) == []
    _lent(store, IDS[1], **same)
    assert len(runs.times_before(store, prepared)) == 1
    waiting = _add(store, IDS[2], state="QUEUED", session_id=None, exit_code=None)
    assert "waited" not in dict(overview._waiting(store, waiting, NOW))["Waiting"]  # the one that did had a lent GPU


def test_the_rest_of_a_sweep_runs_on_the_same_gpu(tmp_path: Path) -> None:
    from kgpu.rest import check_same_files

    (tmp_path / "train.py").write_text("print('x')\n")
    settings = Settings(accelerator=LENT, data=(COMPETITION,), internet=False)
    prepared = runs.prepare(_Login(), tmp_path, None, [], None, settings, sweep=SWEEP)  # type: ignore[arg-type]
    store = runs.RunStore(tmp_path, settings)
    same = {"bundle_files": prepared.bundle.file_hashes, "launch": "sweep"}
    check_same_files(prepared, _lent(store, IDS[0], **same), "sweep.toml")
    with pytest.raises(UsageError, match="GPU"):
        check_same_files(prepared, _add(store, IDS[1], **same), "sweep.toml")


# -- advice ----------------------------------------------------------------------------------------------------------


def test_what_was_measured_on_t4s_is_not_said_about_other_gpus(tmp_path: Path) -> None:
    code = "import torch\nx = torch.bfloat16\nloss.backward()\n"
    for accelerator, found in ((LENT, 0), (None, 1)):
        prepared = _prepare(tmp_path, code, accelerator=accelerator)
        assert bool(cli._slow_code(tmp_path, prepared, Settings())) == bool(found)
    usage = [{"autocast": {"cuda:bfloat16": 100}}]
    for name, keys, workers in ((RTX, set(), "with more num_workers"), ("Tesla T4", {"slow_format"}, "num_workers=4")):
        d = Diagnoser()
        d.session(_gpus(1, name))
        assert d._workers == workers  # the other machine can have many more CPUs than 4
        assert {x.key for x in d.new({"t": 0.0, "gpus": [], "usage": usage})} == keys


def _idle(utils: list[float], names: str = RTX, seconds: int = 200) -> dict[str, str]:
    d = Diagnoser()
    d.session(_gpus(len(utils), names))
    d.running = True
    found: dict[str, str] = {}
    for t in range(0, seconds, 2):
        sample = {"t": float(t), "gpus": [{"index": i, "util": u} for i, u in enumerate(utils)]}
        found.update({x.key: x.message for x in d.new(sample)})
    return found


def test_idle_gpus_are_counted() -> None:
    assert "3 of the 4 GPUs are idle" in _idle([95.0, 0.0, 0.0, 0.0])["one_gpu_idle"]
    assert _idle([95.0, 0.0])["one_gpu_idle"].startswith("One GPU is idle")
    assert not _idle([95.0]) and not _idle([95.0, 90.0, 0.0, 0.0])  # it knows how to use several
    for count in (1, 2, 4):
        said = _idle([0.0] * count)["no_gpu_use"]
        assert said.startswith({1: "The GPU has not", 2: "Neither GPU has", 4: "None of the 4 GPUs has"}[count])


# -- packages without internet ---------------------------------------------------------------------------------------


def test_packages_without_internet_are_warned_about(tmp_path: Path) -> None:
    def warned(**settings: Any) -> list[str]:
        return [text for level, text in runs.install_notes(tmp_path, Settings(**settings)) if level == "warn"]

    assert not warned(internet=False)  # nothing to install
    (tmp_path / "requirements.txt").write_text("einops\n")
    assert not warned() and not warned(internet=False, install_requirements=False)
    [text] = warned(internet=False)
    assert "no internet" in text and "packages-without-internet" in text
    (tmp_path / "requirements.txt").write_text("--find-links wheels\neinops\n")
    assert not warned(internet=False)  # they bring their own


def test_pip_failing_without_internet_names_the_cause(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from kgpu.cause import of_start

    monkeypatch.setattr(bootstrap, "WORK_DIR", str(tmp_path))
    monkeypatch.setattr(bootstrap.subprocess, "call", lambda *a, **k: 1)
    (tmp_path / "requirements.txt").write_text("einops\n")
    log = "[stderr] ERROR: No matching distribution found for einops\n"
    for offline, said in ((True, " without internet"), (False, "")):
        with pytest.raises(RuntimeError) as failed:
            bootstrap.install_dependencies({"requirements": True, **({"offline": True} if offline else {})})
        assert of_start(f"RuntimeError: {failed.value}", log) == (
            f"pip install of requirements.txt failed{said}: No matching distribution found for einops"
        )
    assert _prepare(tmp_path, internet=False).config["offline"] is True


@pytest.mark.parametrize(
    ("requirements", "options"),
    [
        ("einops\n", ["--no-index"]),
        ("--find-links wheels\neinops\n", ["--no-index"]),  # still looks in the folder
        ("--index-url file:///kaggle/input/x\neinops\n", ["--retries", "0"]),  # its own: --no-index would ignore it
        ("einops\n-i https://x.org/simple\n", ["--retries", "0"]),
        ("-r more.txt\n", ["--retries", "0"]),  # which can name an index of its own
        ("my-r-package\n", ["--no-index"]),
    ],
)
def test_pip_does_not_wait_for_an_internet_that_is_not_there(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, requirements: str, options: list[str]
) -> None:
    ran: list[list[str]] = []
    monkeypatch.setattr(bootstrap, "WORK_DIR", str(tmp_path))
    monkeypatch.setattr(bootstrap.subprocess, "call", lambda cmd, **k: ran.append(cmd[6:]) or 0)
    (tmp_path / "requirements.txt").write_text(requirements)
    bootstrap.install_dependencies({"requirements": True, "offline": True, "pip": ["rich>=1"]})
    bootstrap.install_dependencies({"requirements": True, "pip": ["rich>=1"]})
    file, project = ["-r", "requirements.txt"], ["rich>=1"]
    assert ran == [[*options, *file], ["--no-index", *project], file, project]


def test_a_t4_is_right_if_the_name_asks_for_one() -> None:
    found = _gpus(2, "Tesla T4")
    assert bootstrap.wrong_gpus({"accelerator": LENT}, found) == "2x Tesla T4"
    assert bootstrap.wrong_gpus({"accelerator": "NvidiaTeslaT4Next"}, found) == ""  # no such name yet


# -- the commands ----------------------------------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[runs.Prepared]:
    (tmp_path / "train.py").write_text("print('x')\n")
    (tmp_path / "sweep.toml").write_text(
        'script = "train.py"\n[[experiment]]\nname = "a"\nargs = ["1"]\n[[experiment]]\nname = "b"\nargs = ["2"]\n'
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_connect", lambda rep: SimpleNamespace(username="alice"))
    monkeypatch.setattr(runs, "check_quota", lambda *a, **k: None)
    monkeypatch.setattr(runs, "stage", lambda kaggle, prepared, settings, info, on_bytes=None: prepared)
    sent: list[runs.Prepared] = []

    def submit(kaggle: Any, store: runs.RunStore, prepared: runs.Prepared, settings: Any) -> runs.RunRecord:
        sent.append(prepared)
        return _add(store, IDS[len(sent)], gpu=prepared.plan.gpu, launch=prepared.plan.launch)

    monkeypatch.setattr(runs, "submit", submit)
    monkeypatch.setattr(cli, "_follow_to_end", lambda *a: (0, None))
    return sent


ASK = ["--accelerator", LENT, "--data", COMPETITION, "--no-internet", "--plain"]


def test_run_and_sweep_take_it(project: list[runs.Prepared]) -> None:
    assert cli.main(["run", "train.py", "--detach", *ASK]) == 0
    assert cli.main(["sweep", "--detach", *ASK]) == 0
    assert [p.plan.accelerator for p in project] == [LENT, LENT] and project[1].config["nproc"] == 0


def test_the_free_test_leaves_it_out(project: list[runs.Prepared], capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["try", "train.py", *ASK]) == 0
    assert "--accelerator left out" in "".join(capsys.readouterr())
    assert not project[0].plan.gpu and project[0].plan.accelerator is None


@pytest.mark.parametrize("command", [["run", "train.py"], ["sweep"]])
def test_asking_for_a_gpu_and_for_none_is_a_mistake(
    project: list[runs.Prepared], capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    assert cli.main([*command, "--gpus", "0", *ASK]) == 2
    assert "--gpus 0" in capsys.readouterr().err and not project


def test_the_setting_does_not_stand_in_the_way_of_a_cpu_run(project: list[runs.Prepared]) -> None:
    Path("kgpu.toml").write_text(f'accelerator = "{LENT}"\n')
    assert cli.main(["run", "train.py", "--gpus", "0", "--detach", "--plain"]) == 0
    assert cli.main(["try", "train.py", "--plain"]) == 0
    assert [p.plan.gpu for p in project] == [False, False]
    assert cli.main(["run", "train.py", "--detach", "--plain"]) == 2  # a GPU run: no competition is named


def test_help_names_it() -> None:
    known = parser._subparsers(parser.build())
    assert isinstance(known["run"], argparse.ArgumentParser)
    for command, there in (("run", True), ("sweep", True), ("shell", False)):
        assert ("--accelerator" in known[command].format_help()) is there, command
    assert "--accelerator" not in known["try"].format_help()
