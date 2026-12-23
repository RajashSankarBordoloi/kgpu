"""job/usage.py inside a real Python process (with a stand-in for PyTorch, and with PyTorch itself where installed),
how the job reads its counts, and what the client makes of them."""

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from kgpu.config import Settings
from kgpu.diagnose import Diagnoser, trains_in_bf16
from kgpu.job import bootstrap
from kgpu.runs import prepare

USAGE = resources.files("kgpu").joinpath("job/usage.py").read_text(encoding="utf-8")

# The three modules usage.py wraps, reduced to what it relies on.
FAKE_TORCH = {
    "torch/__init__.py": "",
    "torch/amp/__init__.py": "",
    "torch/optim/__init__.py": "",
    "torch/utils/__init__.py": "",
    "torch/utils/data/__init__.py": "",
    "torch/amp/autocast_mode.py": """
        class autocast:
            def __init__(self, device, dtype, enabled=True):
                self.device, self.fast_dtype, self._enabled = device, dtype, enabled
            def __enter__(self): return self
            def __exit__(self, *exc): return False
        """,
    "torch/optim/optimizer.py": """
        class Optimizer:
            def __init__(self, params):
                self.param_groups = []
                self.add_param_group({"params": params})
            def add_param_group(self, group):
                if not group["params"]: raise ValueError("optimizer got an empty parameter list")
                self.param_groups.append(group)
        """,
    "torch/utils/data/dataloader.py": """
        import time
        class _BaseDataLoaderIter:
            def __init__(self, n): self.left = n
            def __iter__(self): return self
            def __next__(self):
                if not self.left: raise StopIteration
                self.left -= 1
                time.sleep(0.02)
                return self.left
        """,
}


def _write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")


def _run(tmp_path: Path, program: str, fake: bool = True, counted: bool = True) -> tuple[Any, list[dict[str, Any]]]:
    """Run a program the way the job does. -> (its result, the counts of each process)."""
    hooks, counts = tmp_path / "hooks", tmp_path / "counts"
    counts.mkdir(exist_ok=True)
    _write(hooks, {"sitecustomize.py": USAGE})
    if fake:
        _write(tmp_path / "lib", FAKE_TORCH)
    _write(tmp_path, {"train.py": program})
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(hooks), str(tmp_path / "lib")])}
    env.pop("KGPU_USAGE_DIR", None)
    if counted:
        env["KGPU_USAGE_DIR"] = str(counts)
    done = subprocess.run([sys.executable, str(tmp_path / "train.py")], env=env, capture_output=True, text=True)
    return done, [json.loads(f.read_text(encoding="utf-8")) for f in sorted(counts.glob("*.json"))]


TRAIN = """
    from torch.amp.autocast_mode import autocast
    from torch.optim.optimizer import Optimizer
    from torch.utils.data.dataloader import _BaseDataLoaderIter
    class Device: type = "cuda"
    class Param:
        device, dtype = Device(), "torch.float32"
        def numel(self): return 7
    Optimizer([Param(), Param()])
    for batch in _BaseDataLoaderIter(3):
        with autocast("cuda", "torch.bfloat16"): pass
        with autocast("cuda", "torch.float16", enabled=False): pass
    print("trained")
    """


def test_counts_formats_and_data_wait(tmp_path: Path) -> None:
    done, counts = _run(tmp_path, TRAIN)
    assert (done.returncode, done.stdout, done.stderr) == (0, "trained\n", "")
    (record,) = counts
    assert record["autocast"] == {"cuda:bfloat16": 3}
    assert record["params"] == {"cuda:float32": 14}
    assert record["batches"] == 4  # three batches and the end of the data
    assert 0.05 < record["wait_s"] <= record["span_s"]


def test_counts_nothing_without_the_folder(tmp_path: Path) -> None:
    done, counts = _run(tmp_path, TRAIN, counted=False)
    assert (done.returncode, done.stdout, counts) == (0, "trained\n", [])


def test_a_program_without_pytorch_leaves_no_file(tmp_path: Path) -> None:
    done, counts = _run(tmp_path, "print('hi')", fake=False)
    assert (done.returncode, done.stdout, done.stderr, counts) == (0, "hi\n", "", [])


def test_the_programs_own_errors_are_unchanged(tmp_path: Path) -> None:
    done, _ = _run(tmp_path, "from torch.optim.optimizer import Optimizer\nOptimizer([])")
    assert done.returncode == 1 and done.stderr.strip().endswith("ValueError: optimizer got an empty parameter list")


def test_a_different_pytorch_is_left_alone(tmp_path: Path) -> None:
    _write(
        tmp_path / "lib", {"torch/__init__.py": "", "torch/optim/__init__.py": "", "torch/optim/optimizer.py": "x = 1"}
    )
    done, counts = _run(tmp_path, "import torch.optim.optimizer as o\nprint(o.x)", fake=False)
    assert (done.returncode, done.stdout, done.stderr, counts) == (0, "1\n", "", [])


def test_counts_that_cannot_be_written_do_not_stop_the_program(tmp_path: Path) -> None:
    program = "import os, shutil\nshutil.rmtree(os.environ['KGPU_USAGE_DIR'])\n" + textwrap.dedent(TRAIN)
    done, counts = _run(tmp_path, program)
    assert (done.returncode, done.stdout, done.stderr, counts) == (0, "trained\n", "", [])


def test_the_machines_own_sitecustomize_still_runs(tmp_path: Path) -> None:
    _write(tmp_path / "lib", {"sitecustomize.py": "import builtins; builtins.FROM_MACHINE = 'yes'"})
    done, _ = _run(tmp_path, "print(FROM_MACHINE)", fake=False)
    assert (done.returncode, done.stdout) == (0, "yes\n")


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs PyTorch")
def test_with_real_pytorch_the_trained_weights_are_identical(tmp_path: Path) -> None:
    program = """
        import hashlib, torch
        from torch.utils.data import DataLoader, TensorDataset
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.Dropout(0.2), torch.nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters())
        for (x,) in DataLoader(TensorDataset(torch.randn(256, 8)), 16, shuffle=True):
            with torch.autocast("cpu", torch.bfloat16):
                loss = net(x).float().square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        print(hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest())
        """
    plain, nothing = _run(tmp_path, program, fake=False, counted=False)
    done, counts = _run(tmp_path, program, fake=False)
    assert plain.returncode == done.returncode == 0, done.stderr
    assert plain.stdout == done.stdout and nothing == []
    (record,) = counts
    assert record["autocast"] == {"cpu:bfloat16": 16} and record["params"] == {"cpu:float32": 321}
    assert record["batches"] == 17


# -- the job's side ----------------------------------------------------------------------------------------------------


def _counts(folder: Path, pid: int, **values: Any) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    record = {"autocast": {}, "params": {}, "wait_s": 0.0, "span_s": 0.0, "batches": 0, **values}
    (folder / f"{pid}.json").write_text(json.dumps(record), encoding="utf-8")


def test_read_usage_joins_the_processes_of_a_program(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bootstrap, "USAGE_DIR", str(tmp_path))
    assert bootstrap.read_usage() is None
    _counts(tmp_path / "counts", 1, autocast={"cuda:float16": 5}, wait_s=3.0, span_s=10.0, batches=50)
    _counts(tmp_path / "counts", 2, autocast={"cuda:float16": 5}, wait_s=1.0, span_s=2.0, batches=4)
    (tmp_path / "counts" / "3.json").write_text("{half", encoding="utf-8")
    assert bootstrap.read_usage() == {
        "autocast": {"cuda:float16": 10}, "params": {}, "wait_s": 3.0, "span_s": 10.0, "batches": 50,
    }  # fmt: skip


def test_each_sweep_experiment_has_its_own_counts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bootstrap, "USAGE_DIR", str(tmp_path))
    experiments = [{"name": n, "gpu": i, "dir": f"experiments/{n}"} for i, n in enumerate(("a", "b"))]
    config = {"run_id": "r", "usage": True, "launch": "sweep", "sweep": {"experiments": experiments}}
    folders = [bootstrap.child_env(config, 1e9, 1e9, None, e)["KGPU_USAGE_DIR"] for e in experiments]
    assert len(set(folders)) == 2 and all(Path(f).is_dir() for f in folders)
    _counts(Path(folders[1]), 1, params={"cuda:float32": 1})
    assert [r["experiment"] for r in bootstrap.usage_records(config)] == ["b"]


def test_child_env_only_counts_when_asked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bootstrap, "USAGE_DIR", str(tmp_path / "usage"))
    off = bootstrap.child_env({"run_id": "r"}, 1e9, 1e9)
    assert "KGPU_USAGE_DIR" not in off and str(tmp_path) not in off["PYTHONPATH"]
    on = bootstrap.child_env({"run_id": "r", "usage": True}, 1e9, 1e9)
    assert on["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "usage") and Path(on["KGPU_USAGE_DIR"]).is_dir()


def test_install_runtime_keeps_the_counter_out_of_the_package(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bootstrap, "RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(bootstrap, "USAGE_DIR", str(tmp_path / "usage"))
    bootstrap.install_runtime({"metrics.py": "m", "job/usage.py": "u"})
    assert [p.name for p in (tmp_path / "runtime" / "kgpu").iterdir()] == ["metrics.py"]
    assert (tmp_path / "usage" / "sitecustomize.py").read_text(encoding="utf-8") == "u"


def test_the_last_sample_carries_the_counts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(bootstrap, "emit", lambda kind, **fields: events.append((kind, fields)))
    monkeypatch.setattr(bootstrap, "USAGE_DIR", str(tmp_path))
    _counts(tmp_path / "counts", 1, params={"cuda:float32": 1})
    sampler = bootstrap.Sampler(2.0, has_gpu=False, config={"usage": True})
    sampler.sample()  # too early for counts
    sampler.finish()
    assert ["usage" in fields for _, fields in events] == [False, True]
    assert events[1][1]["usage"][0]["params"] == {"cuda:float32": 1}


class _Login:
    username = "alice"


@pytest.mark.parametrize(("gpus", "lint", "counted"), [(1, True, True), (1, False, False), (0, True, False)])
def test_runs_count_on_a_gpu_unless_lint_is_off(tmp_path: Path, gpus: int, lint: bool, counted: bool) -> None:
    (tmp_path / "train.py").write_text("print('x')\n", encoding="utf-8")
    settings = Settings(lint=lint)
    config = prepare(_Login(), tmp_path, tmp_path / "train.py", [], gpus, settings).config  # type: ignore[arg-type]
    assert config.get("usage", False) is counted


# -- the client's side -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("autocast", "params", "expected"),
    [
        ({"cuda:bfloat16": 100}, {"cuda:float32": 9}, True),  # nanoGPT on a T4 without --dtype
        ({"cuda:float16": 100}, {"cuda:float32": 9}, False),
        ({"cuda:float16": 100}, {"cuda:bfloat16": 9}, False),  # autocast decides the format of the heavy operations
        ({"cuda:bfloat16": 2, "cuda:float16": 100}, {}, False),  # a short check of what works
        ({"cuda:bfloat16": 1}, {"cuda:float32": 9}, False),
        ({"cpu:bfloat16": 100}, {"cuda:float32": 9}, False),
        ({}, {"cuda:bfloat16": 9}, True),  # a model loaded in bf16
        ({}, {"cuda:bfloat16": 1, "cuda:float32": 9}, False),
        ({}, {}, False),
    ],
)
def test_trains_in_bf16(autocast: dict[str, int], params: dict[str, int], expected: bool) -> None:
    assert trains_in_bf16({"autocast": autocast, "params": params}) is expected


def _found(*steps: tuple[float, float, float], experiments: int = 1) -> set[str]:
    """Steps of (GPU use since the last counts, wait_s so far, span_s so far)."""
    d = Diagnoser()
    d.running = True
    found: set[str] = set()
    for i, (use, wait, span) in enumerate(steps):
        gpu = {"index": 0, "util": use, "throttle": "0x0"}
        d.update({"t": 60.0 * i, "cpu": 50.0, "gpus": [gpu]})
        usage = [{"wait_s": wait, "span_s": span, "experiment": str(n)} for n in range(experiments)]
        found = {x.key for x in d.update({"t": 60.0 * i + 30, "cpu": 50.0, "gpus": [gpu], "usage": usage})}
    return found


def test_waiting_for_data_needs_both_a_long_wait_and_an_idle_gpu() -> None:
    start = (0, 4, 5)  # the first counts only mark where training began: installs and imports left the GPU idle
    assert _found(start) == set()
    assert _found(start, (31, 28, 35)) == {"waits_for_data"}  # MNIST: about 78% of the time, GPU use about 31%
    assert _found(start, (99, 28, 35)) == set()  # waits, but the GPU still has work queued
    assert _found(start, (31, 6, 35)) == set()  # the GPU idles for another reason
    assert _found(start, (31, 10, 13)) == set()  # too short to judge
    assert _found(start, (31, 28, 35), (95, 29, 65)) == set()  # slow at first, then fast
    assert _found((0, 0, 0), (0, 0, 0)) == set()  # no DataLoader: not measured
    assert _found(start, (31, 28, 35), experiments=2) == {"waits_for_data"}


def test_idle_start_up_does_not_make_the_gpu_look_idle() -> None:
    d = Diagnoser()
    d.running = True

    def step(t: float, use: float, *usage: dict[str, float]) -> set[str]:
        gpu = {"index": 0, "util": use, "throttle": "0x0"}
        return {x.key for x in d.update({"t": t, "gpus": [gpu], **({"usage": list(usage)} if usage else {})})}

    for t in range(20):
        step(t, 0)
    step(20, 0, {"wait_s": 1, "span_s": 2})
    for t in range(21, 30):
        step(t, 99)
    assert step(30, 99, {"wait_s": 20, "span_s": 32}) == set()


def test_counts_give_one_warning_each_not_one_per_sample() -> None:
    d = Diagnoser()
    d.running = True
    gpu = {"index": 0, "util": 99.0, "throttle": "0x0"}
    usage = [{"autocast": {"cuda:bfloat16": 500}, "params": {}, "wait_s": 0, "span_s": 0, "batches": 0}]
    first = d.new({"t": 0.0, "gpus": [gpu], "usage": usage})
    assert [(x.key, x.level) for x in first] == [("slow_format", "warn")] and "fp16" in first[0].message
    assert d.new({"t": 30.0, "gpus": [gpu], "usage": usage}) == []


def test_the_bf16_warning_names_the_experiment() -> None:
    slow, fast = ({"autocast": {f"cuda:{f}": 500}, "experiment": f"use-{f}"} for f in ("bfloat16", "float16"))
    (found,) = Diagnoser().new({"t": 0.0, "gpus": [], "usage": [slow, fast]})
    assert found.message.startswith("Experiment use-bfloat16 trained in bf16")
