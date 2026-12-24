from pathlib import Path

import pytest

from kgpu.errors import UsageError
from kgpu.events import parse_event, read_line
from kgpu.launch import plan_launch


def plan(tmp_path: Path, code: str, gpus: int | None = None) -> tuple[bool, str, int]:
    (tmp_path / "train.py").write_text(code)
    p = plan_launch(tmp_path, ("train.py",), gpus)
    return p.gpu, p.launch, p.nproc


def test_plain_script_single_process(tmp_path: Path) -> None:
    assert plan(tmp_path, "import torch\n") == (True, "python", 1)


def test_ddp_script_uses_torchrun(tmp_path: Path) -> None:
    assert plan(tmp_path, "import torch.distributed as dist\ndist.init_process_group('nccl')\n") == (
        True,
        "torchrun",
        2,
    )


def test_hf_trainer_uses_torchrun(tmp_path: Path) -> None:
    code = "from transformers import Trainer\ntrainer = Trainer(model=m, args=a)\n"
    assert plan(tmp_path, code) == (True, "torchrun", 2)


def test_trainer_without_transformers_is_not_hf(tmp_path: Path) -> None:
    assert plan(tmp_path, "trainer = Trainer(x)\n") == (True, "python", 1)


def test_lightning_runs_plain(tmp_path: Path) -> None:
    assert plan(tmp_path, "import lightning as L\nL.Trainer(devices=2)\n") == (True, "python", 1)


def test_gpus_zero_is_cpu(tmp_path: Path) -> None:
    assert plan(tmp_path, "x = 1\n", 0) == (False, "python", 1)


def test_gpus_one_overrides_ddp(tmp_path: Path) -> None:
    assert plan(tmp_path, "dist.init_process_group('nccl')\n", 1) == (True, "python", 1)


def test_gpus_two_on_plain_code_does_not_duplicate_it(tmp_path: Path) -> None:
    assert plan(tmp_path, "print(1)\n", 2) == (True, "python", 1)


def test_bad_gpus(tmp_path: Path) -> None:
    with pytest.raises(UsageError):
        plan(tmp_path, "", 3)


def test_parse_event() -> None:
    e = parse_event('KGPU {"v":1,"type":"done","t":1.0,"exit":0}')
    assert e is not None and e.type == "done" and e.data["exit"] == 0
    assert parse_event("epoch 1 loss 0.3") is None
    assert parse_event("KGPU not json") is None
    assert parse_event('KGPU {"type":"done"}') is None  # no schema version
    assert parse_event('KGPU {"v":9,"type":"newthing","t":1}') is not None  # newer schema still readable


def test_notebooks_run_with_ipython(tmp_path: Path) -> None:
    plan = plan_launch(tmp_path, ("nb.ipynb",), None, "nb.ipynb")
    assert (plan.gpu, plan.launch, plan.nproc) == (True, "ipython", 1)
    assert not plan_launch(tmp_path, ("nb.ipynb",), 0, "nb.ipynb").gpu
    with pytest.raises(UsageError, match="one process"):
        plan_launch(tmp_path, ("nb.ipynb",), 2, "nb.ipynb")


DONE = 'KGPU {"v":1,"type":"done","t":1.0,"exit":3}'


@pytest.mark.parametrize("printed", ["....", "result: all good", "step 1\rstep 2\r", "[INFO] saved"])
def test_an_event_behind_unfinished_output_is_still_read(printed: str) -> None:
    """print(..., end="") left the next event behind it: exit codes and logged values were lost."""
    before, event = read_line(printed + DONE)
    assert before == printed and event is not None and event.data["exit"] == 3


@pytest.mark.parametrize("line", ["[stdout] " + DONE, "[lr-1] " + DONE, f"print('{DONE}')", "about KGPU {things"])
def test_a_quoted_event_is_output(line: str) -> None:
    assert read_line(line) == (line, None)
