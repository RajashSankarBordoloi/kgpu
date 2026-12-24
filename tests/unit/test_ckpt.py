import random
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from kgpu.ckpt import Checkpointer  # noqa: E402


def make() -> tuple["torch.nn.Module", "torch.optim.Optimizer"]:
    model = torch.nn.Linear(4, 2)
    return model, torch.optim.AdamW(model.parameters(), lr=1e-2)


def train_step(model: "torch.nn.Module", opt: "torch.optim.Optimizer") -> None:
    loss = model(torch.randn(8, 4)).pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()


def test_nothing_to_resume_starts_at_zero(tmp_path: Path) -> None:
    model, opt = make()
    assert Checkpointer(tmp_path).load_latest(model=model, optimizer=opt) == 0


def test_resume_restores_weights_optimizer_rng_and_extra(tmp_path: Path) -> None:
    model, opt = make()
    for _ in range(3):
        train_step(model, opt)
    ckpt = Checkpointer(tmp_path)
    ckpt.save(41, model=model, optimizer=opt, best=0.5)
    expected_next_random = (random.random(), torch.rand(1).item())

    model2, opt2 = make()
    random.seed(999)
    torch.manual_seed(999)
    ckpt2 = Checkpointer(tmp_path)
    assert ckpt2.load_latest(model=model2, optimizer=opt2) == 42
    assert all(
        torch.equal(a, b) for a, b in zip(model.state_dict().values(), model2.state_dict().values(), strict=True)
    )
    assert opt2.state_dict()["state"][0]["step"] == opt.state_dict()["state"][0]["step"]
    assert (random.random(), torch.rand(1).item()) == expected_next_random
    assert ckpt2.extra == {"best": 0.5}


def test_wrapped_models_are_unwrapped(tmp_path: Path) -> None:
    model, _ = make()
    Checkpointer(tmp_path).save(1, model=torch.nn.DataParallel(model))
    state = torch.load(next(tmp_path.glob("ckpt-*.pt")), weights_only=False)
    assert set(state["model"]) == {"weight", "bias"}  # no "module." prefix


def test_keeps_newest_and_no_temp_files(tmp_path: Path) -> None:
    model, _ = make()
    ckpt = Checkpointer(tmp_path, keep=2)
    for step in (5, 10, 1000):
        ckpt.save(step, model=model)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-000000010.pt", "ckpt-000001000.pt"]


def test_unreadable_newest_falls_back(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model, _ = make()
    Checkpointer(tmp_path, keep=5).save(7, model=model)
    (tmp_path / "ckpt-000000008.pt").write_bytes(b"not a checkpoint")
    assert Checkpointer(tmp_path).load_latest(model=make()[0]) == 8
    assert "skipping unreadable" in capsys.readouterr().err


def test_resume_dir_of_previous_chained_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    previous = tmp_path / "previous"
    model, _ = make()
    Checkpointer(previous / "checkpoints").save(99, model=model)
    monkeypatch.setenv("KGPU_RESUME_DIR", str(previous))
    assert Checkpointer(tmp_path / "this-run").load_latest(model=make()[0]) == 100


def test_due_on_interval_and_on_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = Checkpointer(tmp_path, every=3600)
    assert not ckpt.due() and not ckpt.should_stop()
    ckpt._last_save -= 3601
    assert ckpt.due()
    monkeypatch.setenv("KGPU_DEADLINE", str(time.time() - 1))
    near = Checkpointer(tmp_path, every="1h")
    assert near.due() and near.should_stop()


def test_it_notes_that_it_stopped_the_program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    note = tmp_path / "note"
    monkeypatch.setenv("KGPU_STOP_NOTE", str(note))
    assert not Checkpointer(tmp_path).should_stop() and not note.exists()
    monkeypatch.setenv("KGPU_DEADLINE", str(time.time() - 1))
    near = Checkpointer(tmp_path)
    assert near.due() and not note.exists()  # a save alone does not end the program
    assert near.should_stop() and note.exists()


def test_default_directory_is_job_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KGPU_OUTPUT_DIR", str(tmp_path))
    assert Checkpointer().directory == tmp_path / "checkpoints"


@pytest.mark.parametrize("bad", ["soon", "-5m", ""])
def test_bad_interval(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError):
        Checkpointer(tmp_path, every=bad)
