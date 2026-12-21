import os
import sys
from pathlib import Path

from kgpu.job import bootstrap


def _project(root: Path) -> list[str]:
    (root / "train.py").write_text("print('x')\n", encoding="utf-8")
    (root / "pkg").mkdir()
    (root / "pkg" / "m.py").write_text("y = 1\n", encoding="utf-8")
    return ["train.py", "pkg/m.py"]


def test_prepare_experiment_copies_the_project_into_its_own_folder(tmp_path: Path) -> None:
    files = _project(tmp_path)
    a = Path(bootstrap.prepare_experiment({}, "a", files, str(tmp_path)))
    b = Path(bootstrap.prepare_experiment({}, "b", files, str(tmp_path)))
    assert a == tmp_path / "experiments" / "a" and b == tmp_path / "experiments" / "b"
    assert (a / "train.py").read_text(encoding="utf-8") == "print('x')\n"
    assert (a / "pkg" / "m.py").read_text(encoding="utf-8") == "y = 1\n"
    assert (b / "pkg" / "m.py").exists()


def test_prepare_experiment_does_not_copy_experiments_into_itself(tmp_path: Path) -> None:
    files = [*_project(tmp_path), "experiments/zz/old.py"]
    (tmp_path / "experiments" / "zz").mkdir(parents=True)
    (tmp_path / "experiments" / "zz" / "old.py").write_text("z\n", encoding="utf-8")
    a = Path(bootstrap.prepare_experiment({}, "a", files, str(tmp_path)))
    assert not (a / "experiments").exists()


def test_child_env_pins_one_gpu_and_separates_outputs() -> None:
    config = {"run_id": "r1", "env": {}}
    experiment = {"name": "lr-3e-4", "gpu": 1, "dir": "experiments/lr-3e-4"}
    env = bootstrap.child_env(config, 1000.0, 900.0, None, experiment=experiment)
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["KGPU_OUTPUT_DIR"].replace("\\", "/").endswith("experiments/lr-3e-4")


def test_child_env_on_cpu_hides_the_gpus() -> None:
    config = {"run_id": "r1", "env": {}}
    experiment = {"name": "a", "gpu": None, "dir": "experiments/a"}
    env = bootstrap.child_env(config, 1000.0, 900.0, None, experiment=experiment)
    assert env["CUDA_VISIBLE_DEVICES"] == ""


def test_child_env_cannot_be_overridden_by_the_user_env() -> None:
    config = {"run_id": "r1", "env": {"CUDA_VISIBLE_DEVICES": "0"}}
    experiment = {"name": "a", "gpu": 1, "dir": "experiments/a"}
    env = bootstrap.child_env(config, 1000.0, 900.0, None, experiment=experiment)
    assert env["CUDA_VISIBLE_DEVICES"] == "1"


def test_sweep_child_command_runs_the_copy_with_its_args() -> None:
    config = {"launch": "sweep", "entry": "train.py", "args": []}
    experiment = {"name": "a", "args": ["--lr", "1e-3"], "dir": "experiments/a", "gpu": 0}
    cmd = bootstrap.child_command(config, experiment)
    assert cmd[0] == sys.executable
    assert cmd[1].replace("\\", "/").endswith("experiments/a/train.py")
    assert cmd[2:] == ["--lr", "1e-3"]
    assert "torch.distributed.run" not in cmd


def test_child_command_without_an_experiment_is_unchanged() -> None:
    config = {"launch": "python", "entry": "train.py", "args": ["--epochs", "2"]}
    cmd = bootstrap.child_command(config)
    assert cmd[-2:] == ["--epochs", "2"] and cmd[0] == sys.executable
    assert os.path.basename(cmd[1]) == "train.py"
