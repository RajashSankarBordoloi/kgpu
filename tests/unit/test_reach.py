"""What a script really runs decides how it is started: each case mirrors a public project that went wrong."""

import json
import warnings
from pathlib import Path

import pytest

from kgpu.errors import UsageError
from kgpu.launch import plan_launch
from kgpu.reach import reach

SETUP = (
    "import torch.distributed as dist\n\ndef setup():\n    dist.init_process_group('nccl')\n\ndef seed():\n    pass\n"
)


def _project(root: Path, files: dict[str, str]) -> tuple[str, ...]:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return tuple(sorted(files))


def _launch(root: Path, entry: str, files: dict[str, str]) -> str:
    return plan_launch(root, _project(root, files), None, entry).launch


def test_another_scripts_ddp_does_not_count(tmp_path: Path) -> None:  # pytorch/examples, cleanrl
    files = {"mnist/main.py": "import torch\nprint(1)\n", "ddp/main.py": SETUP + "setup()\n"}
    assert _launch(tmp_path, "mnist/main.py", files) == "python"
    assert _launch(tmp_path, "ddp/main.py", files) == "torchrun"


def test_importing_a_ddp_helper_is_not_calling_it(tmp_path: Path) -> None:  # facebookresearch/dino
    files = {
        "utils.py": SETUP,
        "main_dino.py": "import utils\n\nif __name__ == '__main__':\n    utils.setup()\n",
        "visualize.py": "import utils\nutils.seed()\n",
    }
    assert _launch(tmp_path, "main_dino.py", files) == "torchrun"
    assert _launch(tmp_path, "visualize.py", files) == "python"


def test_ddp_is_found_through_packages_and_reexports(tmp_path: Path) -> None:  # timm
    files = {
        "lib/__init__.py": "",
        "lib/utils/__init__.py": "from .distributed import *\nfrom .misc import seed\n",
        "lib/utils/distributed.py": SETUP,
        "lib/utils/misc.py": "def seed():\n    pass\n",
        "train.py": "from lib import utils\n\ndef main():\n    utils.setup()\n\nmain()\n",
        "validate.py": "from lib import utils\nutils.seed()\n",
    }
    assert _launch(tmp_path, "train.py", files) == "torchrun"
    assert _launch(tmp_path, "validate.py", files) == "python"


def test_ddp_inside_a_class_of_a_src_layout(tmp_path: Path) -> None:
    files = {
        "src/pkg/__init__.py": "",
        "src/pkg/engine.py": f"{SETUP}\nclass Engine:\n    def run(self):\n        setup()\n",
        "scripts/train.py": "from pkg.engine import Engine\ne = Engine()\ne.run()\n",
    }
    assert _launch(tmp_path, "scripts/train.py", files) == "torchrun"


def test_a_script_that_adds_a_folder_above_it_to_the_path(tmp_path: Path) -> None:  # RT-DETR
    files = {
        "v2/src/__init__.py": "",
        "v2/src/dist.py": SETUP,
        "v2/tools/train.py": "import sys\nsys.path.insert(0, '..')\nfrom src import dist\ndist.setup()\n",
    }
    assert _launch(tmp_path, "v2/tools/train.py", files) == "torchrun"


def test_a_projects_own_trainer_is_not_hugging_faces(tmp_path: Path) -> None:  # minGPT
    files = {
        "mingpt/__init__.py": "",
        "mingpt/trainer.py": "class Trainer:\n    def run(self):\n        pass\n",
        "mingpt/model.py": "def pretrained():\n    from transformers import GPT2LMHeadModel\n",
        "projects/adder/adder.py": (
            "from mingpt.model import pretrained\nfrom mingpt.trainer import Trainer\nTrainer()\n"
        ),
    }
    assert _launch(tmp_path, "projects/adder/adder.py", files) == "python"


@pytest.mark.parametrize(
    "code",
    [
        "from transformers import Trainer\nTrainer(model=m).train()\n",
        "import transformers\ntransformers.Seq2SeqTrainer(model=m).train()\n",
        "from trl import SFTTrainer\nSFTTrainer(model=m).train()\n",
        "from trl import DPOTrainer as T\nT(model=m).train()\n",
        "from transformers import Trainer\n\nclass Mine(Trainer):\n    pass\n\nMine(model=m).train()\n",
        "from accelerate import Accelerator\nacc = Accelerator()\n",
        "from torch.distributed import init_process_group as ipg\nipg('nccl')\n",
        "import torch\ntorch.distributed.init_process_group('nccl')\n",
        # an installed library sets it up
        "from timm import utils\nutils.init_distributed_device(args)\n",
        # accepts the old launcher's argument, and reads torchrun's variable too
        SETUP + "import os\np.add_argument('--local_rank')\nr = os.environ.get('LOCAL_RANK')\nsetup()\n",
        # the model's place depends on the process, as Hugging Face documents for multi-GPU training
        "import os\nfrom transformers import Trainer\nd = 'auto'\n"
        "if ddp:\n    d = {'': int(os.environ['LOCAL_RANK'])}\n"
        "m = load(device_map=d)\nTrainer(model=m)\n",
    ],
)
def test_multi_gpu_code_is_recognized(tmp_path: Path, code: str) -> None:
    assert _launch(tmp_path, "train.py", {"train.py": code}) == "torchrun"


@pytest.mark.parametrize(
    "code",
    [
        "# init_process_group() is not needed\nprint(1)\n",
        "'''See init_process_group().'''\nprint(1)\n",
        "from transformers import Trainer, pipeline\npipeline('text-generation')\n",
        "from sklearn import x\nTrainer(1)\n",
        "import lightning as L\nL.Trainer(devices=2).fit(m)\n",
        # the old torch.distributed.launch passes --local_rank; torchrun does not, so each copy would train alone
        SETUP + "p.add_argument('--local_rank', default=-1)\nif opt.local_rank != -1:\n    setup()\n",
        # MPI starts these processes, not torchrun
        SETUP + "from mpi4py import MPI\nrank = MPI.COMM_WORLD.Get_rank()\nsetup()\n",
        # one process that spreads the model over both GPUs: Transformers refuses it under torchrun
        "from trl import SFTTrainer\nm = load(device_map='auto')\nSFTTrainer(model=m)\n",
        "from transformers import Trainer\nplace = 'balanced'\nm = load(device_map=place)\nTrainer(model=m)\n",
        # starts its own processes: torchrun would start them twice
        SETUP + "import torch.multiprocessing as mp\n\ndef worker(rank):\n    setup()\n\nmp.spawn(worker, nprocs=2)\n",
    ],
)
def test_plain_python_is_recognized(tmp_path: Path, code: str) -> None:
    assert _launch(tmp_path, "train.py", {"train.py": code}) == "python"


START = "import os, subprocess, sys\n"


@pytest.mark.parametrize(
    ("code", "gives"),
    [
        (START + "subprocess.Popen(['x'], env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(card)})\n", True),
        (START + "subprocess.run(['x'], env=dict(os.environ, CUDA_VISIBLE_DEVICES='1'))\n", True),
        (START + "env = os.environ.copy()\nenv['CUDA_VISIBLE_DEVICES'] = '1'\nsubprocess.run(['x'], env=env)\n", True),
        (START + "os.system(f'CUDA_VISIBLE_DEVICES={card} python x.py &')\n", True),
        # for the script itself, which also starts something
        (START + "os.environ['CUDA_VISIBLE_DEVICES'] = '0'\nsubprocess.run(['nvidia-smi'])\n", False),
        (START + "os.environ.update({'CUDA_VISIBLE_DEVICES': '0'})\nsubprocess.run(['nvidia-smi'])\n", False),
        (START + "print(os.environ.get('CUDA_VISIBLE_DEVICES'))\nsubprocess.run(['nvidia-smi'])\n", False),
        ("'Use: CUDA_VISIBLE_DEVICES=0 python x.py'\n" + START + "subprocess.run(['nvidia-smi'])\n", False),
        ("import os\nsettings = {'CUDA_VISIBLE_DEVICES': '0'}\n", False),  # starts nothing
    ],
)
def test_a_script_that_gives_each_program_its_gpu(tmp_path: Path, code: str, gives: bool) -> None:
    (tmp_path / "train.py").write_text(code, encoding="utf-8")
    plan = plan_launch(tmp_path, ("train.py",), None, "train.py")
    assert (plan.launch, plan.nproc) == ("python", 1)  # what is started stays the same: only the words differ
    assert (plan.reason == "your script starts its own programs and picks the cards") is gives, plan.reason
    assert gives or plan.reason.startswith("single process")


def test_the_scripts_own_training_on_both_gpus_comes_first(tmp_path: Path) -> None:
    code = START + "import torch\ntorch.distributed.init_process_group('nccl')\n"
    code += "subprocess.run(['x'], env={'CUDA_VISIBLE_DEVICES': '0'})\n"
    assert _launch(tmp_path, "train.py", {"train.py": code}) == "torchrun"


def test_code_that_does_not_parse_here_is_read_as_text(tmp_path: Path) -> None:
    files = {"train.py": "import torch.distributed as dist\ndist.init_process_group('nccl')\nnew syntax here\n"}
    assert _launch(tmp_path, "train.py", files) == "torchrun"


def test_files_are_the_entry_and_what_it_imports(tmp_path: Path) -> None:
    files = _project(
        tmp_path,
        {
            "train.py": "import helpers\n\ndef f():\n    import lazy\n",
            "helpers.py": "from pkg import a\n",
            "lazy.py": "",
            "pkg/__init__.py": "",
            "pkg/a.py": "import helpers\n",  # an import cycle must not hang
            "pkg/b.py": "",
            "other.py": "",
        },
    )
    assert reach(tmp_path, files, "train.py").files == (
        "helpers.py",
        "lazy.py",
        "pkg/__init__.py",
        "pkg/a.py",
        "train.py",
    )


def test_a_notebooks_imports_are_followed(tmp_path: Path) -> None:
    cells = [{"cell_type": "code", "source": "!pip install x\n%matplotlib inline\nimport helpers\n"}]
    files = _project(tmp_path, {"nb.ipynb": json.dumps({"cells": cells}), "helpers.py": "", "other.py": ""})
    assert reach(tmp_path, files, "nb.ipynb").files == ("helpers.py", "nb.ipynb")


def test_device_map_auto_names_the_choice_for_small_models(tmp_path: Path) -> None:
    code = "from trl import SFTTrainer\nm = load(device_map='auto')\nSFTTrainer(model=m)\n"
    plan = plan_launch(tmp_path, _project(tmp_path, {"train.py": code}), None, "train.py")
    assert plan.launch == "python" and "--launch torchrun" in plan.reason


def test_launch_can_be_chosen_by_hand(tmp_path: Path) -> None:
    files = _project(tmp_path, {"plain.py": "print(1)\n", "ddp.py": SETUP + "setup()\n", "nb.ipynb": '{"cells": []}'})
    forced = plan_launch(tmp_path, files, None, "plain.py", "torchrun")
    assert (forced.gpu, forced.launch, forced.nproc) == (True, "torchrun", 2) and "--launch" in forced.reason
    single = plan_launch(tmp_path, files, None, "ddp.py", "python")
    assert (single.gpu, single.launch, single.nproc) == (True, "python", 1) and "--launch" in single.reason
    assert plan_launch(tmp_path, files, 2, "ddp.py", "python").launch == "python"


@pytest.mark.parametrize(
    ("entry", "gpus", "launch"), [("ddp.py", 0, "torchrun"), ("ddp.py", 1, "torchrun"), ("nb.ipynb", None, "torchrun")]
)
def test_torchrun_needs_a_script_and_both_gpus(tmp_path: Path, entry: str, gpus: int | None, launch: str) -> None:
    files = _project(tmp_path, {"ddp.py": SETUP + "setup()\n", "nb.ipynb": '{"cells": []}'})
    with pytest.raises(UsageError):
        plan_launch(tmp_path, files, gpus, entry, launch)


def test_a_changed_file_is_read_again(tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text("import torch\ntorch.a()\n")
    assert reach(tmp_path, ["train.py"], "train.py").calls == {"torch.a"}
    (tmp_path / "train.py").write_text("import torch\ntorch.changed()\n")
    assert reach(tmp_path, ["train.py"], "train.py").calls == {"torch.changed"}


@pytest.mark.parametrize("action", ["always", "error"])
def test_python_warnings_about_the_users_code_are_not_kgpus(tmp_path: Path, action: str) -> None:
    """Python 3.12+ warns about "\\d" in a string while parsing; with -W error that would even hide the file."""
    (tmp_path / "train.py").write_text('import helper\nx = "\\d"\n', encoding="utf-8")
    (tmp_path / "helper.py").write_text('y = "\\s"\n', encoding="utf-8")
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter(action)  # type: ignore[arg-type]
        assert sorted(reach(tmp_path, ["train.py", "helper.py"], "train.py").files) == ["helper.py", "train.py"]
    assert shown == []
