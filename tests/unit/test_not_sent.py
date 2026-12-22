"""Files a script needs that git ignores: kgpu does not send them, so the run would fail on Kaggle."""

import subprocess
from pathlib import Path

import pytest

from kgpu.not_sent import NotSent, find_not_sent
from kgpu.packing import collect_files


def project(root: Path, script: str, ignored: str, *files: str) -> Path:
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text(ignored)
    (root / "train.py").write_text(script)
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x = 1\n")
    return root


def missing(root: Path, *args: str, entry: str = "train.py", skip: tuple[Path, ...] = ()) -> tuple[str, ...]:
    found = find_not_sent(root, collect_files(root, skip), entry, list(args), skip)
    return found.files if found else ()


def test_nanogpt_data_is_reported(tmp_path: Path) -> None:
    script = "import os\nd = os.path.join('data', 'shake')\nx = open(os.path.join(d, 'train.bin'), 'rb')\n"
    project(tmp_path, script, "*.bin\n", "data/shake/train.bin", "data/shake/other.bin", "data/shake/prepare.py")
    assert missing(tmp_path) == ("data/shake/train.bin",)


@pytest.mark.parametrize(
    "script",
    [
        "import pandas as pd\npd.read_csv('./data/a.csv')\n",
        "load(root='data')\n",
        "from pathlib import Path\nROOT = Path('data/')\n",
        "import glob\nglob.glob('data/*.csv')\n",
        "import argparse\np = argparse.ArgumentParser()\np.add_argument('--input', default='data/a.csv')\n",
    ],
)
def test_ways_to_name_an_ignored_file(tmp_path: Path, script: str) -> None:
    project(tmp_path, script, "data/\n", "data/a.csv")
    assert missing(tmp_path) == ("data/a.csv",)


@pytest.mark.parametrize(
    "script",
    [
        "import torch\ntorch.save(m, 'out/a.pt')\n",
        "import os, torch\np = os.path.join('out', 'a.pt')\ntorch.save(m, p)\n",
        "import torch\nif resume: torch.load('out/a.pt')\ntorch.save(m, 'out/a.pt')\n",
        "with open('out/a.pt', 'w') as f: pass\n",
        "from pathlib import Path\n(Path(d) / 'a.pt').open('a').write('x')\n",
        "from transformers import TrainingArguments\nTrainingArguments(output_dir='./out')\n",
        "import argparse\np = argparse.ArgumentParser()\np.add_argument('--save', default='out/a.pt')\n",
        "out_dir = 'out/'\n",
        "paths = [args.output_dir / 'a.pt']\nfor p in paths: keep(p)\n",
        "import os\nkeep(os.path.join(args.output_dir, 'a.pt'))\n",
        "from torchvision import datasets\ndatasets.MNIST('./out', download=True)\n",
        "print('out')\nx['a'] = 'model'\n",
    ],
)
def test_files_the_script_makes_or_downloads_are_not_reported(tmp_path: Path, script: str) -> None:
    project(tmp_path, script, "out/\n", "out/a.pt")
    assert missing(tmp_path) == ()


def test_unrelated_ignored_files_are_not_reported(tmp_path: Path) -> None:
    project(tmp_path, "print('hello')\n", "*.csv\n*.pt\n", "old.csv", "runs/best.pt")
    assert missing(tmp_path) == ()


def test_a_path_given_as_an_argument(tmp_path: Path) -> None:
    project(tmp_path, "print(1)\n", "weights/\nout/\n", "weights/w.pt", "out/a.txt")
    assert missing(tmp_path, "--weights", "weights/w.pt") == ("weights/w.pt",)
    assert missing(tmp_path, "--weights=./weights") == ("weights/w.pt",)
    assert missing(tmp_path, "--output_dir", "out") == ()
    assert missing(tmp_path, "--out=out") == ()


def test_leftovers_of_an_earlier_run(tmp_path: Path) -> None:
    script = "import os, torch\ntorch.load(os.path.join(d, 'best.pt'))\nROOT = 'data'\n"
    project(tmp_path, script, "*.pt\ndata/\n", "runs/exp/best.pt", "mine/best.pt")
    assert missing(tmp_path) == ("mine/best.pt",)
    assert missing(tmp_path, "--save_dir", "mine") == ()
    assert missing(tmp_path, "--resume", "runs/exp/best.pt") == ("mine/best.pt", "runs/exp/best.pt")


def test_a_default_folder_for_results(tmp_path: Path) -> None:  # yolov5's --project
    project(tmp_path, "add_argument('--project', default='runs/train')\n", "runs/\n", "runs/train/exp/a.csv")
    assert missing(tmp_path) == ()


def test_the_most_specific_folder_counts(tmp_path: Path) -> None:
    project(tmp_path, "ROOT = 'data'\n", "data/\n", "data/a/1.jpg", "data/b/1.jpg")
    assert missing(tmp_path, "data/a") == ("data/a/1.jpg",)


def test_a_loose_wildcard_does_not_match_everything(tmp_path: Path) -> None:
    project(tmp_path, "glob('*/*')\nglob('**/*.csv')\n", "x/\n", "x/a.csv")
    assert missing(tmp_path) == ()


def test_output_named_defaults(tmp_path: Path) -> None:
    script = "def setup(out_dir='out/a', *, log_dir='out/b'): pass\nsave_to: str = 'out/c'\nsetup()\n"
    project(tmp_path, script, "out/\n", "out/a/1", "out/b/1", "out/c/1")
    assert missing(tmp_path) == ()


def test_an_imported_file_that_is_ignored(tmp_path: Path) -> None:
    project(tmp_path, "import settings\n", "settings.py\nunused.py\n", "settings.py", "unused.py")
    assert missing(tmp_path) == ("settings.py",)


def test_only_what_the_script_reaches_counts(tmp_path: Path) -> None:
    project(tmp_path, "import used\n", "*.csv\n", "a.csv", "b.csv")
    (tmp_path / "used.py").write_text("open('a.csv')\n")
    (tmp_path / "other.py").write_text("open('b.csv')\n")
    assert missing(tmp_path) == ("a.csv",)


def test_paths_relative_to_the_script(tmp_path: Path) -> None:
    project(tmp_path, "", "data/\n", "dcgan/data/a.csv")
    (tmp_path / "dcgan" / "main.py").write_text("open('data/a.csv')\n")
    assert missing(tmp_path, entry="dcgan/main.py") == ("dcgan/data/a.csv",)


def test_credentials_and_environments_are_never_suggested(tmp_path: Path) -> None:
    project(tmp_path, "open('.env')\nopen('kaggle.json')\nopen('.venv/a.csv')\n", ".env\nkaggle.json\n.venv\n",
            ".env", "kaggle.json", ".venv/a.csv")  # fmt: skip
    assert missing(tmp_path) == ()


def test_folders_sent_with_data_are_not_reported(tmp_path: Path) -> None:
    project(tmp_path, "open('data/a.csv')\n", "data/\n", "data/a.csv")
    assert missing(tmp_path, skip=(tmp_path / "data",)) == ()


def test_files_added_to_git_are_sent(tmp_path: Path) -> None:
    project(tmp_path, "open('data/a.csv')\n", "data/\n", "data/a.csv")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-f", "data"], check=True)
    assert missing(tmp_path) == ()


def test_a_folder_without_git_leaves_nothing_out(tmp_path: Path) -> None:
    (tmp_path / "train.py").write_text("open('a.csv')\n")
    (tmp_path / "a.csv").write_text("1")
    assert missing(tmp_path) == ()


def test_the_message_says_what_to_do() -> None:
    small = str(NotSent(("data/a.csv", "data/b.csv"), 2_000_000))
    assert "data/a.csv and 1 more file (2.0 MB)" in small and "git add -f data" in small
    apart = str(NotSent(("data/a.csv", "w.pt"), 1_500))
    assert "(1.5 KB)" in apart and "git add -f data/a.csv w.pt" in apart
    big = str(NotSent(("data/a.csv",), 900_000_000))
    assert "--data" in big and "git add" not in big
