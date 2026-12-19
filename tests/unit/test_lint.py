from pathlib import Path

from kgpu.lint import lint


def _project(tmp_path: Path, files: dict[str, str]) -> list[str]:
    for rel, text in files.items():
        (tmp_path / rel).write_text(text)
    return sorted(files)


def test_flags_bf16_dataparallel_and_missing_amp(tmp_path: Path) -> None:
    files = _project(
        tmp_path,
        {
            "train.py": "import torch\nmodel = torch.nn.DataParallel(net)\nx = x.to(torch.bfloat16)\nloss.backward()\n",
            "notes.txt": "bf16",
        },
    )
    found = [str(f) for f in lint(tmp_path, files)]
    assert found[0].startswith("train.py:2: nn.DataParallel")
    assert found[1].startswith("train.py:3: bfloat16")
    assert found[2].startswith("train.py: no mixed precision")
    assert len(found) == 3


def test_quiet_for_a_good_ddp_amp_script(tmp_path: Path) -> None:
    files = _project(
        tmp_path,
        {
            "train.py": (
                "# uses bf16? no: DataParallel( is mentioned only in this comment\n"
                "model = torch.nn.parallel.DistributedDataParallel(net)\n"
                "with torch.autocast('cuda', dtype=torch.float16):\n    loss = f()\nscaler.scale(loss).backward()\n"
            )
        },
    )
    assert lint(tmp_path, files) == []


def test_trainer_args_count_as_mixed_precision(tmp_path: Path) -> None:
    files = _project(tmp_path, {"t.py": "args = TrainingArguments(fp16=True)\ntrainer = Trainer(model, args)\n"})
    assert lint(tmp_path, files) == []
    files = _project(tmp_path, {"t.py": "args = TrainingArguments(bf16=True)\ntrainer = Trainer(model, args)\n"})
    assert [f.line for f in lint(tmp_path, files)] == [1, 0]  # bf16, and no fp16 found


def test_notebook_findings_name_the_cell(tmp_path: Path) -> None:
    import json

    cells = [
        {"cell_type": "markdown", "source": ["bf16 talk in prose is fine"]},
        {"cell_type": "code", "source": ["!pip install x\n", "import torch\n"]},
        {"cell_type": "code", "source": "model = torch.nn.DataParallel(net)\nloss.backward()"},
    ]
    files = _project(tmp_path, {"nb.ipynb": json.dumps({"cells": cells})})
    assert [str(f).split(":")[0] for f in lint(tmp_path, files)] == ["nb.ipynb (cell 3)", "nb.ipynb"]


def test_docstrings_are_prose_but_config_strings_count(tmp_path: Path) -> None:
    files = _project(
        tmp_path,
        {
            "m.py": (
                '"""Module notes: bf16 is slow on T4."""\n'
                "def f():\n"
                "    '''bfloat16 talk'''\n"
                "    return 1\n"
                'model = load(torch_dtype="bfloat16")\n'
            )
        },
    )
    assert [f.line for f in lint(tmp_path, files)] == [5]


def test_fp16_switched_on_by_an_expression_counts(tmp_path: Path) -> None:
    files = _project(tmp_path, {"t.py": "args = TrainingArguments(fp16=torch.cuda.is_available())\nTrainer(m, args)\n"})
    assert lint(tmp_path, files) == []
    files = _project(tmp_path, {"t.py": "args = TrainingArguments(fp16=False)\nTrainer(m, args)\n"})
    assert [f.message.split(":")[0] for f in lint(tmp_path, files)] == ["no mixed precision found"]
