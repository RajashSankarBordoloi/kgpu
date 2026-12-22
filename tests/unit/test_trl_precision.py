"""TRL's default precision (bf16) stops on a T4: measured cases in research/raw/trl-precision-2026-12-22."""

from pathlib import Path

import pytest

from kgpu.trl_precision import crash_warning

SFT = (
    "from trl import SFTConfig, SFTTrainer\n"
    "args = SFTConfig(output_dir='o'{})\n"
    "SFTTrainer(model='m', args=args).train()\n"
)


def warning(root: Path, script: str, *args: str, **files: str) -> str:
    (root / "train.py").write_text(script)
    for name, text in files.items():
        (root / name.replace("__", ".")).write_text(text)
    names = [p.name for p in root.iterdir() if p.is_file()]
    return crash_warning(root, names, "train.py", list(args)) or ""


@pytest.mark.parametrize("name", ["SFT", "DPO", "KTO", "GRPO", "RLOO", "Distillation"])
def test_the_default_precision_is_reported(tmp_path: Path, name: str) -> None:
    found = warning(tmp_path, SFT.format("").replace("SFT", name))
    assert f"{name}Trainer" in found and f"fp16=True in {name}Config" in found


@pytest.mark.parametrize("setting", ["bf16=True", "fp16=False", "fp16=False, bf16=True"])
def test_bf16_switched_on(tmp_path: Path, setting: str) -> None:
    assert warning(tmp_path, SFT.format(f", {setting}"))


@pytest.mark.parametrize(
    "setting",
    ["fp16=True", "bf16=False", "fp16=True, bf16=False", "fp16=not ok(), bf16=ok()", "**{'fp16': True}", "bf16=flag"],
)
def test_quiet_when_the_script_chooses_something_else(tmp_path: Path, setting: str) -> None:
    assert warning(tmp_path, SFT.format(f", {setting}")) == ""


def test_quiet_when_set_on_the_config_later(tmp_path: Path) -> None:
    assert warning(tmp_path, SFT.format("").replace("SFTTrainer(model", "args.fp16 = True\nSFTTrainer(model")) == ""


@pytest.mark.parametrize(
    "script",
    [
        "from transformers import Trainer\nTrainer(model=m).train()\n",
        "from trl import RewardConfig, RewardTrainer\nRewardTrainer(model='m').train()\n",  # trains on a T4
        "import unsloth\nfrom unsloth import FastLanguageModel\nfrom trl import SFTTrainer\n"
        "FastLanguageModel.from_pretrained('m')\nSFTTrainer(model=m).train()\n",  # replaces TRL's parts; not tested
    ],
)
def test_quiet_for_code_it_does_not_apply_to(tmp_path: Path, script: str) -> None:
    assert warning(tmp_path, script) == ""


def test_quiet_for_a_function_that_is_not_called(tmp_path: Path) -> None:
    helpers = "from trl import SFTTrainer\ndef fine_tune():\n    SFTTrainer(model='m').train()\n"
    assert warning(tmp_path, "import helpers\n", helpers__py=helpers) == ""
    assert warning(tmp_path, "import helpers\nhelpers.fine_tune()\n", helpers__py=helpers)


LOADED = (
    "import torch\nfrom transformers import AutoModelForCausalLM\nfrom trl import SFTConfig, SFTTrainer\n"
    "model = AutoModelForCausalLM.from_pretrained('m'{})\n"
    "SFTTrainer(model=model, args=SFTConfig({}){}).train()\n"
)


@pytest.mark.parametrize(
    ("load", "settings", "more", "said"),
    [  # each line was run on a Kaggle T4
        (", dtype=torch.bfloat16", "", "", "fp16=True in SFTConfig and load the model with dtype=torch.float32"),
        (", dtype=torch.bfloat16", "fp16=True", "", "loaded in bf16"),
        (", torch_dtype='float16'", "fp16=True", "", "loaded in fp16"),
        (", dtype=torch.bfloat16", "bf16=False", "", "and set fp16=True"),
        (", dtype=torch.float32", "fp16=True", "", ""),
        (", dtype=torch.bfloat16", "fp16=True", ", peft_config=lora", ""),
        (", dtype=torch.float16, quantization_config=q", "fp16=True", "", ""),
        (", dtype=torch.bfloat16", "bf16=False", ", peft_config=lora", "also set fp16=True"),
        (", dtype=torch.bfloat16, quantization_config=q", "bf16=False", "", "also set fp16=True"),
        (", dtype=torch.bfloat16", "", ", peft_config=lora", "fp16=True in SFTConfig"),
        (", dtype=torch.float16", "bf16=False", "", ""),  # runs, though the loss may grow without a scaler
        ("", "fp16=True", "", ""),  # depends on how the model was saved: BERT-like models are float32
        (", dtype=torch.bfloat16", "fp16=not ok(), bf16=ok()", "", ""),
    ],
)
def test_a_model_the_script_loads_itself(tmp_path: Path, load: str, settings: str, more: str, said: str) -> None:
    found = warning(tmp_path, LOADED.format(load, settings, more))
    assert said in found and bool(found) == bool(said)


def test_a_subclass_in_another_file(tmp_path: Path) -> None:
    script = "from mine import MyTrainer\nMyTrainer(model='m').train()\n"
    mine = "from trl import SFTTrainer\nclass MyTrainer(SFTTrainer):\n    pass\n"
    assert "SFTTrainer" in warning(tmp_path, script, mine__py=mine)


@pytest.mark.parametrize(
    ("args", "reported"),
    [
        ([], True),
        (["--fp16"], False),
        (["--fp16", "True"], False),
        (["--fp16=true"], False),
        (["--bf16", "false"], False),
        (["--fp16", "False"], True),
        (["--bf16", "--lr", "1"], True),
        (["--config", "sft.yaml"], False),
        (["--config", "other.yaml"], True),
    ],
)
def test_settings_from_the_command_line(tmp_path: Path, args: list[str], reported: bool) -> None:
    script = (
        "from trl import SFTConfig, SFTTrainer, TrlParser\n"
        "(a,) = TrlParser(SFTConfig).parse_args_and_config()\n"
        "SFTTrainer(args=a)\n"
    )
    found = warning(tmp_path, script, *args, sft__yaml="lr: 1\nfp16: true\n", other__yaml="lr: 1\n")
    assert bool(found) is reported


@pytest.mark.parametrize(
    ("pin", "reported"),
    [
        ("trl", True), ("trl>=1.0", True), ("trl==1.20.0", True), ("trl==1.15.0", True), ("trl~=1.14", True),
        ("trl==1.14.2", False), ("trl<1.15", False), ("trl <= 1.14.2", False), ("trl[peft]==0.24.0", False),
        ("trl~=1.14.0", False), ("# trl==1.14.2\ntrl", True), ("other-trl==0.1\ntrl", True),
    ],
)  # fmt: skip
def test_versions_before_the_problem(tmp_path: Path, pin: str, reported: bool) -> None:
    assert bool(warning(tmp_path, SFT.format(""), requirements__txt=pin + "\n")) is reported


def test_a_version_in_pyproject(tmp_path: Path) -> None:
    project = '[project]\nname = "x"\nversion = "1"\ndependencies = ["torch", "trl==1.14.2"]\n'
    assert warning(tmp_path, SFT.format(""), pyproject__toml=project) == ""
