"""Fine-tune DistilBERT on IMDB movie reviews (positive/negative) with the Hugging Face Trainer: a kgpu example.

    kgpu run train.py --smoke     a few steps on a free CPU session
    kgpu run train.py             kgpu sees the Trainer and starts it with torchrun on both GPUs, so the Trainer
                                  uses DistributedDataParallel (started with plain python it would fall back to the
                                  slower nn.DataParallel)

As written it reached 91.1% accuracy on 5,000 test reviews after 72 s of training (2x T4, 0.04 h of GPU quota).

The fine-tuned model is saved to model/ in the run's outputs (about 270 MB): add --exclude "model/*" to leave it
on Kaggle. The KgpuLog callback sends the Trainer's loss and evaluation numbers to kgpu's live charts.
Everything it imports is already installed on Kaggle; on your own machine: pip install torch transformers datasets.
"""

import os
import tempfile

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

import kgpu

SMOKE = os.environ.get("KGPU_SMOKE") == "1"  # set by `kgpu run --smoke`
MODEL = "distilbert-base-uncased"
TRAIN_SIZE, TEST_SIZE = (64, 64) if SMOKE else (20_000, 5_000)


class KgpuLog(TrainerCallback):
    """Forward the Trainer's logged numbers (loss, learning rate, eval accuracy) to kgpu.log()."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        numbers = {k: float(v) for k, v in (logs or {}).items() if isinstance(v, int | float)}
        if state.is_world_process_zero and numbers:
            kgpu.log(step=state.global_step, total_steps=state.max_steps, **numbers)


def accuracy(prediction) -> dict[str, float]:
    return {"accuracy": float((np.argmax(prediction.predictions, axis=1) == prediction.label_ids).mean())}


def main() -> None:
    args = TrainingArguments(
        output_dir=os.path.join(tempfile.gettempdir(), "hf-out"),  # Trainer's own checkpoints: not kept
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        learning_rate=5e-5,
        num_train_epochs=1,
        max_steps=4 if SMOKE else -1,
        warmup_steps=0.06,  # a fraction of all steps (transformers 5 replaced warmup_ratio with this)
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),  # fp16 mixed precision on the T4s (bf16 would be emulated: slower)
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=1 if SMOKE else 25,
        dataloader_num_workers=2,
        ddp_find_unused_parameters=False,  # every parameter is used: skip DDP's extra search each step
        report_to="none",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    with args.main_process_first(desc="prepare data"):  # one process downloads and tokenizes, the others reuse it
        data = load_dataset("stanfordnlp/imdb")
        train = data["train"].shuffle(seed=0).select(range(TRAIN_SIZE))
        test = data["test"].shuffle(seed=0).select(range(TEST_SIZE))
        train, test = (
            split.map(lambda batch: tokenizer(batch["text"], truncation=True, max_length=256), batched=True)
            for split in (train, test)
        )
    trainer = Trainer(
        model=AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2),
        args=args,
        train_dataset=train,
        eval_dataset=test,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=accuracy,
        callbacks=[KgpuLog()],
    )
    trainer.train()
    if trainer.is_world_process_zero():
        print(f"distributed: {args.parallel_mode}, processes: {args.world_size}, fp16: {args.fp16}")
    trainer.save_model("model")  # the current folder is the run's outputs on Kaggle
    tokenizer.save_pretrained("model")
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
