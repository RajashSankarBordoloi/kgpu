"""Train a small ResNet on CIFAR-10, set up the way that runs fastest on Kaggle's 2x T4 (written by `kgpu init`).

    kgpu try train.py             test it for free first, without a GPU (a few batches)
    kgpu run train.py             both GPUs: kgpu starts it with torchrun because it calls init_process_group

As written it reached 93.3% test accuracy in 24 epochs, 3 minutes, 0.05 h of GPU quota (2x T4).

What makes it fast on T4s (measured with kgpu's own benchmarks):
- both GPUs with DistributedDataParallel (DataParallel scales worse), gradients sent as fp16;
- fp16 mixed precision with a GradScaler: 2.5-3.9x faster than fp32 on a T4 (bf16 is emulated there: slower);
- channels_last memory layout for convolutions;
- the data kept on the GPU and augmented there: Kaggle's 4 CPUs are too slow to feed two T4s image by image.
  (Data too big for GPU memory: use a DataLoader with num_workers=2 per GPU and pin_memory=True instead.)
What makes it safe: kgpu.Checkpointer saves every 20 minutes and when the time limit is near, and resumes from the
newest checkpoint, also in the next run of `kgpu run --chain N`. kgpu.log() feeds the live loss/accuracy charts.
What keeps the numbers honest: 5,000 training images are held back for validation. val_acc is there to compare settings;
the test images are used once, at the end, so test_acc says how good the model is on images nothing was chosen by.
Replace the model and the data loading with your own; keep the structure. Running it on your own machine needs
`pip install torch datasets`.
"""

import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import disable_progress_bars, load_dataset
from torch import nn
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel

import kgpu

SMOKE = os.environ.get("KGPU_SMOKE") == "1"  # set by `kgpu try`
EPOCHS = 1 if SMOKE else 24
BATCH_PER_GPU = 64 if SMOKE else 256
LR = 0.2  # peak of the one-cycle schedule, for the total batch of both GPUs
SMOOTHING = 0.1  # label smoothing, in training and validation alike: with it, no loss gets below 0.50
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def setup() -> tuple[torch.device, int, int]:
    """-> (device, rank, world size). torchrun sets RANK/LOCAL_RANK/WORLD_SIZE; plain python runs one process."""
    cuda = torch.cuda.is_available()
    if "RANK" not in os.environ:
        return torch.device("cuda" if cuda else "cpu"), 0, 1
    local = int(os.environ["LOCAL_RANK"])
    if cuda:
        torch.cuda.set_device(local)
    # device_id tells NCCL which GPU this process owns (otherwise it guesses, with a warning)
    dist.init_process_group("nccl" if cuda else "gloo", device_id=torch.device("cuda", local) if cuda else None)
    return torch.device("cuda", local) if cuda else torch.device("cpu"), dist.get_rank(), dist.get_world_size()


def load_cifar10(device: torch.device, rank: int, world: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{"train"|"val"|"test": (uint8 images N x 32 x 32 x 3, labels)} on the device. Hugging Face's copy downloads in
    seconds on Kaggle (the original Toronto mirror took minutes)."""
    disable_progress_bars()  # they last a second here; remove this line for data that takes long to load
    if rank == 0:
        load_dataset("uoft-cs/cifar10")  # one process downloads; the others then read the local cache
    if world > 1:
        dist.barrier()
    data = {}
    for split, ds in load_dataset("uoft-cs/cifar10").items():
        if SMOKE:
            ds = ds.select(range(512))
        images = np.stack([np.asarray(img) for img in ds["img"]])
        data[split] = (torch.from_numpy(images).to(device), torch.tensor(ds["label"], device=device))
    images, labels = data["train"]  # CIFAR-10 has no validation images: hold some back, the same ones in every run
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(0)).to(device)
    held_back, rest = order[: len(labels) // 10], order[len(labels) // 10 :]
    data["train"], data["val"] = (images[rest], labels[rest]), (images[held_back], labels[held_back])
    return data


def prepare(images: torch.Tensor, train: bool) -> torch.Tensor:
    """uint8 NHWC -> normalised float NCHW (channels_last); for training, random crop (4 px padding) and flip."""
    mean = torch.tensor(MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=images.device).view(1, 3, 1, 1)
    x = (images.permute(0, 3, 1, 2).float() / 255 - mean) / std
    if train:
        n, size = x.shape[0], x.shape[-1]
        x = F.pad(x, (4, 4, 4, 4), mode="reflect")
        rows = torch.randint(0, 9, (n, 1), device=x.device) + torch.arange(size, device=x.device)
        cols = torch.randint(0, 9, (n, 1), device=x.device) + torch.arange(size, device=x.device)
        batch = torch.arange(n, device=x.device)[:, None, None, None]
        chans = torch.arange(3, device=x.device)[None, :, None, None]
        x = x[batch, chans, rows[:, None, :, None], cols[:, None, None, :]]
        x = torch.where(torch.rand(n, 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)
    return x.contiguous(memory_format=torch.channels_last)


def conv_bn(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True))


class Residual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(conv_bn(channels, channels), conv_bn(channels, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class Scale(nn.Module):
    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.factor


def resnet9(classes: int = 10) -> nn.Module:
    """The small ResNet of the DAWNBench CIFAR-10 entries. The final 0.125 scale keeps the max-pooled logits small
    so the first high-learning-rate steps do not diverge."""
    return nn.Sequential(
        conv_bn(3, 64),
        conv_bn(64, 128), nn.MaxPool2d(2), Residual(128),
        conv_bn(128, 256), nn.MaxPool2d(2),
        conv_bn(256, 512), nn.MaxPool2d(2), Residual(512),
        nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(512, classes, bias=False), Scale(0.125),
    )  # fmt: skip


def evaluate(
    model: nn.Module, images: torch.Tensor, labels: torch.Tensor, rank: int, world: int
) -> tuple[float, float]:
    """(accuracy, loss); each process scores its share of the images and the sums are added up."""
    model.eval()
    sums = torch.zeros(3, device=images.device)  # [right, loss, images]
    mine = torch.arange(rank, len(labels), world, device=images.device)
    with torch.no_grad(), torch.autocast(images.device.type, dtype=torch.float16, enabled=images.is_cuda):
        for idx in mine.split(1024):
            scores = model(prepare(images[idx], train=False))
            loss = F.cross_entropy(scores, labels[idx], label_smoothing=SMOOTHING, reduction="sum")
            right = (scores.argmax(1) == labels[idx]).sum()
            sums += torch.stack([right.float(), loss.float(), torch.tensor(float(len(idx)), device=idx.device)])
    if world > 1:
        dist.all_reduce(sums)
    model.train()
    return (sums[0] / sums[2]).item(), (sums[1] / sums[2]).item()


def main() -> None:
    device, rank, world = setup()
    cuda = device.type == "cuda"
    data = load_cifar10(device, rank, world)
    train_images, train_labels = data["train"]
    steps_per_epoch = len(train_labels) // world // BATCH_PER_GPU

    model = resnet9().to(device, memory_format=torch.channels_last)
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[device.index] if cuda else None)
        if cuda:  # send gradients between the GPUs as fp16: half the traffic
            model.register_comm_hook(None, default_hooks.fp16_compress_hook)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, nesterov=True, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS, steps_per_epoch=steps_per_epoch
    )
    scaler = torch.amp.GradScaler(device.type, enabled=cuda)

    ckpt = kgpu.Checkpointer(every="20m")
    start = ckpt.load_latest(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)
    for epoch in range(start, EPOCHS):
        # The same shuffle on every process (seeded by the epoch); each takes every world-th sample of it.
        order = torch.randperm(len(train_labels), generator=torch.Generator().manual_seed(epoch)).to(device)
        mine = order[rank::world][: steps_per_epoch * BATCH_PER_GPU]
        total = torch.zeros(2, device=device)  # [loss sum, batches]
        for idx in mine.split(BATCH_PER_GPU):
            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                loss = F.cross_entropy(model(prepare(train_images[idx], train=True)), train_labels[idx],
                                       label_smoothing=SMOOTHING)  # fmt: skip
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += torch.stack([loss.detach().float(), torch.ones((), device=device)])
        val_acc, val_loss = evaluate(model, *data["val"], rank, world)
        # The live view shows the first three. If train_loss keeps falling while val_loss rises, the model memorizes.
        kgpu.log(step=epoch, total_steps=EPOCHS, val_acc=val_acc, train_loss=(total[0] / total[1]).item(),
                 val_loss=val_loss, lr=scheduler.get_last_lr()[0])  # fmt: skip
        # Every process calls due()/should_stop() at the same point: they agree through one tiny all-reduce.
        if ckpt.due(epoch):
            ckpt.save(epoch, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)
        if ckpt.should_stop():
            break
    else:  # trained to the end, not stopped by the time limit
        kgpu.log(test_acc=evaluate(model, *data["test"], rank, world)[0])
    if rank == 0:
        weights = model.module if isinstance(model, DistributedDataParallel) else model
        torch.save(weights.state_dict(), "model.pt")  # the current folder is the run's outputs on Kaggle
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
