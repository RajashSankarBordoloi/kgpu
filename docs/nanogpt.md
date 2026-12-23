# Example: train nanoGPT

[Back to the README](../README.md)

This example takes a project that knows nothing about kgpu, [nanoGPT](https://github.com/karpathy/nanoGPT), and trains it
on Kaggle without changing its code. nanoGPT's smallest setup trains a 10.65-million-parameter GPT to write
Shakespeare-style text one character at a time. We train it twice in one session, with two learning rates, to compare
them.

**You need:** kgpu installed and signed in (see the [README](../README.md#start)), git, and Python with
`numpy` and `requests`. You don't need a GPU.

**It costs:** 0.23 GPU hours of your weekly 30, and about 14 minutes once Kaggle starts the session.

## 1. Get the code and prepare the data

```console
git clone https://github.com/karpathy/nanoGPT
cd nanoGPT
python data/shakespeare_char/prepare.py     # downloads 1 MB of Shakespeare, writes train.bin and val.bin
git add -f data/shakespeare_char            # lets kgpu send those files
```

The last line matters. In a git repository, kgpu skips files that `.gitignore` lists, and nanoGPT's lists the data files.
Adding them with `-f` includes them; you don't need to commit. If you forget, kgpu warns before the run. This suits small
files like these. For bigger data, use [`--data`](data-and-secrets.md).

## 2. Describe the two experiments

Save this as `sweep.toml` in the `nanoGPT` folder:

```toml
script = "train.py"

[[experiment]]
name = "lr-1e-3"
args = ["config/train_shakespeare_char.py", "--dtype=float16", "--learning_rate=1e-3"]

[[experiment]]
name = "lr-3e-3"
args = ["config/train_shakespeare_char.py", "--dtype=float16", "--learning_rate=3e-3"]

[result]
name = "val loss"
best = "min"
pattern = 'step (?P<step>\d+): .*val loss (?P<value>[\d.]+)'
```

`[result]` tells kgpu to rank the experiments by the validation loss that nanoGPT prints; lower is better.

Each `args` list is what you would type after `python train.py`. The parts are nanoGPT's own options:

- `config/train_shakespeare_char.py` is nanoGPT's configuration for this model: 5,000 training iterations.
- `--learning_rate` is the one setting that differs. `1e-3` is nanoGPT's choice for this model; `3e-3` is three times higher.
- `--dtype=float16` makes training about 5 times faster on a T4. Without it nanoGPT picks bf16, because PyTorch reports
  that the T4 supports it, but the T4 has no fast bf16. We measured about 0.09 s per iteration with fp16 and 0.48 s with bf16.

## 3. Run it

```console
kgpu sweep
```

kgpu sends the project to Kaggle, starts one experiment on each T4, and prints both outputs as they arrive:

```text
[lr-1e-3] step 1750: train loss 1.0977, val loss 1.4549
[lr-1e-3] saving checkpoint to out-shakespeare-char
[lr-3e-3] step 1750: train loss 1.1527, val loss 1.4643
```

Before it starts, kgpu warns that `train.py` mentions bf16, which is slow on a T4. You can ignore that here: this check
reads the code, not the `args`, and `--dtype=float16` already avoids bf16. kgpu warns again during the run
only if the training really uses bf16.

You can press Ctrl-C or close the terminal: the run continues on Kaggle. `kgpu attach` picks it up again and downloads
the results when it ends.

## 4. Read the results

![Line chart of loss against iteration for both learning rates. Training loss falls throughout, to 0.62 and 0.70. Validation loss falls to about 1.46 near iterations 1750 to 2500, then rises to 1.69 and 1.63](nanogpt-sweep.png)

Training loss measures the text the model learns from. Validation loss measures text it has not seen, so it is the one to
compare. Lower is better. At the end kgpu prints these numbers as a table, best first (`kgpu compare` shows it again):

| Learning rate | Lowest validation loss | At iteration | Validation loss at the end (5,000) |
|---|---|---|---|
| `1e-3` | 1.4549 | 1,750 | 1.6948 |
| `3e-3` | 1.4567 | 2,500 | 1.6334 |

- **Neither learning rate wins.** The lowest losses differ by 0.002. In an earlier run of the same comparison with bf16,
  `3e-3` was ahead by 0.008. A gap that changes sign between runs is noise.
- **Both models overfit.** After about 2,000 iterations they start to memorize the training text, and validation loss
  rises. nanoGPT expects this on so little text, and saves a checkpoint only when validation loss improves, so you get
  the best model and not the last one.

## 5. Use the trained model

The results are on your machine, one folder per experiment:

```text
outputs/1-sweep/experiments/lr-1e-3/out-shakespeare-char/ckpt.pt
outputs/1-sweep/experiments/lr-3e-3/out-shakespeare-char/ckpt.pt
```

nanoGPT's `sample.py` writes new text with a checkpoint. This runs on your own computer, without a GPU. It needs
`pip install torch numpy tiktoken`. If your sweep has another number (see `kgpu runs`), change it in the path:

```console
python sample.py --out_dir=outputs/1-sweep/experiments/lr-1e-3/out-shakespeare-char --device=cpu --num_samples=1
```

Our checkpoint wrote:

```text
VOLUMNIA:
Help, till her!
Away! what hast thou spoken to tarry her with than
thou law our goodness? and what? brave me with me?

CORIOLANUS:
Good she is, I would not the people.
```

The names and the layout are right, and most of the words are real. The sentences make little sense, which is normal for a
model this small.

To try your own ideas, add more `[[experiment]]` tables with new names to `sweep.toml`. `kgpu sweep --rest` runs only the
new ones and puts them into the same table.

<details>
<summary>Exact versions and measurements</summary>

- Measured on 2026-12-22 with kgpu 0.4.0, nanoGPT commit `3adf61e`, PyTorch 2.11.0 and 2x Tesla T4.
- The program ran for 818 s and used 0.23 GPU hours for both experiments together. The same sweep without
  `--dtype=float16` ran for 4,157 s and used 1.16 GPU hours.
- Each learning rate was trained once per sweep, with nanoGPT's fixed random seed. Your numbers can differ slightly.

</details>
