# Data and secrets

[Back to the README](../README.md)

## Data

```console
kgpu run train.py --data ./data                 # a local folder: uploaded once, as a private dataset
kgpu run train.py --data owner/dataset          # a Kaggle dataset
kgpu run train.py --data competition:titanic    # a competition you joined
kgpu run train.py --data model:owner/model/framework/variation
```

A folder is uploaded again only when it changes. You can give `--data` several times.

Your program finds its inputs through environment variables, so the same code runs on your machine and on Kaggle:

```python
import json, os

data_dir = os.environ.get("KGPU_DATA", "./data")  # the first --data input
inputs = json.loads(os.environ.get("KGPU_INPUTS", "{}"))  # all inputs: {name: path}
```

Kaggle unpacks uploaded zip files, so a folder arrives with the same files you have locally.

Don't change a `--data` folder while a `--chain` is running. The next run would upload the changed copy.

## Packages without internet

With `--no-internet`, or `internet = false` in `kgpu.toml`, pip cannot download anything in the job. Packages that Kaggle's
machine already has are no problem. Send the others along as wheels, in a folder of your project:

```console
pip download einops -d wheels --no-deps --only-binary :all: --python-version 3.13 --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64
```

Then tell pip to look there, too, in `requirements.txt`:

```text
--find-links wheels
einops
```

- `--no-deps` leaves out what the package itself needs. If Kaggle does not have that either, download it the same way.
- The folder must not be ignored by git: `kgpu files` shows what is sent. A project can have 200 MB; for more, see below.
- `kgpu try train.py --no-internet` tests it for free.

## Secrets

Keep tokens out of your code. Kaggle stores secrets per notebook. Your project's notebook (`kgpu-<folder>`) exists
once it has run at least once.

1. Run once with `--secret NAME`, or add `secrets = ["NAME"]` to `kgpu.toml`. kgpu warns that the secret is
   missing, and your program still starts.
2. Open the link that kgpu shows as "Online" when the run starts. Choose **Edit > Add-ons > Secrets** and attach the secret.
3. Every later run receives it as the environment variable `NAME`.

kgpu reads secrets through Kaggle's own client, inside the job. Only the secret names appear in its logs.
