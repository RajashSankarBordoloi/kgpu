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

## Secrets

Keep tokens out of your code. Kaggle stores secrets per notebook. Your project's notebook (`kgpu-<folder>`) exists
once it has run at least once.

1. Run once with `--secret NAME`, or add `secrets = ["NAME"]` to `kgpu.toml`. kgpu warns that the secret is
   missing, and your program still starts.
2. Open the link that kgpu shows as "Online" when the run starts. Choose **Edit > Add-ons > Secrets** and attach the secret.
3. Every later run receives it as the environment variable `NAME`.

kgpu reads secrets through Kaggle's own client, inside the job. Only the secret names appear in its logs.
