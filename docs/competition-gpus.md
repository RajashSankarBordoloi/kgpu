# GPUs that a competition lends

[Back to the README](../README.md)

Some Kaggle competitions lend their participants a stronger GPU than the two T4s of a normal run. The competition's own
pages say which one, and what the rules are. Join it on kaggle.com first, then name both:

```console
kgpu run train.py --accelerator NvidiaRtxPro6000 --data competition:NAME --no-internet --time 1h
```

`kgpu sweep` takes the same options. To keep them for a project, put them in `kgpu.toml`:

```toml
accelerator = "NvidiaRtxPro6000"
data = ["competition:NAME"]
internet = false
```

**Read the rules first.** Some of these competitions say that using their GPU for anything else can get your account banned.
kgpu refuses a run that names no competition, but it cannot know what your code is for.

## Which name

kgpu passes the name on as you write it. Kaggle lists its names in the
[documentation of its own tool](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md). Besides the T4s, the list of
September 2026 has `NvidiaL4`, `NvidiaL4X1`, `NvidiaTeslaA100`, `NvidiaH100` and `NvidiaRtxPro6000`. Kaggle says that some
are only for participants of certain competitions, and some only for its own admins. kgpu does not run on TPUs.

## If Kaggle gives you T4s instead

Kaggle does not reject a GPU that it does not lend you, or a name with a typing error. It gives you two T4s and says
nothing. kgpu looks at the machine first: if it finds T4s, it stops within seconds, before your script starts, and ends
with exit code `5`. Then check that you joined the competition, that it lends this GPU, that the name is right, and that
the internet is off if the rules ask for it.

## What is different on such a machine

- **GPU hours:** Kaggle can count this time faster than the time that passes, and can change the rate. kgpu cannot see
  the rate, so it shows the machine time, with a `?` in `kgpu runs`. Compare `kgpu quota` before and after a short run.
- **Number of GPUs:** kgpu counts them when the job starts. Code for several GPUs gets one process on each, and a sweep
  runs one experiment on each. `--gpus 1` starts one process; `--gpus 2` means the two T4s, so it is refused here.
- **Speed:** kgpu's advice about slow code was measured on T4s. For other GPUs it is not shown. bf16, for example, is slow
  on a T4 and fast on newer GPUs.
- **No internet:** see [packages without internet](data-and-secrets.md#packages-without-internet). `--chain` needs the
  internet, and so does the new try when Kaggle starts a run without a GPU.
- `kgpu try` works as always: free, without a GPU. Add `--no-internet` to it to test that everything your script needs is
  there. `kgpu shell` always runs on the T4s.

kgpu does not submit to a competition. Kaggle's own tool does: `kaggle competitions submit`.

## What was tested

Four real runs on a lent RTX Pro 6000, around New Year 2027 with kgpu 0.12.0 and 0.13.0. Each got a machine within
seconds, with one GPU of 96 GB, and ended without errors after 1 to 2.3 hours. Kaggle counted their hours about one to
one, which is no promise about the rate. Other GPUs, several GPUs at once and a sweep were only tested on simulated
machines. If you use one, please [tell us](https://github.com/RajashSankarBordoloi/kgpu/issues) how it went.
