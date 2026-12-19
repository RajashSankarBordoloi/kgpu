# Security

## Reporting a vulnerability

Please report security problems privately through GitHub: on the repository's Security tab, choose "Report a
vulnerability". Don't open a public issue. You should get an answer within a week.

Only the latest release gets fixes.

## How kgpu handles your credentials and code

- kgpu never reads or stores your Kaggle credentials itself. Login goes through Kaggle's own `kaggle` package,
  which finds them in its documented places (`~/.kaggle/access_token`, `kaggle.json`, environment variables or
  `kaggle auth login`).
- Credential values are redacted from kgpu's output, logs and error messages, including `--debug`.
- Projects are packed without credential files (`kaggle.json`, `access_token`, `.env`, `*.pem`, `*.key`, `id_rsa*`),
  even when git tracks them, and without virtual environments, caches and `outputs/`.
- Everything kgpu creates on Kaggle (notebooks, datasets) is private to your account.
- Kaggle Secrets passed with `--secret` are read inside the job by Kaggle's own client; only their names appear in
  the job's script, logs and run records.
- The URLs of a `kgpu shell` session carry an access token; kgpu never logs them and shows one only when you ask
  (`:url`).
