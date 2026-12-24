# kgpu and Kaggle's own tools

[Back to the README](../README.md)

Kaggle has a [command-line tool](https://github.com/Kaggle/kaggle-cli) and an
[MCP server](https://www.kaggle.com/blog/kaggles-official-mcp-server/), which lets AI assistants save, run and cancel
notebooks. You don't need kgpu if your code is a single file or a notebook, or if you like working in the browser.

kgpu saves you work when you train a project again and again:

| | Kaggle's command-line tool | kgpu |
|---|---|---|
| What it sends | one code file | the whole project |
| Your script's arguments | no | yes |
| Both GPUs | you set it up in your code | started for you, if your code supports it |
| Many experiments | one run each, or your own code | `kgpu sweep`: one on each GPU, with a results table |
| Cancel a run | on the website, or through the MCP server | `kgpu stop` |

Kaggle's tool can also choose the two T4s, set a time limit, follow the log, download the results and show your GPU hours.
Everything kgpu does could be built with it; kgpu is that work, done and tested.

Compared in December 2026 with version 2.2.6 of Kaggle's tool, which may have learned more since.
