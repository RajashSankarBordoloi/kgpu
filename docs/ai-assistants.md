# AI coding assistants

[Back to the README](../README.md)

`kgpu guide` prints a guide that teaches an AI coding assistant to use kgpu well: test for free first, ask you before it
spends GPU time, limit each run, and report the real results. It uses the open
[Agent Skills](https://agentskills.io) format. Save it in your project, in the folder your assistant reads:

```console
kgpu guide --save .agents/skills       # Codex, Gemini CLI, GitHub Copilot
kgpu guide --save .claude/skills       # Claude Code
```

For all your projects, use the same folder in your home directory, e.g. `~/.agents/skills`. The guide gives advice; it
does not stop an assistant from running commands. Set your assistant to ask before it runs them.

The saved guide does not change when you update kgpu. Save it again then, or your assistant follows the old one:

```console
kgpu guide --save .claude/skills --replace
```
