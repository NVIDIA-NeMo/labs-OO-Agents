# nooa-cli

CLI for [nemo-oo-agents](https://github.com/NVIDIA-NeMo/labs-OO-Agents). Ships the `nooa` command with subcommands for running evaluations, browsing traces, and managing config.

## Install

```bash
uv add nooa-cli

# ...with numpy/pandas/plotly/scipy/sklearn pre-loaded into the LLM REPL
uv add "nooa-cli[datascience]"
```

`nooa-cli` automatically pulls in matching `nemo-oo-agents` (the core framework). The `[datascience]` extra adds libraries the LLM can use in REPL-generated code.

> **Windows:** use [WSL 2](https://learn.microsoft.com/windows/wsl/install). Native Windows is not supported; see the [main README](https://github.com/NVIDIA-NeMo/labs-OO-Agents#installation).

## Usage

```bash
nooa --help
nooa start-dev        # launch the trace viewer
nooa eval ...         # eval pipeline runner
nooa traces ...       # inspect/manage trace files
```

Install the separate `nooa-acp` package to add the `nooa acp` plugin command and
run the NOOA coding agent from an ACP-compatible client:

```bash
uv add nooa-acp
export NOOA_MODEL=nvidia_nim/nvidia/nemotron-3.5-super-vl-120b-a12b
export NVIDIA_API_KEY=nvapi-...
uv run nooa-acp
```

See the main repo [README](https://github.com/NVIDIA-NeMo/labs-OO-Agents/blob/main/README.md) for the framework documentation.

## Interactive coding sessions

`nooa_cli.sessions` owns durable coding-agent session identity, metadata, and
conversation replay shared by CLI hosts such as the ACP server. The
process running an agent owns the writable session handle; other hosts attach
through their transport or use read-only discovery. Generic event and SQLite
storage primitives remain in the core `nooa` package.

## Configurable limits (`CodingLimits`)

The coding agent's limits on text the model reads are fields of
`nooa_cli.coding.limits.CodingLimits`. Set them with `configs=[CodingLimits(...)]`
on the agent class, the instance or one method, and read the one in force with
`nooa.config.effective(CodingLimits)`. Precedence and the core
`TruncationConfig` fields are in
[Prompts and context](../../docs/concepts/prompts-and-context.md#output-limits-truncationconfig-and-package-config-models).

| Field | Default | Bounds |
|---|---|---|
| `instructions_file_chars` | 100,000 | one repository instruction file (`AGENTS.md`) |
| `instructions_total_chars` | 200,000 | the whole `repository_instructions` block |
