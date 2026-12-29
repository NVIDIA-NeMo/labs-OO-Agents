---
name: nooa-connect
description: Run NOOA Connect step by step as an agent to find which adapter a model endpoint speaks, check what the model supports and save it as an alias in model_config.yaml, with the user's permission. Canonical guide for Connect stages, JSON reports, token budgets, keys and config writes.
---

# Run Connect step by step as an agent

Use this skill whenever you run `nooa connect` to set up or troubleshoot a
model. Agents run one step at a time with **`--stage NAME`**; they do not
drive the guided setup or pass `--yes` to it. The
[Connect guide](../../docs/model-connect.md) is the full reference.

## Ask before you configure

Ask the user before setting up a model unless the request already allows
it. Agree on:

- the endpoint, the exact model id, the alias and the file to write;
- which checks may run and a token budget for them;
- whether an existing alias may be replaced.

For example: "May I set up alias `work` in this project's
`.nooa/model_config.yaml`, run Connect's checks with a 20,000-token budget,
and save it if the checks pass?"

Permission to write an agent, an available key or a suggested command is
not permission to configure a model. Once the scope is agreed, don't ask
again for each command inside it; ask again before more checks, a larger
budget, another endpoint or replacing an alias that wasn't agreed.

## Before you start

```sh
uv run nooa connect --help
uv run nooa config show
```

`--help` shows the options of the installed version. `nooa config show`
lists the model config files that are read, in order; a later file replaces
an alias of an earlier one. Use an existing alias when there is one.

Pass the **name** of the environment variable that holds the key with
`--api-key-env NAME` (`""` for a server that takes no key). Never put a key
in a command, a config file, a report or a commit. Don't use `--prompt-key`
as an agent: it asks for typed input.

## The stages

Each stage asks nothing and prints one JSON report on stdout: `version`,
`stage`, `ok`, `data`, `error`. Exit code 0 means `ok` is true; 1 means the
stage failed (read `error`); 2 means an option is wrong.

| Stage | What it does | Model calls |
|---|---|---|
| `discover` | the endpoint's model listing (`data.models`) | none (GET) |
| `model-info` | what the listing and the public catalogue say about `MODEL` (`data.facts`) | none (GET) |
| `find` | which adapters the endpoint speaks (`data.adapters`, `data.detections`) | one short call per adapter tried |
| `plan` | the adapter's settings, questions and checks with a token estimate | none |
| `check` | runs the checks; `data.entry`, `data.yaml`, `data.results` | the checks |
| `save` | writes the entry of a `check` report given with `--input` | none |

Only `save` writes the model config file. `--no-metadata` turns off every
listing and catalogue request. The endpoint's key goes to the model listing
only on the endpoint's own server; for a `--models-url` elsewhere that needs
a key, name its variable with `--discovery-api-key-env` (`-` for none).

## Configure, check, save

```sh
# 1. Which adapter does the endpoint speak? (a few short model calls)
uv run nooa connect your-model --stage find \
  --endpoint https://gateway.example/v1 --api-key-env MODEL_KEY > find.json

# 2. What would be checked, and how many tokens might it take? (no calls)
uv run nooa connect your-model --stage plan --adapter openai-chat \
  --endpoint https://gateway.example/v1 --api-key-env MODEL_KEY > plan.json

# 3. Run the checks within the agreed budget.
uv run nooa connect your-model --stage check --adapter openai-chat --as work \
  --endpoint https://gateway.example/v1 --api-key-env MODEL_KEY \
  --budget-tokens 20000 --save-checks checks.json > check.json

# 4. Save the entry, once the user agrees.
uv run nooa connect --stage save --input check.json --as work
```

`find` tries the native adapters first (`openai-chat`, `openai-responses`,
`anthropic-messages`, `google-genai`; for a custom address `openai-chat` comes first). The
LiteLLM adapters are tried only when none of them works; then
`data.fallback` is true: tell the user. On a custom address LiteLLM sends
the same OpenAI-compatible request `openai-chat` already tried, so the
fallback mainly helps with the presets LiteLLM routes itself. Pass the adapter you chose to
`plan` and `check` with `--adapter`. Use `--provider NAME` for a preset
(`nvidia`, `hub`, `openai`, `anthropic`, `google`, `openrouter`) instead
of `--endpoint`.

Before saving, show the user `data.yaml` of the check report: it is the
entry as it will be written, with the settings Connect did not check as
commented preferences. Don't save after a failed `text` check without the
user's agreement: `save` refuses a report that is not `ok` unless
`--allow-unverified` is given (`--yes` does not do it; the save report then
says `data.checks_failed: true`). A `plan` report (or a `check` report of `--probe none`) can be
saved too; nothing was checked then, and the save report says
`data.untested: true`.

`save` writes the project file `.nooa/model_config.yaml` unless
`--output FILE` or `-w DIR` says otherwise. It keeps the other aliases and
comments. It refuses to replace an existing alias unless `--yes` is given;
get the user's agreement for that first. When `data.shadowed_by` names a
file, that file is read later and defines the alias too, so its entry wins,
or removes it (`alias: null`), so the save does not take effect: tell the user.

## Read the check results

Each item of `data.results` has `name`, `status` (`passed`, `failed`,
`unclear`, `skipped`), `detail`, `error` (the error class) and `tokens`.

| Error | What it means |
|---|---|
| `BadRequest`, `MediaRejected`, `MediaLimit` | the endpoint refused the feature; it is left out of the entry |
| `InvalidOutput` | the answer did not fit the check's type; the feature is left out of the entry |
| `ContextExceeded` | the request was too long; the context window may be wrong |
| `RateLimited`, `Transient`, `CallTimeout` | busy or slow: *unclear*; try again later, with the user's agreement |
| `OutputLimit` | the reply hit the reply cap: *unclear* |
| `AuthError` | the key was refused; Connect stops |

On `AuthError`, stop and ask the user to fix the key; don't try other keys
or endpoints. Track the tokens you have spent (`tokens` of each result)
against the agreed budget yourself: each command starts a new budget.

Reasoning checks write `capabilities.reasoning_levels` with the model's own
level names, and for models whose thinking is switched on and off a
`reasoning_settings` map. Media checks send small generated files; agree on
them first, or pass `--test-media-inputs -` to skip them.

## Decision models

Decision models use the decision adapters `systemone-decisions` (the full
decisions URL as `--endpoint`) and `openai-decisions`; the stages are the
same:

```sh
uv run nooa connect typesafe/jev-1.13 --stage check --as decisions \
  --adapter systemone-decisions \
  --endpoint https://openrouter.ai/api/alpha/decisions \
  --api-key-env OPENROUTER_API_KEY --budget-tokens 4000 > decision.json
```

## Check the saved alias

Loading checks the entry without contacting the endpoint:

```python
from nooa.llm import load_llm

llm = load_llm("work")  # load_decision_model("decisions") for a decision model
```

If the alias does not take effect, a later file in `nooa config show`
defines it too. Hand off the alias, the file, the adapter, which checks
passed, failed or were unclear, the tokens spent and the report files.
For the entry format see
[nooa-model-configuration](../nooa-model-configuration/SKILL.md).
