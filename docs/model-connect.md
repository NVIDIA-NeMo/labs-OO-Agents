# Set up a model with NOOA Connect

**Agents: use the [nooa-connect](../skills/nooa-connect/SKILL.md) skill.** It
runs Connect step by step (`--stage`) and asks the user before any model
call or file write. This page is the guide for people and the reference for
both.

`nooa connect` sets up one model and saves it under an alias in
`model_config.yaml`. It works in two steps:

1. **Find the adapter.** Connect sends one short request per adapter until it
   knows which API the endpoint speaks. The native adapters come first
   (`openai-chat`, `openai-responses`, `anthropic-messages`, `google-genai`; a provider
   preset's adapter goes to the front, and for a custom address
   `openai-chat` comes before `openai-responses`). The LiteLLM adapters
   (`litellm-chat`, `litellm-responses`) are a fallback: they are tried
   only when none of the native ones works, and Connect says so. Each
   adapter's row in the adapter table says whether it is native or a
   fallback, so an adapter added later is tried too. On a custom address
   LiteLLM sends the same OpenAI-compatible request (`openai/<model>`
   with the address as `api_base`) that `openai-chat` already tried, so the
   fallback mainly helps with the presets LiteLLM routes itself (OpenAI,
   Anthropic, Google, OpenRouter, NVIDIA).
2. **Check the model.** The adapter's Connect plugin builds a short list of
   checks (tools, answer formats, media, reasoning). Each check is a real
   request sent with `load_llm` through the same adapter your agents use,
   so what passes here works there.

Connect then writes the entry: the adapter, its settings, the capabilities
the checks confirmed, and the settings it did not check as commented
preferences. See [model configuration](model-configuration.md) for what an
entry means.

The checks send real requests and may cost money. The guided setup asks
before the first model call and before it writes a file; `--yes` agrees to
both. A `--stage` run asks nothing (see [Step by step](#step-by-step---stage)).
Reading the model listing and the public catalogue are GET requests only.

## Guided setup

```sh
uv run nooa connect
```

The guided setup has five steps:

1. **Connection**: a provider preset (NVIDIA, NVIDIA Inference Hub, OpenAI,
   Anthropic, Google, OpenRouter) or a custom address, and the environment
   variable that holds the key.
2. **Model**: pick from the endpoint's model listing or type the exact id.
   Connect shows what the listing and the public catalogue say about it
   (context window, media, reasoning).
3. **Adapter**: which API the endpoint speaks (see above). Skip this step
   with `--adapter`.
4. **Settings and checks**: the plugin's questions, the planned checks and
   their token estimate; then the checks run and each shows *passed*,
   *failed*, *unclear* or *skipped*.
5. **Save**: the entry as it will be written, then the file.

Options given on the command line fill in the answers. To change a saved
model, run `uv run nooa connect --edit-model my-model`: its adapter and
settings are kept and the checks run again. A saved capability, reasoning
level or reasoning setting changes only when its check runs again and passes
or fails; with `--probe none` (or a check that is skipped) it stays as saved.

## One command

With `--yes`, Connect runs without questions. It needs the model, the alias
and a preset or an address:

```sh
uv run nooa connect gpt-5 --as gpt --provider openai --yes
uv run nooa connect Qwen/Qwen3-32B --as qwen3 \
  --endpoint http://localhost:8000/v1 --api-key-env "" --yes
```

`--api-key-env ""` means the server takes no key.

## What Connect checks

| Check | What passes it | What is written |
|---|---|---|
| `text` | the model answers a short prompt; every other check needs it | the entry itself |
| `tools` | the model calls a given tool | `capabilities.tools: true` |
| `structured_output:json_object`, `structured_output:json_schema` | the answer parses as the requested type with the adapter's structured-output setting (`response_format` or `text_format`) set to that format; each is checked on its own | the setting: `json_schema` when it passed, else `json_object`; with neither the adapter asks for the type in an instruction (`response_format: null` is written) |
| `structured_output:structured_outputs` (Anthropic) | the answer parses as the requested type with the API's structured outputs | `structured_outputs: true` |
| `instruction_role:developer`, `instruction_role:system` | instructions in that role are followed | `instruction_role`, only when the adapter's default role failed |
| `media:<type>` (for example `media:image/png`, `media:application/pdf`, `media:audio/wav`) | the model answers what a small generated file shows (its colour, its word, the number of tones); an MP3 clip passes when it is accepted and answered, its content is not checked; an answer that misses is *unclear* | the MIME type as a key of `capabilities.media_input` (`image/png: {inline: true, url: false}`) |
| `reasoning:<level>` | the level is accepted, the answer is right and the reply shows reasoning (`none` and `minimal` pass without); a level that is accepted but shows no reasoning is *unclear*. Anthropic's effort levels pass on a right answer alone (see below) | `capabilities.reasoning_levels` |
| `reasoning:on`, `reasoning:off` | thinking can be turned on and off through the chat template | `reasoning_levels: [on, off]` and `reasoning_settings` |
| `reasoning:<level>:adaptive` (Anthropic) | the level works together with adaptive thinking | `thinking: {type: adaptive}` in that level's `reasoning_settings`, only when the level alone fails |
| `reasoning:<level>:budget` (Anthropic) | thinking with a token budget, tried only when no effort level passed | `capabilities.reasoning_levels` and `reasoning_settings` |
| `reasoning:encrypted` (OpenAI Responses) | the reasoning comes back encrypted and works in the next turn | nothing; a failure means later turns go without the earlier reasoning |
| `decision:yes_no`, `decision:choice`, `decision:score` (decision models) | the decision comes back in the requested shape | the entry itself |

Connect reads the reply only (its text, tool calls, parsed answer,
reasoning and token usage), never the raw HTTP traffic. A check that fails
is told apart by its error:

| Error | Result |
|---|---|
| `BadRequest`, `MediaRejected`, `MediaLimit` | *failed*: the feature is left out |
| `InvalidOutput` | *failed*: the answer does not fit the check's type, so the feature is left out |
| `ContextExceeded` | *failed*; the context window may be wrong |
| `RateLimited`, `Transient`, `CallTimeout` | *unclear*: run the check again later |
| `OutputLimit` | *unclear*: the reply was cut off at the reply cap |
| `Refused` | *unclear*: the model or a content filter declined the check's content |
| `AuthError` | *failed*, and the run stops: the key was refused |

A check is *skipped* when a check it needs did not pass, when it would go
over the token budget, or when the run stopped. While Connect looks for the
adapter, a refused key fails only that adapter; it stops only when every
adapter refused the key, and then no LiteLLM fallback is tried.

What the listing or catalogue already says (such as the context window)
is written without a check. A server may accept a reasoning level and
ignore it. For a server outside OpenAI that publishes no levels, Connect
checks the on/off toggle first; when it works, the effort levels are not
checked and `[on, off]` is written. An effort level otherwise needs
reasoning in the reply, except on Anthropic: there an effort passes when
the endpoint accepts it and answers right, which shows the endpoint takes
the level, not that the model thinks differently at it. When no Anthropic
effort level passes, Connect tries thinking with a token budget instead.

## What is written

For a vLLM server running Qwen3, whose thinking is switched in the chat
template, Connect writes:

```yaml
models:
  qwen3:
    adapter: openai-chat
    model: Qwen/Qwen3-32B
    base_url: http://localhost:8000/v1
    api_key_env: null
    response_format: json_schema
    reasoning_settings:
      'on':
        extra_body:
          chat_template_kwargs:
            enable_thinking: true
      'off':
        extra_body:
          chat_template_kwargs:
            enable_thinking: false
    capabilities:
      context_window: 32768
      tools: true
      reasoning_levels: ['on', 'off']
    # Optional preferences (defaults shown):
    # max_output_tokens: null  # reply ceiling
    # temperature: null
    # top_p: null
    # reasoning_level: null  # one of capabilities.reasoning_levels
    # instruction_role: system  # or developer
    # parallel_tool_calls: null
    # prompt_cache_options: null  # {mode: explicit} marks each boundary
    # extra_body: {}  # extra request fields
```

Each commented line loads as written once its `#` is removed. A
preference is offered only where it applies: `reasoning_level` because
the model has reasoning levels (here sent by their `reasoning_settings`),
and `instruction_role` offers `developer` only because that check passed.
Load the model with `load_llm("qwen3", reasoning_level="off")`.

By default Connect saves to the project file `.nooa/model_config.yaml`.
`--output FILE` saves to another file and `-w DIR` to the project file of
another directory. When a later file in the chain defines the same alias,
Connect warns that the saved entry would be hidden.

## Options

| Option | What it does |
|---|---|
| `MODEL` | The exact model id the endpoint expects. |
| `--as ALIAS` | The alias to save. |
| `--provider NAME` | A preset: `nvidia`, `hub`, `openai`, `anthropic`, `google`, `openrouter` or `custom`. It sets the address, the key variable and the adapter tried first. |
| `--endpoint URL` | The API base URL (for `systemone-decisions`, the full decisions URL). |
| `--adapter NAME` | Use this adapter; skip the search. |
| `--kind llm\|decision` | Set up a decision model; implied by a decision `--adapter`. |
| `--set KEY=VALUE` | An adapter setting, value read as YAML; repeatable, e.g. `--set max_output_tokens=8192`. |
| `--api-key-env NAME` | The key variable; `""` for no key. |
| `--prompt-key` | Type the key (masked) instead of reading a variable. With `--yes` or `--stage` it needs `--api-key-env` (or a preset's variable): the variable the entry reads the key from. |
| `--models-url URL` | The model listing, if not `<endpoint>/models`. |
| `--discovery-api-key-env NAME` | The key variable for the model listing; `-` (or `""`) for no key. Without it the endpoint's key is sent to the listing only on the endpoint's own server (scheme, host and port); a listing elsewhere is read without a key. |
| `--no-metadata`, `--no-catalogue` | Read no listing or catalogue at all, or skip only the public catalogue. |
| `--server-metadata litellm` | Also read a LiteLLM proxy's model details (the Hub preset does). |
| `--catalogue-model ID` | The catalogue record to read, if not `MODEL`. |
| `--levels LIST` | The reasoning levels to check, e.g. `low,medium,high`. |
| `--test-media-inputs LIST` | The media kinds to check (`image,pdf,audio,video`; `-` for none). |
| `--context-window N` | The context window, if the listing doesn't say. |
| `--max-output-tokens N` | The longest reply the model can give, if the listing doesn't say. |
| `--probe all\|minimal\|none` | All checks, the `text` check only, or no model call (the entry is saved as untested). |
| `--budget-tokens N` | Stop sending checks before this many tokens are spent. |
| `--save-checks FILE` | Keep the check record (names, results, token usage; no keys or media) as JSON. An existing file is replaced only if it is empty or an earlier check record. |
| `--output FILE`, `-w DIR` | Where to save. |
| `--yes` | Run the checks and save without asking; replaces an existing alias. |
| `--allow-unverified` | `--stage save` only: save a report whose checks failed. Writing the entry does not check it. |

## Step by step (`--stage`)

`--stage` runs one step, asks nothing and prints one JSON report
(`version`, `stage`, `ok`, `data`, `error`); the exit code is 0 when `ok`
is true. Agents use the stages to show the user each step before the next.

| Stage | What it does | Model calls |
|---|---|---|
| `discover` | the endpoint's model listing | none (GET) |
| `model-info` | what the listing and the catalogue say about `MODEL` | none (GET) |
| `find` | which adapters the endpoint speaks | one short call per adapter tried |
| `plan` | the adapter's settings, questions and checks, with a token estimate | none |
| `check` | runs the checks and prints the entry and its YAML | the checks |
| `save` | writes the entry of a `check` report given with `--input` | none |

```sh
uv run nooa connect --stage discover --provider nvidia
uv run nooa connect Qwen/Qwen3-32B --stage find --endpoint http://localhost:8000/v1 --api-key-env ""
uv run nooa connect Qwen/Qwen3-32B --stage plan --adapter openai-chat --endpoint http://localhost:8000/v1 --api-key-env ""
uv run nooa connect Qwen/Qwen3-32B --stage check --adapter openai-chat --as qwen3 --endpoint http://localhost:8000/v1 --api-key-env "" --budget-tokens 20000 --save-checks checks.json > check.json
uv run nooa connect --stage save --input check.json --as qwen3
```

`save` refuses to replace an existing alias unless `--yes` is given. It
refuses to save a report that is not `ok` (or whose `text` check did not
pass) unless `--allow-unverified` is given: "Failed input was not saved;
--allow-unverified explicitly acknowledges failed checks". `--yes` does not
acknowledge failed checks; the `save` report says `checks_failed: true`
when it saved one. A `plan` report, or a `check` report of `--probe none`, can be saved too;
the entry is the same, and the `save` report says `untested: true`.

## Decision models

Decision models are set up the same way, with the decision adapters
`systemone-decisions` and `openai-decisions`. Their checks ask a yes/no
question, a choice and a score:

```sh
uv run nooa connect typesafe/jev-1.13 --as decisions \
  --adapter systemone-decisions \
  --endpoint https://openrouter.ai/api/alpha/decisions \
  --api-key-env OPENROUTER_API_KEY
```

Load the saved model with `load_decision_model("decisions")`.

## When something fails

- **No adapter worked**: run `--stage find` and read `data.detections`
  (`data.find.detections` in a `check` report without `--adapter`); each
  adapter's detail says what the endpoint answered. Check the address
  (the API base, without `/chat/completions`) and the key.
- **The key was refused**: Connect stops. Check the variable's name and
  value; Connect never prints the key, also when the endpoint echoes it
  in an error, and the check record never holds it.
- **A check is unclear**: the endpoint was busy or slow. Run Connect again
  later; nothing unclear is written.
- **The entry doesn't load**: the error names the setting. Edit the file or
  run `nooa connect --edit-model ALIAS`.

## Library

Connect's library is `nooa.llm.connect`; it never prompts or prints.

```python
from nooa.llm.connect import Endpoint, find_adapters, merge_findings, plan, run_checks, write_entry

endpoint = Endpoint(model="Qwen/Qwen3-32B", base_url="http://localhost:8000/v1", api_key_env=None)
search = await find_adapters(endpoint)
chosen = plan(search.adapters[0], endpoint)
results = [r async for r in run_checks(chosen.plugin, "qwen3", chosen.settings, chosen.checks)]
entry = merge_findings(chosen.adapter, chosen.settings, chosen.known, results)
```

`write_entry(path, alias, entry, expected=..., preferences=...)` saves it;
`alias_target` gives the `expected` value (the file's entry when the user
agreed), so a file changed in between is not overwritten. `discover`,
`server_details` and `model_facts` read the metadata; `save_checks` writes
the check record.

Each adapter has one Connect plugin (`ConnectPlugin`), which the adapter
table names (`nooa.llm.registry`); the row also says whether Connect tries
the adapter first or as a fallback, how the model listing is read and the
name Connect shows. A plugin says what to ask, which settings
to write, which checks to send and how to read their replies; adding a
provider means adding its adapter and its plugin.
