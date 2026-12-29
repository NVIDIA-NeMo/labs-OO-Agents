---
name: nooa-model-configuration
description: Read, edit and troubleshoot NOOA model_config.yaml entries (adapter, settings, capabilities, reasoning levels, decision models, which files are read) and load them with load_llm. To set up or check a model, use the nooa-connect skill.
---

# NOOA model configuration

To set up, check or save a model, follow [nooa-connect](../nooa-connect/SKILL.md):
it says when to ask the user and how to run Connect step by step. This skill
explains what an entry in `model_config.yaml` means, so you can read it,
fix it or edit it by hand. The reference is
[model configuration](../../docs/model-configuration.md).

Don't configure a model just because you are writing an agent or a key is
available. Use an existing alias when there is one; ask before changing a
config file. Keep the other aliases and comments when you edit one.

## An entry

```yaml
models:
  work:
    adapter: openai-chat
    model: your-model-id
    base_url: https://gateway.example/v1
    api_key_env: MODEL_KEY
    max_output_tokens: 8192
    response_format: json_schema
    capabilities:
      tools: true
      media_input:
        image/png: {inline: true, url: true}
      context_window: 131072
      reasoning_levels: [low, medium, high]
    # Optional preferences (defaults shown):
    # temperature: null
    # instruction_role: system  # or developer
```

- `adapter:` names the API: `openai-chat`, `openai-responses`,
  `anthropic-messages`, `litellm-chat`, `litellm-responses` (LiteLLM only
  when no native adapter works), or the decision adapters
  `systemone-decisions` and `openai-decisions`.
- Every other key outside `capabilities:` is the adapter's own setting. Every
  LLM adapter has `max_output_tokens` (the reply ceiling) and
  `reasoning_level` under these names. An unknown key fails the load and is
  named.
  `adapter_settings_schema("openai-chat")` from `nooa.llm.registry` lists them.
- `capabilities:` lists what the endpoint really supports: `tools`,
  `media_input` (keyed by MIME type, such as `image/png` or `application/pdf`,
  each with `inline` and `url`), `media_output` (a list of MIME keys such as
  `image/*`), `context_window`,
  `max_output_tokens`, `reasoning_levels`. Left out means "not supported".
  Don't add a capability that no check or documentation confirms.
- A typed answer works on every model; how the adapter asks for it is a
  setting: `response_format` (`openai-chat`, `litellm-chat`) or
  `text_format` (`openai-responses`, `litellm-responses`): `json_schema` or
  `json_object`; `structured_outputs: true` for `anthropic-messages`.
  `response_format` defaults to `json_schema`; `null` there (or the other
  settings unset) asks in an instruction.
- Commented lines are optional preferences; each loads as written once its
  `#` is removed.
- Keys stay in environment variables: `api_key_env` names the variable;
  `api_key_env: null` for a server without a key. The key is read when a
  request is sent: an entry loads with the variable unset, a request then
  fails with a `ConfigError` naming it, and a key set later works without
  loading again.

## Reasoning levels

`capabilities.reasoning_levels` lists the model's own level names. The
adapter sends the chosen `reasoning_level` in its API's own field
(`reasoning_effort`, `output_config.effort`, ...). For a
model whose thinking is switched another way, `reasoning_settings` gives the
adapter settings of each level:

```yaml
models:
  qwen3:
    adapter: openai-chat
    model: Qwen/Qwen3-32B
    base_url: http://localhost:8000/v1
    api_key_env: null
    reasoning_settings:
      off: {extra_body: {chat_template_kwargs: {enable_thinking: false}}}
      on: {extra_body: {chat_template_kwargs: {enable_thinking: true}}}
    capabilities:
      reasoning_levels: [off, on]
```

Load it with `load_llm("qwen3", reasoning_level="off")`. In these files only
`true` and `false` are booleans, so `off` and `on` stay level names. See
[reasoning levels](../../docs/reasoning-levels.md).

## Load and check an entry

```python
import os
from nooa.llm import Need, load_llm

os.environ.setdefault("MODEL_KEY", "unused")  # nothing is sent while loading
llm = load_llm("work", config="model_config.yaml")
llm = load_llm("work", config="model_config.yaml", require=Need.TOOLS, reasoning_level="high")
```

Loading never contacts the endpoint: it checks the entry and fails with a
`ConfigError` naming the model and the setting. A decision entry loads with
`load_decision_model` from `nooa.llm`. An entry of the old format (with
`model_name:` or `client_type:` and no `adapter:`) does not load: set the
model up again with Connect.

## Which files are read

`nooa config show` lists them, in order: the user file
(`~/.config/nooa/model_config.yaml`), the project file
(`<project>/.nooa/model_config.yaml`) and the files in `NOOA_MODEL_CONFIG`.
A later file replaces a whole alias of an earlier one; a `null` entry
removes it. When an alias you saved has no effect, a later file defines it
too. An old `llm_config.yaml` is not read.

## When a model misbehaves

- A refused key (`AuthError`): ask the user to fix the variable; never
  print the key.
- A feature fails (`BadRequest`, `MediaRejected`): remove it from
  `capabilities:` or run Connect's checks again, with the user's agreement.
- Replies cut short (`OutputLimit`): raise the adapter's reply ceiling,
  below `context_window`.
- An answer that does not fit the requested type (`InvalidOutput`, with
  the reply as `partial`): Predict asks the model to repair it; elsewhere,
  repair or retry it yourself, or check the entry's structured-output
  setting.
- Busy or slow (`RateLimited`, `Transient`, `CallTimeout`): try again later.

Hand off the alias, the file, what you changed and what is still untested.
