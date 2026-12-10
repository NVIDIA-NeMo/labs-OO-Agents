# Reasoning levels

A reasoning level says how much a model thinks before it answers. Each model
has its own level names: OpenAI models take `none`, `low`, `medium`, `high`
and more; Anthropic models take `low` to `max`; a self-hosted Qwen3 is either
`off` or `on`. NOOA doesn't translate between them: an entry lists its
model's own names, and a caller picks one of them.

## List the levels

The levels go in `capabilities.reasoning_levels`:

```yaml
models:
  gpt:
    adapter: openai-responses
    model: gpt-5
    api_key_env: OPENAI_API_KEY
    capabilities:
      tools: true
      reasoning_levels: [minimal, low, medium, high]
```

Load the model with one of them:

```python
import os
from nooa.llm import load_llm

os.environ.setdefault("OPENAI_API_KEY", "unused")
llm = load_llm("gpt", reasoning_level="high")
```

The level is sent as the adapter's reasoning field: `reasoning_effort` for
`openai-chat`, `openai-responses` and the LiteLLM adapters, `effort` for
`anthropic-messages`. Without `reasoning_level`, the entry's own settings
apply (for example a `reasoning_effort:` key in the entry), or the server's
default. A level that is not listed fails at load with a `ConfigError` that
names the valid ones.

[`examples/reasoning_levels/model_config.yaml`](../examples/reasoning_levels/model_config.yaml)
has entries for OpenAI, Anthropic, Gemini and a self-hosted Qwen3.

Atom lists the loaded model's levels and loads the model again when you
pick another one.

## Levels that need other settings

Some models aren't switched by the reasoning field. Qwen3 on vLLM or SGLang,
for example, turns its thinking on and off through a chat template option.
For such a model, `reasoning_settings:` says per level what to send, in the
adapter's own settings:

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

Loading with `reasoning_level="off"` merges that level's settings over the
entry's, instead of setting the reasoning field. `reasoning_settings` is read
by the loader and never reaches the adapter.

Every load checks every listed level, not only the one it loads with: each
level needs `reasoning_settings` or must be a valid value of the adapter's
reasoning field, each level's settings must pass the adapter's schema, and
`reasoning_settings` may name only listed levels. In these files only `true`
and `false` are booleans, so `off` and `on` stay level names.

## How Connect finds them

[nooa connect](model-connect.md) sends one check per level it knows of (from
the model listing, the catalogue or `--levels`) and writes the levels the
model accepted. On a self-hosted server without published levels it checks
the on/off toggle first; when the toggle works, it writes `[on, off]` and the
`reasoning_settings` above, and doesn't write effort levels the server would
ignore. For Anthropic models it checks `effort` alone first and adds
adaptive thinking only when a level fails without it. An effort level
passes there when the endpoint accepts it and answers right, so a server
that ignores the effort still passes; Connect can't tell that from the
reply. When no effort level passes, it checks thinking with a token budget
and writes those levels with their `reasoning_settings`.

## Notes

- Levels are the provider's own scale; `high` on one model is not `high` on
  another, in quality or in cost.
- Changing the level can invalidate a provider's cached prompt prefix.
- The model's stored reasoning is replayed only to the adapter and model that
  wrote it; see [assistant turn replay](assistant-turn-replay.md).
