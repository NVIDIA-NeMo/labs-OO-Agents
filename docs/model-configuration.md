# Model configuration

Your agents use a model by its *alias*, a name you give an entry in
`model_config.yaml`. The easiest way to add one is
[nooa connect](model-connect.md): it finds which API the endpoint speaks,
checks what the model supports and writes the entry for you. This page
explains what an entry holds, so you can read, edit or write one by hand.
The [nooa-model-configuration](../skills/nooa-model-configuration/SKILL.md)
skill is the short version for agents.

## An entry

```yaml
models:
  my-model:
    adapter: openai-chat
    model: your-model-id
    base_url: https://gateway.example/v1
    api_key_env: MY_MODEL_KEY
    max_output_tokens: 8192
    response_format: json_schema
    capabilities:
      tools: true
      media_input:
        image/png: {inline: true, url: true}
        image/jpeg: {inline: true, url: true}
      context_window: 131072
```

An entry has three parts:

| Part | What it means |
|---|---|
| `adapter:` | Required. Which API the endpoint speaks; see the table below. |
| `capabilities:` | What the model supports at this endpoint. A capability left out means "not supported". |
| everything else | The adapter's own settings. The adapter checks them when the model loads; an unknown key is an error that names it. |

Never put an API key in this file. `api_key_env` names the environment
variable that holds it; use `api_key_env: null` for a local server that takes
no key. The key is read when a request is sent, not when the entry loads: an
entry loads with the variable unset, a request then fails with a
`ConfigError` that names the variable, and a key set after the load works
from the next request on, without loading again. The SDK adapters
(`openai_chat`, `openai_responses`, `anthropic_messages`, `google_genai`)
build their SDK client at the first request that finds the key, before that
request is sent, and keep it. A later change to the variable does not reach
that client: load the model again to use a changed key.

## Adapters

Each adapter speaks one API. Pick the one the endpoint's documentation names:

| `adapter` | API | Address setting |
|---|---|---|
| `openai-chat` | OpenAI Chat Completions, and servers compatible with it (vLLM, SGLang, Ollama, NVIDIA, OpenRouter, Gemini's OpenAI endpoint) | `base_url` |
| `openai-responses` | OpenAI Responses | `base_url` |
| `anthropic-messages` | Anthropic Messages, and gateways that speak it | `base_url` (the server root, without `/v1`) |
| `google-genai` | Gemini `generateContent` through Google's `google-genai` SDK: the Gemini API, Vertex AI and gateways on their routes (extra `gemini`) | `base_url` (the API root; the SDK adds the version) |
| `litellm-chat` | any model LiteLLM routes, in the Chat Completions format | `api_base` |
| `litellm-responses` | models LiteLLM routes, with Responses API items | `api_base` |
| `systemone-decisions` | System One decision endpoints (decision models) | `endpoint` (the full URL) |
| `openai-decisions` | OpenAI's Decisions API (decision models) | `base_url` |

`model` is always the exact model id the endpoint expects. The address is
the API base URL, not a full request URL: leave off `/chat/completions`,
`/responses` or `/messages`. Prefer the native adapters (`openai-chat`,
`openai-responses`, `anthropic-messages`); use a LiteLLM adapter only for an
endpoint none of them can talk to.

Each adapter calls its provider's SDK, an optional extra of `nooa`:
`nooa[openai]` for `openai-chat` and `openai-responses`, `nooa[anthropic]`
for `anthropic-messages` and `nooa[litellm]` for the `litellm-*` adapters
(`nooa-atom` and `nooa-cli` install all three). The decision adapters
(`openai-decisions`, `systemone-decisions`) call their APIs over HTTP and
need no extra. Without the extra, loading
such a model fails with the install command in the error, for example
`uv add "nooa[anthropic]"`.

Each adapter's settings are a Pydantic schema; print them with:

```python
from nooa.llm.registry import adapter_settings_schema

print(adapter_settings_schema("openai-chat")["properties"].keys())
```

The adapter's module docstring (for example `nooa.llm.adapters.openai_chat`)
explains each setting.

### Gemini (`google-genai`)

Install the SDK with the `gemini` extra (`uv sync --extra gemini`). The
settings are the SDK's names: `vertexai`, `project`, `location`,
`base_url`, `api_version`, `headers`, and the `GenerateContentConfig`
fields (`temperature`, `thinking_config`, `safety_settings`, ...). The key
is read from `api_key_env` (default `GEMINI_API_KEY`); with
`api_key_env: null`, `access_token_env` names a variable whose value is
sent as `Authorization: Bearer` (Vertex AI), and with neither, Vertex AI
uses Google's application default credentials.

Two things to know for prompt caching:

- `instructions_placement` says where the system prompt goes.
  `user_message` (the default) leaves `systemInstruction` empty and sends
  the system prompt as the first `user` content, in order: on some Vertex AI
  setups a long `systemInstruction` gets no implicit cache hits
  ([python-genai#1880](https://github.com/googleapis/python-genai/issues/1880)),
  while as user content it is cached. `system_instruction` sends it as
  `systemInstruction`. Later instructions always go in the contents at
  their place. `nooa connect` picks the placement by testing the endpoint:
  it sends a fixed system prompt of about 17,000 tokens (above Gemini's
  4,096-token implicit-cache minimum) as `systemInstruction` twice, and
  writes `instructions_placement: system_instruction` when the second reply
  reports cached input tokens; otherwise the entry keeps `user_message`.
  The check costs about 35,000 tokens.
- `thinking_config` (so the reasoning level) is part of Gemini's cache key
  ([python-genai#3412](https://github.com/googleapis/python-genai/issues/3412)):
  keep the reasoning level fixed for a session to keep cache hits.

Thought signatures (Gemini 3 and later) are kept in each part's replay data
and sent back unchanged. Text after tool results goes in its own `user`
content: Vertex AI rejects text after a function response in one content.

An entry for Gemini on the NVIDIA inference hub's Vertex AI route (the
model is the hub id `gcp/google/<model>`, given as a full
`publishers/google/models/...` name so the SDK keeps the slashes):

```yaml
gemini-4-neon:
  adapter: google-genai
  model: publishers/google/models/gcp/google/gemini-4-neon
  vertexai: true
  project: p
  location: global
  base_url: https://inference-api.nvidia.com/vertex_ai
  api_version: v1
  api_key_env: null
  access_token_env: NVIDIA_INFERENCE_API_KEY
  instructions_placement: system_instruction  # what Connect found here
  capabilities:
    tools: true
    reasoning_levels: [minimal, low, medium, high]
    context_window: 1048576
    max_output_tokens: 65536
```

The hub serves only this route: its Gemini API paths (`/v1beta`) answer 403
and explicit `cachedContents` 401, so only implicit caching applies.

## Capabilities

| Key | Value |
|---|---|
| `tools` | `true` when the model takes tools. |
| `media_input` | The media types the model takes, keyed by MIME type: an exact type (`image/png`, `application/pdf`) or a whole kind (`image/*`), each with `inline` and `url`. A type with no key is not supported. See [media](media.md). |
| `media_output` | The media types the model produces, as a list of MIME keys such as `image/*` or `audio/*` (`media_output: ["image/*"]`); the adapter's own settings turn that output on. |
| `context_window` | The most tokens of conversation plus reply, if known. |
| `max_output_tokens` | The highest reply ceiling the model may be loaded with, if known. |
| `reasoning_levels` | The model's own reasoning level names, such as `[low, medium, high]` or `[off, on]`. See [reasoning levels](reasoning-levels.md). |

Capabilities are facts, not wishes: list only what the endpoint really
supports. Connect writes the ones its checks confirmed.

A typed answer (an output type) works with every model, so it is not a
capability. How the adapter asks for it is one of its settings:
`response_format` (`openai-chat`, `litellm-chat`) or `text_format`
(`openai-responses`, `litellm-responses`) set to `json_schema` or
`json_object`, or `structured_outputs: true` for `anthropic-messages`.
`response_format` defaults to `json_schema`; `response_format: null`, and
the other adapters' settings left unset, ask for the answer in an
instruction instead (the chat adapters put it at the end of the last user
message). Connect checks each way and writes the one that works.

## Loading a model

```python
from nooa.llm import Need, load_llm

llm = load_llm("my-model")
llm = load_llm("my-model", require=Need.TOOLS, max_output_tokens=4096)
llm = load_llm("my-model", temperature=0.2)
```

`reasoning_level` and `max_output_tokens` are the standard settings: every
LLM adapter has them, under these names, and sends them in its API's own
field (for example `reasoning_effort` and `max_completion_tokens` for
`openai-chat`). Any other keyword is an adapter setting and replaces the
entry's value for this load. `require=` names what the caller needs
(`Need.TOOLS`, `Need.IMAGES`, ...); a model without it fails at load.

Loading never contacts the endpoint. It checks the entry against the
adapter's schema and the capabilities and fails with a `ConfigError` that
names the model and the problem. An entry of the old format (for example
one with `model_name:` or `client_type:` and no `adapter:`) fails the same
way: set the model up again with `nooa connect`, or add `adapter:` and
rename its keys by hand.

To check a file without any request, load it directly; the key variable
need not be set, because loading sends nothing:

```python
from nooa.llm import load_llm

llm = load_llm("my-model", config="model_config.yaml")
print("Entry loads; the endpoint and the key have not been tested.")
```

Use Connect to check the endpoint itself.

### Optional preferences

Connect writes the settings it didn't check as comments below the entry,
with their defaults:

```yaml
models:
  my-model:
    adapter: openai-chat
    model: your-model-id
    base_url: https://gateway.example/v1
    api_key_env: MY_MODEL_KEY
    capabilities:
      tools: true
    # Optional preferences (defaults shown):
    # max_output_tokens: null  # reply ceiling
    # temperature: null
    # instruction_role: system  # or developer
```

Remove the `#` of a line to set it; each line loads as written.

## Decision models

Decision models answer typed decisions instead of chatting. Their entries
live in the same file, with a decision adapter:

```yaml
models:
  decisions:
    adapter: systemone-decisions
    model: typesafe/jev-1.13
    endpoint: https://openrouter.ai/api/alpha/decisions
    api_key_env: OPENROUTER_API_KEY
  luna:
    adapter: openai-decisions
    model: gpt-6-luna
    api_key_env: OPENAI_API_KEY
```

Load one with `load_decision_model("decisions")`; `load_llm` refuses a
decision entry and says which loader to use. A decision entry's
`capabilities:` may list image MIME types under `media_input` (such as
`image/png: {inline: true, url: false}`) when the endpoint takes images.

The agent and method option `decision_model="alias"` loads the alias the
same way; see [decisions](concepts/decisions.md).

## Which files are read

`load_llm` and `load_decision_model` read, in order (a later file replaces
whole entries of an earlier one):

1. the user file, normally `~/.config/nooa/model_config.yaml`;
2. the project file, `<project>/.nooa/model_config.yaml`;
3. the files listed in `NOOA_MODEL_CONFIG`, comma-separated.

A `null` entry removes an alias defined by an earlier file. The project file
is read only when `trust_project_config` is true (the default); a host that may
run in an untrusted workspace passes `trust_project_config=False`.
`nooa.llm.loader.model_config_files()` returns the files in this order, and
`nooa config show` prints them. To read one file only, pass
`config="path/to/model_config.yaml"`.

An older `llm_config.yaml` is not read. When no model is configured and one
sits where `model_config.yaml` would be, the error says so: set the models up
again with `nooa connect`.

## Writing entries without checks

Connect can write an entry without any model call. The entry claims only
what the metadata and your options say, since nothing was checked:

```sh
uv run nooa connect your-model-id --as my-model \
  --endpoint https://gateway.example/v1 --adapter openai-chat \
  --api-key-env MY_MODEL_KEY --probe none --no-metadata --yes
```

When you ask an agent to change the configuration, name the alias and the
file, keep the other entries, and keep keys in environment variables.
