# Live tests against OpenRouter

`tests/llm/live/test_live_openrouter.py` sends real requests through every
`nooa.llm` adapter to models served by [OpenRouter](https://openrouter.ai).
They cost money, so they never run by default: they are marked `live`, the
default pytest options deselect that marker, and every test is skipped unless
`NOOA_LIVE_TESTS=1` and `OPEN_ROUTER_API_KEY` are set. CI runs none of them.

## Run them

```sh
export OPEN_ROUTER_API_KEY=...   # your key; never write it into a file in the repo
NOOA_LIVE_TESTS=1 .venv/bin/python -m pytest -m live tests/llm/live -q --capture=tee-sys
```

Pick a subset with `-k`, for example `-k "plain_text and openai-chat"` or
`-k "not atom_session"`. A full run makes a few hundred small calls; with the
models below it costs well under one US dollar. At the end the run prints the
key's spend (OpenRouter credits plus usage billed to your own provider keys)
and the failed attempts it saw by error class, retries included.

## What they check

Each case runs for every adapter (`openai-chat`, `openai-responses`,
`anthropic-messages`, `litellm-chat`, `litellm-responses`) and every model in
`MODELS`:

- a plain reply with token counts and a cost that is a number or unknown;
  through `openai-chat` and `openai-responses` (whose entries set
  `cost_field`), the cost OpenRouter reports, read from the usage field
  `nooa connect` would pick (`cost`, or with the account's own provider key
  `cost_details.upstream_inference_cost`);
- a tool loop, then a second request that replays the whole history (with
  the model's reasoning, when it returns any);
- a typed answer, with the adapter's structured-output setting and with only
  the instruction;
- image input (models that take images), and the note that replaces an
  image on a text-only model;
- a reply cut off by a small reply ceiling, raised as `OutputLimit` with
  the partial response.

Other tests switch models mid-conversation (also across adapters) and check
that the new model gets no reasoning data of the old one and the old one gets
it back after switching back; check that a wrong key raises `AuthError` and
an unknown model `BadRequest`; check that the adapter sends the configured
reasoning level and report the reasoning tokens it used; run `nooa connect`
stage by stage (`find`, `check`, `save`) and call the saved entry; and run a
headless Atom session with a text-only agent that switches its model as
`/model` does and recalls an earlier turn after being restored from disk.

## Entries

The tests build their entries in code (`entry()`): OpenAI-compatible adapters
use `base_url: https://openrouter.ai/api/v1`, `anthropic-messages` uses
`https://openrouter.ai/api` (the SDK adds `/v1/messages`), and the LiteLLM
adapters use the `openrouter/` model prefix with `api_base`. Each entry pins
the upstream provider through the adapter's `extra_body` setting:

```yaml
extra_body:
  provider: {only: [baseten], allow_fallbacks: false}
```

Without the pin OpenRouter may serve a model from another provider, with
other limits and behaviour; `test_pinned_provider_served_the_call` checks the
pin with OpenRouter's `GET /generation`. With `litellm-chat`, a reasoning
level needs `litellm_params: {allowed_openai_params: [reasoning_effort]}`,
since LiteLLM doesn't know these models take it.

To try other models, edit `MODELS`: the OpenRouter model id, the provider
slug to pin, the provider name `/generation` reports, and whether the model
takes images (`GET /api/v1/models/<id>/endpoints` lists them).

## Gemini at the NVIDIA inference hub

`tests/llm/live/test_live_gemini_hub.py` runs the `google-genai` adapter
against Gemini on the hub's Vertex AI route (the entry is in
docs/model-configuration.md): a plain reply, and a tool loop that sends the
thought signatures back and checks an implicit cache hit on a repeated
request. It is gated the same way, with `NVIDIA_INFERENCE_API_KEY`:

```sh
NOOA_LIVE_TESTS=1 .venv/bin/python -m pytest -m live tests/llm/live/test_live_gemini_hub.py -q
```

It needs the `gemini` extra and makes four small calls.
