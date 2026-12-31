# Local models

vLLM, SGLang and Ollama all serve the OpenAI Chat Completions API, so a local
model is an `openai-chat` entry with the server's address. The quickest way
is [nooa connect](model-connect.md):

```sh
uv run nooa connect Qwen/Qwen3-32B --as qwen3 --endpoint http://localhost:8000/v1 --api-key-env ""
```

It finds the adapter, checks tools, answer formats, media and the thinking
toggle, and writes the entry. The sections below show the entries by hand.

## vLLM

```bash
vllm serve Qwen/Qwen3-32B --host 127.0.0.1 --port 8000
```

```bash
# another shell
curl http://localhost:8000/v1/models
```

```yaml
models:
  local-vllm:
    adapter: openai-chat
    model: Qwen/Qwen3-32B
    base_url: http://localhost:8000/v1
    api_key_env: null
    capabilities:
      tools: true
      context_window: 32768
```

Use the id from `/v1/models` as `model`. If vLLM was started with
`--api-key` (or `VLLM_API_KEY`), put the key in an environment variable and
name it in `api_key_env`. Tool calls need vLLM's tool parser options
(`--enable-auto-tool-choice --tool-call-parser ...`); without them, leave
`tools` out. Bind vLLM to `0.0.0.0` only behind authentication and network
access controls.

## SGLang

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-32B --port 30000
```

```yaml
models:
  local-sglang:
    adapter: openai-chat
    model: Qwen/Qwen3-32B
    base_url: http://localhost:30000/v1
    api_key_env: null
```

## Ollama

```bash
ollama serve
ollama pull qwen3:32b
```

```yaml
models:
  local-ollama:
    adapter: openai-chat
    model: qwen3:32b
    base_url: http://localhost:11434/v1
    api_key_env: null
```

Use a model name shown by `ollama list`. Ollama's OpenAI API is under `/v1`.

## Server options in the request

`extra_body` adds fields to every request, for server options the Chat
Completions API has no field for, such as vLLM's chat template options:

```yaml
models:
  qwen3-no-thinking:
    adapter: openai-chat
    model: Qwen/Qwen3-32B
    base_url: http://localhost:8000/v1
    api_key_env: null
    extra_body:
      chat_template_kwargs: {enable_thinking: false}
```

To switch thinking per load instead, list `[off, on]` as reasoning levels
with `reasoning_settings`; see [reasoning levels](reasoning-levels.md#levels-that-need-other-settings).

## Continuing a cut-off CodeAct reply

Set `assistant_prefill: true` alongside `base_url` on an `openai-chat` entry
only if you have verified that the server and chat template honor both
`continue_final_message: true` and `add_generation_prompt: false`. Some
servers silently ignore these fields. The default is off, even on localhost.
Keep these flags out of `extra_body`, which applies to every request.

CodeAct then resumes visible text in the same assistant message. Text-only
callbacks receive the joined answer. Each response keeps its own usage in
history. A cut-off tool call or reasoning alone still gets user feedback.
If the server rejects prefill with HTTP 400 or 422, CodeAct retries with
feedback and disables prefill for that adapter. Context overflow still
uses normal context recovery.

## Use it

```python
from nooa.llm import load_llm

llm = load_llm("local-vllm")
```

`openai-chat` sends `max_output_tokens` as the request field
`max_completion_tokens`. A server that only takes `max_tokens` needs a
`litellm-chat` entry instead; Connect tries LiteLLM when `openai-chat`
doesn't work.
