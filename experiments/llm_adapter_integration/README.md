# LLM integration refresh — 2026-12-18

Research question: which December 17 findings still reproduce on the latest PR heads?

Design: start at main `0a8eaafea`, integrate the refreshed stack and new Gemini PR #820, then run the workspace suite before applying any previous fixes. PR #731 is squash-merged on main; #743 is included as its test-only cherry-pick because its parent was rewritten. Exact revisions are in [revisions.json](revisions.json).

Metrics: baseline/candidate pass, fail and skip counts; reproduced versus upstream-fixed findings; all 17 quickstart output contracts; real provider/tool/structured-output requests; persistent Atom continuation and unchanged media; installer compatibility and installed source revision.

## Findings

| Previous finding | Latest pristine stack | Integration action |
|---|---|---|
| Relay accesses removed `LLMResponse.finish_reason` | Fixed upstream: derives `tool_calls`/`stop`; quickstart 15 passes live | Drop previous runtime fix |
| Relay tests use old clients/context fields | Migrated upstream | Drop previous test migration |
| Summarization recovery/import tests use old API | Migrated upstream | Drop previous test migration |
| Context-view convention allow-list names removed modules | Fixed upstream | Drop previous allow-list fix |
| MCP cleanup test globally intercepts unrelated finalizers | Fixed on main by #817 | Drop previous MCP fix |
| Release alias-gate test omits `GH_TOKEN` | Still fails before the intended assertion | Add a fake token to this one test |
| OfficeQA imports `nooa.unifiedllm` | Fails when run against the refactor; its standalone project intentionally pins 0.0.12 | Migrate callers/notebook with fallback for the pinned release; retain historical dependencies |
| Quickstart 05 fabricates valuations | Reproduces on both current main and the new stack; the previous prompt improvement still misses the collectible adjustment | Strengthen the instruction to execute the valuation API and return its adjusted result; validate actual prices |
| Quickstart 16 assumes System One protocol | NVIDIA's OpenAI decisions route returns HTTP 400 | Restore optional adapter/credential-variable selection; preserve the OpenRouter default |
| Released Atom installer uses old registry | Still imports `nooa.unifiedllm.connect` and writes `llm_config.yaml` | Updated local compatibility patch; not an installer release |

The standardized adapter settings changed again: use `max_output_tokens` and `reasoning_level`, rather than native SDK budget/effort fields. Test configs and the installer patch were updated accordingly; this is an intentional API change.

The publication check also requires explicitly fake labels on simulated credential values. Those fixture-only edits do not fix a runtime regression.

## Verification

- Pristine integration: **17,113 passed, 1 failed, 69 skipped, 4 xfailed**, 13m36s. The sole failure is the release-test fixture above. No old production fixes were applied for this run.
- Focused fixes and persistent model-switch tests: **107 passed**.
- OfficeQA: **63 passed** on the new runtime in Python 3.12, and **63 passed** using its normal locked 0.0.12 environment. This checks its tools, notebook and Harbor runner; it is not a 90-question benchmark rerun.
- Six adapters pass real tool-history and structured-output checks: OpenAI Chat, OpenAI Responses, Anthropic Messages, LiteLLM Chat, LiteLLM Responses and Google GenAI. NVIDIA Nemotron is also exercised through Chat Completions.
- Gemini's opt-in live suite: **2 passed**, including thought-signature replay and a real provider-cache hit.
- A real Atom conversation accepts an image, creates/runs `proof.py`, switches OpenAI vision → NVIDIA text-only → Anthropic → Gemini, reopens SQLite and switches back. Offline tests cover both Session and ACP configuration switching, unsupported-media notices, tool-call preservation, foreign-native filtering and restoration of original image/native data.
- A fresh image session created by current unmodified main resumes, recalls `LEGACY-739` on NVIDIA and switches back to vision. An initial recall on the previously reused session failed because the model looked only in empty `self.v`; sanitized request inspection confirmed the earlier code reached the model, and explicitly requesting conversation evidence passed without a runtime fix.
- Official bootstrap installs successfully in a clean container after configuring corporate CA trust. The released installer's actual model-setup program fails against the new runtime with `ModuleNotFoundError: nooa.unifiedllm`.
- Updated installer patch against `6d251ba`: **32 tests plus 134 subtests passed**. Its two new GPT-6.2 presets also pass real low-reasoning/encrypted-history requests. Only `low` is declared for those routes: Hub metadata does not enumerate their effort levels. The existing GPT-6.1/Luna levels come from Hub metadata.

Full post-fix workspace verification, final quickstart check and installed-sandbox refresh are in progress; final results will be recorded in results.json before completion.

## Reproduce

```bash
uv sync --locked --group dev --extra mcp --extra nemo-relay --extra gemini
uv run python -m pytest -n 4 --dist loadfile --no-loadscope-reorder
NOOA_MODEL_CONFIG=/path/to/model_config.yaml \
  uv run python experiments/llm_adapter_integration/run_quickstarts.py --env-file /path/to/.env
NOOA_MODEL_CONFIG=/path/to/live-models.yaml NOOA_INTEGRATION_GOOGLE=1 \
  NOOA_INTEGRATION_ENV_FILE=/path/to/.env \
  uv run python experiments/llm_adapter_integration/live_checks.py
NOOA_LIVE_TESTS=1 uv run --env-file /path/to/.env python -m pytest \
  -m live tests/llm/live/test_live_gemini_hub.py
```

The live runner expects aliases `openai-chat`, `openai-responses`, `anthropic`, `litellm-chat`, `litellm-responses`, `nvidia-text` and optional `gemini`. The first and last accept images; `nvidia-text` deliberately declares no media. Provider credentials remain in the environment and are not recorded. Evidence logs are local under `/tmp/nooa-integration-evidence-2026-12-18`.

Quickstart 13 needs a `vision` alias. For 16 on the Hub, set `DECISION_ADAPTER=openai-decisions`, `DECISION_ENDPOINT=https://inference-api.nvidia.com/v1/decisions`, `DECISION_MODEL=nvidia/alexwortega/openjev-4b`, and `DECISION_API_KEY_ENV=NVIDIA_INFERENCE_API_KEY`.

[installer-compat.patch](installer-compat.patch) is a separate, unreleased installer change. Copy `installed_checks.py` and the valid quickstart `test_image.png` into a disposable workspace, select `run --sbx --pr 813`, then run the check with the installed runtime-slot Python through `nooa-atom shell`. System `python3` in that shell does not contain NOOA.
