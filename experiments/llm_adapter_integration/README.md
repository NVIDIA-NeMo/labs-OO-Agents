# LLM integration refresh — 2026-12-18

Research question: which December 17 findings still reproduce on the refreshed PR stack?

Design: compare main `0a8eaafea` with the integrated stack, test before carrying forward old fixes, then recheck quickstarts, real providers, persistent Atom sessions and the official installer. Two further batches landed during testing and were integrated and retested. The final snapshot was pinned at **09:44 UTC**; exact input SHAs, including Gemini #820, are in [revisions.json](revisions.json). PR #731 is squash-merged on main; #743 is included as a test-only cherry-pick because its parent was rewritten. Later removal of the old decision-wire parity tests is preserved when integrating amended lower PRs.

Metrics: baseline/candidate pass/fail/skip counts; reproduced versus upstream-fixed findings; all 17 quickstart output contracts; actual provider/tool/structured-output requests; persistent conversation/media preservation; installer compatibility and source identity.

## What still needed changing

| Finding | Refreshed stack | Action in this integration |
|---|---|---|
| Relay accesses removed `LLMResponse.finish_reason` | Fixed upstream; quickstart 15 passes live | Drop previous runtime fix |
| Relay tests use old clients/context fields | Migrated upstream | Drop previous test migration |
| Summarization recovery/import tests use old API | Migrated upstream | Drop previous test migration |
| Context-view allow-list names removed modules | Fixed upstream | Drop previous allow-list fix |
| MCP cleanup test intercepts unrelated finalizers | Fixed on main by #817 | Drop previous MCP fix |
| Release alias-gate test omits `GH_TOKEN` | Still fails before its intended assertion | Supply a fake token in this test |
| OfficeQA imports removed modules | Fails against current source; its standalone project intentionally pins 0.0.12 | Migrate agent/Harbor/notebook with fallback for that historical runtime; retain its pinned dependencies |
| Quickstart 05 fabricates valuations | Reproduces on current main too; previous prompt still misses condition adjustment | Require executing the object's valuation method and returning its adjusted result |
| Quickstart 16 assumes System One protocol | NVIDIA's OpenAI decisions route returns HTTP 400 | Add optional adapter/credential-variable selection; retain the OpenRouter default |
| Released Atom installer uses old registry | Still imports `nooa.unifiedllm.connect` and writes `llm_config.yaml` | Attach an updated, unreleased compatibility patch |

The standardized settings changed again: configs and the installer patch now use `max_output_tokens` and `reasoning_level`. This is an intended API change. Publication checks also require explicitly fake labels on simulated credential values; those edits do not repair runtime behavior.

## Verification

| Run | Passed | Failed/errors | Skipped | Xfailed |
|---|---:|---:|---:|---:|
| Current main | 19,716 | 0 | 25 | 4 |
| Initial pristine integration | 17,113 | 1 | 69 | 4 |
| Second verified snapshot | 17,132 | 0 | 69 | 4 |
| Final pinned snapshot | **17,204** | **0** | 69 | 4 |

The initial failure is the missing fake-token fixture above. The final full suite took **6m41s**. Removed legacy LLM tests explain the lower total than main. Full-repository Ruff checks and formatting pass. Quantitative evidence is in [results.json](results.json).

- **17/17 quickstarts passed** result assertions on the final pinned snapshot, including all four actual valuations and a real NVIDIA OpenAI-decisions request.
- All **six adapters** pass real tool-history and structured-output checks: OpenAI Chat, OpenAI Responses, Anthropic Messages, LiteLLM Chat, LiteLLM Responses and Google GenAI. NVIDIA Nemotron is additionally exercised through Chat Completions. Routes use OpenAI `gpt-4.1-mini`, Claude Haiku 5.5 through the Hub's Messages interface, Nemotron 3.5 Super VL and Gemini 4 Neon through the Hub's Vertex interface.
- Gemini's opt-in live suite: **2 passed**, including thought-signature replay and a real provider-cache hit; its adapter source is unchanged across the subsequent snapshots.
- A real Atom conversation accepts an image, creates/runs `proof.py`, switches OpenAI vision → NVIDIA text-only → Anthropic → Gemini, reopens SQLite and switches back. Offline regressions cover Session and ACP config switching, unsupported-media notices, retained tool history, foreign-native filtering, unchanged stored images and native-state restoration. Focused regressions: **107 passed**.
- A real image session created by current unmodified main resumes on the final snapshot, recalls `LEGACY-739` on NVIDIA and switches back to vision.
- OfficeQA: **63 passed** on the final source in Python 3.12 and **63 passed** in its normal locked 0.0.12 environment. Its tools, notebook and Harbor runner are checked; the 90-question benchmark was not rerun.

The real model runs retained useful failed attempts: one returned the exact code in `Done.explanation` with no `Done.message`, which the original harness rejected; the check now accepts either valid field while requiring the exact code. Another model run acknowledged the file task without executing it, and the filesystem assertion caught that. An explicit execute-and-verify prompt then passed the complete switch/restart sequence. A reused legacy-session recall also initially looked only in empty `self.v`; request inspection confirmed the earlier code was present, and asking for conversation evidence passed. These attempts remain in the local logs.

## Installer result and remaining blocker

The official bootstrap installs in a clean container with corporate CA trust configured and TLS verification retained. Its released **0.1.0.dev220** model-setup program fails against the refactor. A real `--sbx --pr 813` build also reaches **Models**, then fails importing `nooa.unifiedllm`.

[installer-compat.patch](installer-compat.patch), against installer `6d251ba5684dc114ca41d474dab9f82b49daa265`, is a separate **unreleased** change. It supports both registries, preserves media/budgets, and copies the new config into sandbox sessions. **33 tests plus 137 subtests pass**, and all **12 converted presets** load through the actual adapter schemas. The first sandbox run exposed overdeclared Gemini audio URLs; Chat Completions now gets inline-only audio/PDF capabilities. New GPT-6.2 presets pass capped low-reasoning/encrypted-history requests; only the verified `low` level is declared because Hub metadata does not enumerate their levels.

With the patch, the preceding verified snapshot **769de0886** builds its sandbox and passes installed GPT-6.2 Sol, NVIDIA Nemotron 3.5 Super Text Preview and Claude Sonnet 5.5 requests. Atom accepts an image, creates/runs a file, switches providers, reopens SQLite and switches back. Seven installed adapter/loader hashes match that revision. The optional `nooa_usage_report` skill did not resolve and was omitted.

**The newest pinned snapshot's sandbox/terminal rerun is blocked:** the shared sandbox service hangs on `sbx ls -q`, with both ordinary and isolated state. The initial image pull separately hit an unavailable Docker Hub authentication service; the successful preceding build used the cached exact base via `--pull never`. Test clients were stopped; shared services were left running. The newest local full suite, provider matrix, legacy sessions and Atom switching passed, but no latest-snapshot sandbox or terminal pass is claimed. The earlier installed results above are explicitly for **769de0886**. No installer release was published.

## Reproduce

```bash
uv sync --locked --group dev --extra mcp --extra nemo-relay --extra gemini
uv run python -m pytest -n 4 --dist loadfile --no-loadscope-reorder
NOOA_MODEL_CONFIG=/path/to/model_config.yaml \
  uv run python experiments/llm_adapter_integration/run_quickstarts.py --env-file /path/to/.env
NOOA_MODEL_CONFIG=/path/to/live-models.yaml NOOA_INTEGRATION_GOOGLE=1 \
  NOOA_INTEGRATION_ENV_FILE=/path/to/.env \
  uv run python experiments/llm_adapter_integration/live_checks.py
uv run python experiments/llm_adapter_integration/validate_installer_preset.py /path/to/patched-installer
```

The live runner expects aliases `openai-chat`, `openai-responses`, `anthropic`, `litellm-chat`, `litellm-responses`, `nvidia-text`, and optional `gemini`. The first and last accept images; `nvidia-text` deliberately declares no media. Quickstart 13 needs a `vision` alias. For 16 on the Hub, set `DECISION_ADAPTER=openai-decisions`, `DECISION_ENDPOINT=https://inference-api.nvidia.com/v1/decisions`, `DECISION_MODEL=nvidia/alexwortega/openjev-4b`, and `DECISION_API_KEY_ENV=NVIDIA_INFERENCE_API_KEY`.

Copy `installed_checks.py` and the valid quickstart image into a disposable workspace, select `run --sbx --pr 813`, then run the check with the installed runtime-slot Python through `nooa-atom shell`. System `python3` in that shell does not contain NOOA. For Roy with the local installer patch, set `NOOA_ATOM_LAUNCHER` to that patched CLI too; otherwise it starts the normally installed host CLI.

Credentials remain in environment/private installer storage. Local raw logs are under `/tmp/nooa-integration-evidence-2026-12-18`; the final pinned run is in its `final-snapshot` directory.
