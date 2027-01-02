# NVIDIA-labs Object Oriented Agents — Examples

This page is a catalog of runnable examples. For the explanation of how NOOA's
ideas fit together—and the design practices behind them—read the
[framework tour](../docs/tour.md).

## Run an example

From a repository checkout:

```bash
uv sync
export NOOA_MODEL_CONFIG=examples/quickstart/model_config.yaml
export NVIDIA_INFERENCE_API_KEY=...  # the key the shipped entry reads
uv run python examples/quickstart/01_first_generation_method.py
```

Most quickstarts load the model alias `quickstart` through
[`nooa.util.quickstart`](../src/nooa/util/quickstart.py). Its entry ships in
[`quickstart/model_config.yaml`](quickstart/model_config.yaml): it uses the
NVIDIA inference gateway and needs `NVIDIA_INFERENCE_API_KEY`. Everyone has
access to different models, so edit the entry (or copy it into your own
`model_config.yaml`) for a model you can use; `NOOA_MODEL_CONFIG` above points
NOOA at the file. See the root README's
[Connect a model](../README.md#1-connect-a-model) section when adapting an example.
The [multimodal quickstart](quickstart/13_multimodal.py) uses a saved alias
instead: configure `vision` with `nooa connect`; Connect checks image inputs and lists them in the entry. For local LLM setup, see
[Running NOOA With Local Models](../docs/local-models.md).

NOOA can execute LLM-generated Python. Run code-executing agents in an OS-level
sandbox, as described in the root README's [Quick Start safety note](../README.md#quick-start).

The [semantic-types quickstart](quickstart/18_semantic_types.py) has complete
setup instructions and an output guide in its opening docstring. It needs both
chat credentials and a decision endpoint; its instructions show the tested
NVIDIA gateway and OpenRouter configuration, including the exact key names.

## Quickstart catalog

The files are ordered from the smallest agent to integrations and operational
features. Each file is standalone and includes its exact run command.

| # | Example | What to inspect | Additional setup |
|---|---|---|---|
| 1 | [`01_first_generation_method.py`](quickstart/01_first_generation_method.py) | The smallest generation method: signature, docstring, ellipsis, return type | — |
| 2 | [`02_structured_outputs.py`](quickstart/02_structured_outputs.py) | Pydantic contracts, field constraints, and `PredictStrategy` | — |
| 3 | [`03_codeact_tools.py`](quickstart/03_codeact_tools.py) | Regular Python methods used as deterministic tools | — |
| 4 | [`04_strategies.py`](quickstart/04_strategies.py) | Choosing between Predict and CodeAct; per-instance `ShellTools` | — |
| 5 | [`05_progressive_disclosure.py`](quickstart/05_progressive_disclosure.py) | Discovering unfamiliar runtime objects with `doc()` | — |
| 6 | [`06_tracing.py`](quickstart/06_tracing.py) | Nested spans for orchestrators, generation methods, helpers, and durable journal traces | Optional: `uv run nooa start-dev` |
| 7 | [`07_dynamic_prompts.py`](quickstart/07_dynamic_prompts.py) | Trusted instance configuration in method docstrings | — |
| 8 | [`08_context_blocks.py`](quickstart/08_context_blocks.py) | Fixed and expression-backed context blocks | — |
| 9 | [`09_summarization.py`](quickstart/09_summarization.py) | Bounded event history with automatic summarization | — |
| 10 | [`10_skills.py`](quickstart/10_skills.py) | Direct `TextSkill` attachment and model-facing `SkillRegistry` activation | — |
| 11 | [`11_mcp.py`](quickstart/11_mcp.py) | A local wiki MCP server exposed as an agent tool | `uv sync --extra mcp` |
| 12 | [`12_memory.py`](quickstart/12_memory.py) | Offline long-term memory, recall, reflection, and forgetting | `uv sync --extra memory` |
| 13 | [`13_multimodal.py`](quickstart/13_multimodal.py) | Image inputs with CodeAct and Predict | A saved alias (`vision` by default) with an image type in `capabilities.media_input` |
| 14 | [`14_atif_trajectory.py`](quickstart/14_atif_trajectory.py) | Exporting ATIF trajectories for evals and downstream tooling | — |
| 15 | [`15_nemo_relay.py`](quickstart/15_nemo_relay.py) | NeMo Relay intercepts, guardrails, events, and nested generation | `uv sync --extra nemo-relay` |
| 16 | [`16_decisions.py`](quickstart/16_decisions.py) | A decision-only agent: choice, thresholded abstention, and batched questions with `DecideStrategy` | A decisions endpoint, e.g. `OPENROUTER_API_KEY` |
| 17 | [`17_custom_context.py`](quickstart/17_custom_context.py) | An independent context API and assembly policy in ordinary Python | — |
| 18 | [`18_semantic_types.py`](quickstart/18_semantic_types.py) | PIPES Figure 1 merchant-tag screening and Source-grounded text repair | Chat credentials plus `OPENROUTER_API_KEY` or `DECISION_ENDPOINT` (optional `DECISION_MODEL`) |

If you are new to NOOA, run examples 1–6 in order. After that, choose by the
capability you need rather than treating the remaining files as required steps.

### Text skill API

`TextSkill(path=...)` loads a skill whose documentation comes from `SKILL.md`.
Use its root-relative file manifest and its `ShellTools`, which starts in the
skill root (paths are not restricted to it):

```python
skill = TextSkill(path=ASSETS / "frontend-design")
try:
    print([file.path for file in skill.files])
    content = (await skill.shell.read("assets/prompt.txt")).text
    output = await skill.shell.run("python3 scripts/check.py")
finally:
    await skill.detach()  # closes the skill's shell
```

The former `read_file()` and `run_script()` helpers are removed. The shell
keeps its state between calls, including the directory: after
`shell.run("cd scripts")`, root-relative paths no longer resolve, so use
`skill.source_dir / file.path` when you need a stable path. A skill you create
yourself needs `await skill.detach()` once its shell has run; skills in a
`SkillRegistry` are detached by the registry, and registry reloads rebuild the
documentation, file manifest and shell.

## Advanced mechanics

These examples isolate lower-level extension points. Read the source first;
they are references rather than a second tutorial.

| Example | Focus |
|---|---|
| [`codeact_event_sequence.py`](advanced/codeact_event_sequence.py) | Raw events emitted during a CodeAct run |
| [`durable_hitl.py`](advanced/durable_hitl.py) | Resume a durable workflow after an interruption, illustrated with a human-input pause |
| [`memory.py`](advanced/memory.py) | Conversation history across method calls |
| [`prefill.py`](advanced/prefill.py) | Customizing the input prefill shown to generated code |
| [`swappable_execution_engines.py`](advanced/swappable_execution_engines.py) | Replacing the default Python execution engine |
| [`tracing_langfuse.py`](advanced/tracing_langfuse.py) | Langfuse trace export |
| [`tracing_otlp.py`](advanced/tracing_otlp.py) | Generic OTLP trace export |
| [`tracing_phoenix.py`](advanced/tracing_phoenix.py) | Phoenix trace export |

## Complete systems and benchmarks

These directories contain their own setup, architecture, and operational
documentation:

- [`arc_agi_3/`](arc_agi_3/README.md) — an interactive ARC-AGI-3 solver with
  isolated agent/environment processes, reusable skills, memory variants, and a
  live fleet dashboard.
- [`benchmarks/`](benchmarks/README.md) — the minimal Harbor-compatible benchmark
  adapter and agent example.
- [`cybergym/`](cybergym/README.md) — a portfolio-style multi-agent CyberGym
  implementation with independent finder lanes and deterministic PoC
  verification.
- [`officeqa_v2/`](officeqa_v2/README.md) — an OfficeQA Pro v2 agent over the
  U.S. Treasury reports, with semantic search through NVIDIA NeMo Retriever and
  a Harbor evaluation scored by the benchmark's official scorer.

For guided notebooks rather than standalone scripts, see the repository's
[`notebook_tutorials/`](../notebook_tutorials/README.md).

## Shared example assets

[`assets/`](assets/) contains data and helper services used by the quickstarts,
including the frontend-design `TextSkill` and the local wiki MCP server. It is
supporting material, not a separate example suite.
