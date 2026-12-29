# OfficeQA Pro v2 Agent

Reference agent for [OfficeQA Pro v2](https://huggingface.co/datasets/databricks/officeqa-pro-v2) over historical U.S.
Treasury reports, combining CodeAct Python execution, semantic retrieval with
[NVIDIA NeMo Retriever](https://github.com/NVIDIA/NeMo-Retriever) and NVIDIA Nemotron 3.5 Embed 1B, and containerized
evaluation with [Harbor](https://harborframework.com) using Databricks' official scorer.

Two agent variants are included, differing only in their prompt:

- `OfficeQAAgent` — generic prompt;
- `OfficeQAAgentWithRules` — adds domain rules for locating, reading, and verifying values in Treasury tables (e.g.
  fiscal years are named for the year they end, and later bulletins restate earlier years).

## Published benchmark results

Three runs of each agent across all 90 questions in Harbor ([below](#2-evaluate-with-harbor)), using **GPT-6.1 Sol**
(OpenAI Responses API, reasoning effort `xhigh`, 32,768-token reply ceiling, 20-minute timeout per question) and **NVIDIA
Nemotron 3.5 Embed 1B** for semantic retrieval:

| Agent | Individual runs | Mean | Spread |
|---|---|---|---|
| `OfficeQAAgent` | 73.0%, 71.9%, 71.6% | 72.2% | 1.4 pp |
| `OfficeQAAgentWithRules` | 74.2%, 77.5%, 73.3% | 75.0% | 4.2 pp |

Scores vary by a few percentage points between runs, so compare configurations by the mean of multiple runs.

## How it fits together

`OfficeQAAgent` (see the [framework tour](../../docs/tour.md) for how generation methods and CodeAct work) exposes
deterministic tools to the model's Python REPL until it returns an `OfficeQAResult` (`rationale` and `final_answer`):

- `search`, `read_document`, and `list_documents` over the 1,435 Treasury reports formatted as text files (with tables
  preserved as HTML);
- `semantic_search` over 225,470 table and long-text blocks, each embedded from its report name, active title/section
  heading, and first 6,000 characters;
- `fetch_url` for known external URLs, blocking any URL or redirect referencing Hugging Face, OfficeQA, or Databricks;
- `self.events.collapse(...)` (via `EventsApi`) so the agent can compact earlier tool output and keep long multi-report
  investigations within context.

`Corpus` and `SemanticIndex` are loaded once and can be shared across agent instances:

```python
from nooa_officeqa import CORPUS, INDEX
from nooa_officeqa.agent import Corpus, OfficeQAAgent, SemanticIndex

corpus = Corpus(CORPUS)
index = SemanticIndex(INDEX, corpus)
agent = OfficeQAAgent(llm=llm, corpus=corpus, index=index)  # llm: a nooa.llm LLM, e.g. from nooa_officeqa.llm.load_model
result = await agent.answer("What were the total Medicare outlays in FY1994?")
print(result.final_answer, result.rationale)
```

> **Safety note:** In-process execution runs model-generated Python as your user with access to your filesystem and
> environment (see the root [Quick Start safety note](../../README.md#quick-start)). The Harbor evaluation below runs
> each question inside an isolated Docker container.

### Reusable components

| Component | Role | Entry point |
|---|---|---|
| NVIDIA Nemotron 3.5 Embed 1B | Embeds document blocks (report name + heading + first 6,000 chars) and agent queries | `.env.example`, `read_blocks` in `scripts/build_index.py` |
| [NVIDIA NeMo Retriever](https://github.com/NVIDIA/NeMo-Retriever) | Streams block ingestion into an embedded LanceDB table (no external VDB server) and runs SQL-filtered dense retrieval | `write_index` in `scripts/build_index.py`, `SemanticIndex` in `nooa_officeqa/agent.py` |
| Domain & context patterns | Table-verification prompt rules and event-history compaction (`self.events.collapse`) | `OfficeQAAgentWithRules`, `OfficeQAAgent` in `nooa_officeqa/agent.py` |

The retrieval layer is decoupled from NOOA: `Corpus`, `SemanticIndex`, `SearchRequest`, and the table-reading rules in
`OfficeQAAgentWithRules` are plain Python (only `OfficeQAAgent` subclasses NOOA's `Agent`), so you can drop them into
another harness or query the built index directly with NeMo Retriever:

```python
from nemo_retriever.graph.retriever import Retriever
from nooa_officeqa.agent import SemanticIndex

retriever = Retriever(vdb_kwargs={"uri": "data/index", "table_name": "blocks"}, embed_kwargs=SemanticIndex.embedding())
[hits] = retriever.queries(
    ["Medicare outlays by fiscal year"],
    top_k=3,
    vdb_kwargs={"where": "kind = 'table' AND year BETWEEN 1990 AND 2000", "retrieval_mode": "dense"},
)
for hit in hits:
    print(hit["metadata"]["document"], hit["metadata"]["page"], 1 - hit["_distance"] / 2)
```

Each hit carries the block fields in `hit["metadata"]` and its squared L2 distance in `hit["_distance"]`, which for
unit vectors equals `2 - 2 * cosine_similarity`. (If your endpoint requires a non-canonical `EMBEDDING_SERVED_MODEL`
wire name, use `SemanticIndex` directly instead of constructing `Retriever` with `SemanticIndex.embedding()`.)

## Install

Prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/), an LLM endpoint, an embedding endpoint serving the index
model, Hugging Face access to `databricks/officeqa-pro-v2`, and [Docker Engine](https://docs.docker.com/engine/install/)
usable without `sudo` ([Linux post-install](https://docs.docker.com/engine/install/linux-postinstall/)) for Harbor.

This example is its own uv project; run all commands below from `examples/officeqa_v2/`:

```bash
cd examples/officeqa_v2
uv sync
cp .env.example .env    # then fill in your endpoints and keys
```

## Configure

Fill in `.env` following [`.env.example`](.env.example), which documents each variable with hosted, proxy, and
self-hosted examples for the LLM endpoint, NeMo Retriever embedding endpoint, and Hugging Face dataset token. For the
default hosted embedding endpoint (`https://integrate.api.nvidia.com/v1`), register at
[build.nvidia.com](https://build.nvidia.com) to obtain an `nvapi-...` API key for trial and evaluation use (or point
`EMBEDDING_BASE_URL` at a self-hosted NVIDIA NIM endpoint).

Agent and model settings (`agent`, `concurrency`, `adapter`, `reasoning_level`, `max_output_tokens`) live in
`configs/officeqa_agent.yaml` and `configs/officeqa_agent_rules.yaml`. `model` is the endpoint's own model id and
`base_url` its API base URL (from `LLM_MODEL` and `LLM_BASE_URL`); `adapter` is `openai-responses` (the default, the
OpenAI Responses API) or `openai-chat` (Chat Completions). [`nooa_officeqa/llm.py`](nooa_officeqa/llm.py) turns them
into one NOOA model config entry and loads it; the key is read from `OPENAI_API_KEY`. For provider-specific options, refer to your
endpoint provider, NOOA's [model configuration](../../docs/model-configuration.md), and
[NeMo Retriever](https://github.com/NVIDIA/NeMo-Retriever).

## Try the notebook on Brev

The OfficeQA Pro v2 Brev Launchable link is in progress. Once it’s ready, open the Launchable and try the
[notebook](notebooks/officeqa_pro_v2.ipynb) to run the agent on a Medicare question and explore the evidence.


## Run

### 1. Download the data and prebuilt semantic index

```bash
uv run --env-file .env python scripts/download_data.py --all
```

Downloads the Databricks-parsed reports into `data/officeqa-pro-v2/parsed_corpus/jsons` (~761 MB), writes one text file
per report into `data/corpus`, and downloads the prebuilt [LanceDB](https://lancedb.com) semantic index (~2.5 GB,
225,470 table and long-text blocks embedded with `nvidia/nemotron-3.5-embed-1b`, with an `IVF_HNSW_SQ` vector index and
`BTree` (`year`) / `Bitmap` (`kind`) scalar indexes) into `data/index`. Reference answers are not saved under `data/`;
they are written only into Harbor task verifiers (see [Isolation](#isolation)).

You can also download each part separately:

- `uv run --env-file .env python scripts/download_data.py` — corpus only (`data/corpus`)
- `uv run --env-file .env python scripts/download_data.py --index` — prebuilt semantic index only (`data/index`;
  defaults to latest `main` at `indexes/nemotron-3.5-embed-1b/blocks.lance`, overridable via `--index-revision` and
  `--index-path`)

#### Optional: build the semantic index locally

If you prefer to build `data/index` yourself (for example, to customize block extraction or embed with another model)
instead of downloading the prebuilt index:

```bash
uv run --env-file .env python scripts/build_index.py
```

Extracts 225,470 table and long-text (≥200 characters) blocks and streams them through NeMo Retriever's batch ingestor
(`run_mode="batch"`, using local Ray workers across available CPU cores with bounded memory) into an embedded
[LanceDB](https://lancedb.com) table at `data/index` (~2.5 GB on disk). NeMo Retriever handles batching, concurrent
embedding calls, and builds the `IVF_HNSW_SQ` vector index; the script then adds top-level typed `document`, `year`,
and `kind` columns with `BTree` (`year`) and `Bitmap` (`kind`) scalar indexes for SQL pre-filtering
(`kind = 'table' AND year BETWEEN 1914 AND 1918`). Expect a few hours depending on embedding endpoint throughput; an
interrupted build starts over.

### 2. Evaluate with Harbor

Harbor runs each question in its own Docker container with read-only mounts for the package, configs, corpus, and
index. Reference answers enter the container only during verification, where Databricks' official scorer runs at its
default tolerance of `0`.

Verify your setup on a single question first (the first run builds the shared task Docker image, which takes a few
minutes):

```bash
uv run --env-file .env python scripts/write_harbor_tasks.py --config configs/officeqa_agent.yaml --questions 0
uv run --env-file .env harbor run -c jobs/harbor.yaml
```

Then run the full 90-question benchmark (pass `--config configs/officeqa_agent_rules.yaml` for `OfficeQAAgentWithRules`):

```bash
uv run --env-file .env python scripts/write_harbor_tasks.py --config configs/officeqa_agent.yaml
uv run --env-file .env harbor run -c jobs/harbor.yaml
```

`write_harbor_tasks.py` generates one Harbor task per question under `datasets/officeqa-pro-v2` and renders
`jobs/harbor.yaml` from `configs/harbor.yaml`. Pass `--questions 0 7` to generate a subset. At concurrency 8, a full
90-question run takes roughly two hours; re-run `harbor run` for additional runs. Container endpoints must be reachable
from Docker's network (do not use `localhost` for host-bound services).

Harbor retries trials without a verdict up to three times (container/agent failures or unanswered embedding
requests logged by `nooa_officeqa/harbor/run.py`) and removes failed attempts. Timed-out trials (20-minute limit) keep
their verdict of `0`. Trials that still fail after three retries record their error in `result.json` with no verdict;
our published run scores exclude no-verdict trials, whereas Harbor's default job mean counts them as `0`.

## Where results appear

Each completed trial is written under `jobs/<job>/<trial>/`:

```text
jobs/<job>/<trial>/
├── verifier/reward.json    # score from Databricks' official scorer
├── result.json             # Harbor execution metadata
├── trial.log               # Harbor trial log
└── agent/
    ├── answer.json         # model final_answer and rationale
    └── traces/             # OpenTelemetry spans in NOOA journal format
```

To inspect traces in the trace viewer, run `uv run nooa import-traces examples/officeqa_v2/jobs/<job>` from the
repository root (`../..`).

### Isolation

Each task container mounts only `nooa_officeqa/`, `configs/`, `data/corpus/`, and `data/index/` read-only. Reference
answers exist only under `datasets/officeqa-pro-v2/*/tests/`, which Harbor injects after the agent finishes. Containers
receive LLM and embedding credentials, never `HF_TOKEN`, and `fetch_url` blocks URLs and redirects mentioning Hugging
Face, OfficeQA, or Databricks.

## Layout

| Path | Role |
|---|---|
| `nooa_officeqa/agent.py` | `OfficeQAAgent`, `OfficeQAAgentWithRules`, `OfficeQAResult`, `Corpus`, `SemanticIndex`, and `WebSearch` |
| `nooa_officeqa/__init__.py` | Dataset repository/revision constants and local data paths |
| `nooa_officeqa/official/` | Databricks' official scorer (`reward.py`, vendored unchanged) and licenses |
| `nooa_officeqa/harbor/` | Harbor agent adapter, container runner (`run.py`), and task template |
| `scripts/download_data.py` | Downloads parsed Treasury reports (`data/corpus`) and prebuilt semantic index (`--index` / `--all`) |
| `scripts/build_index.py` | Optionally builds the LanceDB semantic index locally with NeMo Retriever and adds scalar filter indexes |
| `scripts/write_harbor_tasks.py` | Downloads `officeqa_pro_v2.csv`, generates per-question Harbor tasks, and renders `jobs/harbor.yaml` |
| `configs/` | Agent evaluation configs (`officeqa_agent*.yaml`) and Harbor job template (`harbor.yaml`) |
| `tests/` | Unit tests for the agent, scripts, and Harbor integration |

## Tests

```bash
uv run pytest -q
```

## Licenses

`nooa_officeqa/official/reward.py` is Databricks' official OfficeQA scorer under the Apache 2.0 license (see
`nooa_officeqa/official/NOTICE`, the repository root [LICENSE](../../LICENSE), and
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)). The rest of this example is licensed under the repository
[Apache 2.0 license](../../LICENSE).

The [OfficeQA Pro v2](https://huggingface.co/datasets/databricks/officeqa-pro-v2) dataset is not distributed with this
repository and is downloaded separately at runtime from Hugging Face (`officeqa_pro_v2.csv` is licensed under CC BY-SA
4.0; the parsed U.S. Treasury reports are U.S. government works in the public domain). Building the Harbor container
image also downloads the tokenizer for `nvidia/nemotron-3.5-embed-1b` from Hugging Face, and the agent's `fetch_url`
tool accesses external web pages.

**NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those
retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and
licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and
licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use
case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or
warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal
consequences from your use or inability to use this software or any retrieved materials. Use this software and the
retrieved materials at your own risk.**
