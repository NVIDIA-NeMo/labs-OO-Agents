# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agent's parts: the corpus tools, semantic search over a small index, and the web tool's refusals."""

import asyncio
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

import nooa
from nooa.agentdoc.visibility import filter_module_globals, is_hidden_field

try:
    from nooa.llm.testing import fake_llm
except ImportError:
    from nooa.unifiedllm import get_llm_client

    def fake_llm():
        return get_llm_client("test/model")


from nooa_officeqa import agent
from nooa_officeqa.agent import (
    BenchmarkSourceBlocked,
    Corpus,
    OfficeQAAgent,
    OfficeQAAgentWithRules,
    SearchRequest,
    SemanticIndex,
    WebSearch,
)


def search(index: SemanticIndex, query: str | list[str] = "patent fees", **arguments) -> list[dict]:
    return asyncio.run(index.semantic_search(SearchRequest(query, **arguments)))


def test_corpus_lists_searches_and_reads_its_own_documents_only(corpus: Corpus) -> None:
    assert corpus.list_documents() == ["report__1901.txt", "report__1902.txt"]
    assert corpus.list_documents("1902") == ["report__1902.txt"]
    assert [hit["document"] for hit in corpus.search("PATENT")] == ["report__1901.txt", "report__1902.txt"]
    assert corpus.read_document("report__1902.txt", 0, 12)["text"] == "Expenditures"
    for name in ("../secret.txt", "missing.txt"):
        with pytest.raises(ValueError, match="inside the parsed corpus"):
            corpus.read_document(name)


def test_semantic_search_ranks_filters_and_previews(index: SemanticIndex) -> None:
    hits = search(index)
    assert [(hit["document"], hit["score"]) for hit in hits] == [("report__1901.txt", 0.8), ("report__1902.txt", 0.6)]
    assert hits[0]["preview"] == "From fees on letters patent | 1,408,527.94"
    assert [hit["document"] for hit in search(index, kind="text")] == ["report__1902.txt"]
    assert [hit["document"] for hit in search(index, years=(1902, 1905))] == ["report__1902.txt"]
    assert [hit["document"] for hit in search(index, name_contains="1901")] == ["report__1901.txt"]
    assert [hit["document"] for hit in search(index, name_contains="REPORT__190")] == [
        "report__1901.txt",
        "report__1902.txt",
    ]
    # matched literally, not as SQL wildcards or a regular expression, and safe with a quote
    for name in ("report%1901", "19_1", "report.*1902", "19'01"):
        assert search(index, name_contains=name) == []
    # the best score of a block over the queries
    assert [(hit["document"], hit["score"]) for hit in search(index, ["patent fees", "the text"])] == [
        ("report__1902.txt", 1.0),
        ("report__1901.txt", 0.8),
    ]


def test_a_year_range_keeps_the_documents_without_a_year() -> None:
    assert SearchRequest("fees", years=(1900, 1910)).where() == "(year IS NULL OR year BETWEEN 1900 AND 1910)"


def test_semantic_index_needs_the_embedding_endpoint_and_an_existing_index(corpus, tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="not found"):
        SemanticIndex(tmp_path / "missing-index", corpus)
    monkeypatch.delenv("EMBEDDING_BASE_URL")
    with pytest.raises(RuntimeError, match="EMBEDDING_BASE_URL"):
        SemanticIndex(tmp_path / "data/index", corpus)


def test_an_embedding_endpoint_without_a_key_gets_an_empty_one(monkeypatch) -> None:
    monkeypatch.delenv("EMBEDDING_API_KEY")
    assert SemanticIndex.embedding()["api_key"] == ""


def test_served_model_overrides_wire_name_while_checking_canonical_index_model(
    tmp_path: Path, corpus: Corpus, built_index: Path, monkeypatch
) -> None:
    import json
    import shutil

    from conftest import VECTORS

    seen_models: list[str | None] = []
    expected_model = ["proxy/custom-embed-bf16"]

    class StrictModelEmbeddings(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen_models.append(payload.get("model"))
            texts = payload.get("input") or []
            if payload.get("model") != expected_model[0]:
                body, status = {"error": f"unexpected model {payload.get('model')!r}"}, 403
            elif not texts or any(text not in VECTORS for text in texts):
                body, status = {"error": "no vector for the text"}, 400
            else:
                body, status = (
                    {"data": [{"index": i, "embedding": VECTORS[text]} for i, text in enumerate(texts)]},
                    200,
                )
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), StrictModelEmbeddings)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        index_dir = tmp_path / "data/index"
        shutil.copytree(built_index, index_dir)
        monkeypatch.setenv("EMBEDDING_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")

        # 1. EMBEDDING_SERVED_MODEL overrides wire model while checking canonical EMBEDDING_MODEL on the index.
        monkeypatch.setenv("EMBEDDING_SERVED_MODEL", "proxy/custom-embed-bf16")
        idx = SemanticIndex(index_dir, corpus)
        assert [(h["document"], h["score"]) for h in search(idx)] == [
            ("report__1901.txt", 0.8),
            ("report__1902.txt", 0.6),
        ]
        assert seen_models and all(model == "proxy/custom-embed-bf16" for model in seen_models)

        # 2. Provider prefix still applies to EMBEDDING_SERVED_MODEL when configured.
        seen_models.clear()
        expected_model[0] = "nvidia/custom-embed-bf16"
        monkeypatch.setenv("EMBEDDING_SERVED_MODEL", "custom-embed-bf16")
        monkeypatch.setenv("EMBEDDING_MODEL_PROVIDER_PREFIX", "nvidia")
        idx_prefixed = SemanticIndex(index_dir, corpus)
        assert [h["document"] for h in search(idx_prefixed)] == ["report__1901.txt", "report__1902.txt"]
        assert seen_models and all(model == "nvidia/custom-embed-bf16" for model in seen_models)

        # 3. A genuinely different canonical EMBEDDING_MODEL still fails fast against the index metadata.
        monkeypatch.delenv("EMBEDDING_MODEL_PROVIDER_PREFIX", raising=False)
        monkeypatch.setenv("EMBEDDING_MODEL", "nvidia/llama-nemotron-embed-1b-v2")
        idx_wrong = SemanticIndex(index_dir, corpus)
        with pytest.raises(ValueError, match="does not match model"):
            search(idx_wrong)
    finally:
        server.shutdown()


def test_search_request_checks_its_arguments() -> None:
    with pytest.raises(ValueError, match="top_k must be 1 to 10"):
        SearchRequest("fees", top_k=11)
    assert SearchRequest("fees", top_k=40, per_document=True).top_k == 40
    with pytest.raises(ValueError, match="kind must be"):
        SearchRequest("fees", kind="chart")
    with pytest.raises(ValueError, match="queries must be"):
        SearchRequest([" "])


def test_a_failed_embedding_is_a_request_miss(index, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="nooa_officeqa.request_misses"):
        [hit] = search(index, "a query that the endpoint refuses")
    assert hit["error"].startswith("ValueError: ") and hit["error"].endswith(". Continue with self.search.")
    assert "embedding request failed" in caplog.text


def test_non_embedding_value_errors_propagate(index, monkeypatch) -> None:
    def boom(request):
        raise ValueError("Query embedding model mismatch")

    monkeypatch.setattr(index, "_best_blocks", boom)
    with pytest.raises(ValueError, match="mismatch"):
        search(index, "fees")


def test_web_search_refuses_benchmark_sources_and_other_schemes() -> None:
    request = httpx.Request("GET", "https://huggingface.co/datasets/databricks/officeqa-pro-v2")
    with pytest.raises(BenchmarkSourceBlocked):
        asyncio.run(WebSearch._refuse_benchmark_sources(request))
    with pytest.raises(ValueError, match="HTTP"):
        asyncio.run(WebSearch().fetch_url("ftp://example.com/file.txt"))


def test_web_search_refuses_a_redirect_to_a_benchmark_source() -> None:
    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "https://huggingface.co/datasets/databricks/officeqa-pro-v2")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        result = asyncio.run(WebSearch().fetch_url(f"http://127.0.0.1:{server.server_port}/report"))
    finally:
        server.shutdown()
    assert result["error"].startswith("BenchmarkSourceBlocked: This source is not available to the agent")


def test_web_search_transport_or_timeout_error_is_not_a_request_miss(monkeypatch, caplog) -> None:
    class FailingClient:
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method: str, url: str):
            raise self._exc

    web = WebSearch()
    for exc in (httpx.ConnectTimeout("timed out"), TimeoutError("overall timeout")):
        monkeypatch.setattr(web, "_client", lambda err=exc: FailingClient(err))
        with caplog.at_level(logging.WARNING, logger="nooa_officeqa.request_misses"):
            result = asyncio.run(web.fetch_url("https://example.com/slow"))
        assert result["error"].startswith(f"{type(exc).__name__}: ")
        assert caplog.records == []


def test_the_model_gets_the_instruction_once_and_whole(corpus, index) -> None:
    llm = fake_llm()
    for agent_class in (OfficeQAAgent, OfficeQAAgentWithRules):
        prompt = asyncio.run(
            nooa.build_prompt_data(agent_class(llm=llm, corpus=corpus, index=index).answer, "INSTRUCTION-7F3A")
        )
        assert "INSTRUCTION-7F3A" not in prompt.task_prompt  # only NOOA's first cell prints it
        assert "pprint(instruction, " in prompt.inspect_prefill and "max_string=10000" in prompt.inspect_prefill


def test_agent_requires_an_explicit_llm() -> None:
    with pytest.raises(TypeError, match="llm"):
        OfficeQAAgent()


def test_the_model_sees_the_agent_and_its_result_but_not_its_parts() -> None:
    classes = {
        name
        for name, value in filter_module_globals(agent).items()
        if isinstance(value, type) and value.__module__ == agent.__name__
    }
    assert classes == {"OfficeQAAgent", "OfficeQAResult"}
    assert all(is_hidden_field(OfficeQAAgent, name) for name in ("_corpus", "_semantic_index", "_web_search"))
