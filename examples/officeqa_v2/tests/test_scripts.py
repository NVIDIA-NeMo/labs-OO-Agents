# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The scripts: each block of the index locates its element in the report's text file, and the agent searches the index
that the build writes."""

import asyncio
import json
import os
from pathlib import Path

import lancedb
import pytest
from conftest import load_script
from nemo_retriever.common.vdb.records import VdbUploadError

import nooa_officeqa as officeqa
from nooa_officeqa.agent import Corpus, SearchRequest, SemanticIndex


def hits(index: SemanticIndex, **arguments) -> list[tuple[str, float]]:
    return [
        (hit["document"], hit["score"])
        for hit in asyncio.run(index.semantic_search(SearchRequest("fees", top_k=2, **arguments)))
    ]


def test_a_block_locates_its_element_in_the_report_text(tmp_path: Path) -> None:
    download_data, build_index = load_script("download_data"), load_script("build_index")
    text_block = "The receipts of the fiscal year, " * 10
    elements = [
        {"type": "title", "content": " RECEIPTS "},
        {"type": "figure", "content": None},
        {"type": "section_header", "content": "Customs"},
        {"type": "text", "content": "Too short to embed."},
        {"type": "table", "content": "<table><tr><td>1,000</td></tr></table>"},
        {"type": "text", "content": text_block},
    ]
    report = tmp_path / "combined_statement__historical__cs-1901.json"
    report.write_text(json.dumps({"document": {"elements": elements}}), encoding="utf-8")
    text = download_data.report_text(report)
    blocks = build_index.read_blocks(report)
    assert [(block.kind, block.heading, block.year) for block, _ in blocks] == [
        ("table", "RECEIPTS / Customs", 1901),
        ("text", "RECEIPTS / Customs", 1901),
    ]
    assert [text[block.start : block.end] for block, _ in blocks] == [elements[4]["content"], text_block.strip()]
    assert blocks[0][1] == "combined statement historical cs-1901. RECEIPTS / Customs. " + elements[4]["content"]


def test_the_agent_searches_the_index_that_the_build_writes(tmp_path: Path, corpus: Corpus) -> None:
    build_index = load_script("build_index")
    blocks = [
        (build_index.Block("report__1901.txt", 1901, 3, 10, 40, "table", "Receipts"), "the table"),
        (build_index.Block("report__1901.txt", None, 1, 0, 8, "text", ""), "a text of 1901"),
        (build_index.Block("report__1902.txt", 1902, 1, 0, 41, "text", ""), "the text"),
    ]
    directory = tmp_path / "data/index"
    build_index.write_index(directory, blocks, run_mode="inprocess")
    table = lancedb.connect(directory).open_table(SemanticIndex.TABLE)
    for field in build_index.FILTER_COLUMNS:
        assert table.schema.field(field.name).type == field.type
    assert table.schema.metadata[b"nemo_retriever.embedding_model_name"] == os.environ["EMBEDDING_MODEL"].encode()
    assert {idx.name: idx.index_type for idx in table.list_indices()} == {
        "vector_idx": "IvfHnswSq",
        "year_idx": "BTree",
        "kind_idx": "Bitmap",
    }
    index = SemanticIndex(directory, corpus)
    assert hits(index) == [("report__1901.txt", 0.8), ("report__1901.txt", 0.7)]
    assert hits(index, years=(1902, 1905)) == [("report__1901.txt", 0.7), ("report__1902.txt", 0.6)]
    assert hits(index, per_document=True) == [("report__1901.txt", 0.8), ("report__1902.txt", 0.6)]


def test_build_index_stamps_canonical_model_when_served_model_differs(
    tmp_path: Path, corpus: Corpus, monkeypatch
) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from conftest import MODEL, VECTORS

    build_index = load_script("build_index")
    seen_models: list[str | None] = []

    class ProxyEmbeddings(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen_models.append(payload.get("model"))
            texts = payload.get("input") or []
            if payload.get("model") != "proxy/custom-embed-bf16":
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

    default_url = os.environ["EMBEDDING_BASE_URL"]
    server = ThreadingHTTPServer(("127.0.0.1", 0), ProxyEmbeddings)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("EMBEDDING_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.setenv("EMBEDDING_MODEL", MODEL)
        monkeypatch.setenv("EMBEDDING_SERVED_MODEL", "proxy/custom-embed-bf16")
        blocks = [
            (build_index.Block("report__1901.txt", 1901, 3, 10, 40, "table", "Receipts"), "the table"),
            (build_index.Block("report__1902.txt", 1902, 1, 0, 41, "text", ""), "the text"),
        ]
        directory = tmp_path / "data/index"
        build_index.write_index(directory, blocks, run_mode="inprocess")
        assert seen_models and all(model == "proxy/custom-embed-bf16" for model in seen_models)
        table = lancedb.connect(directory).open_table(SemanticIndex.TABLE)
        assert table.schema.metadata[b"nemo_retriever.embedding_model_name"] == MODEL.encode()
    finally:
        server.shutdown()

    # The built index works out of the box with a standard NIM endpoint (no EMBEDDING_SERVED_MODEL set).
    monkeypatch.setenv("EMBEDDING_BASE_URL", default_url)
    monkeypatch.delenv("EMBEDDING_SERVED_MODEL", raising=False)
    assert hits(SemanticIndex(directory, corpus)) == [("report__1901.txt", 0.8), ("report__1902.txt", 0.6)]


def test_build_index_fails_on_empty_or_unembedded_blocks(tmp_path: Path) -> None:
    build_index = load_script("build_index")
    with pytest.raises(ValueError, match="No blocks"):
        build_index.write_index(tmp_path / "empty", [], run_mode="inprocess")
    bad = [(build_index.Block("report__1901.txt", 1901, 1, 0, 5, "text", ""), "unrecognized passage")]
    with pytest.raises(VdbUploadError):
        build_index.write_index(tmp_path / "bad", bad, run_mode="inprocess")


def test_interrupted_conversion_is_not_reused_even_with_all_filenames(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(officeqa, "REPORT_COUNT", 1)
    download_data = load_script("download_data")
    monkeypatch.setattr(download_data, "snapshot_download", lambda *args, **kwargs: None)
    report = tmp_path / officeqa.PARSED_REPORTS / "report.json"
    report.parent.mkdir(parents=True)
    valid = '{"document":{"elements":[{"content":"Complete"}]}}'
    report.write_text(valid, encoding="utf-8")
    corpus = download_data.download_corpus(root=tmp_path)
    assert officeqa.corpus_ready(tmp_path)

    report.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        download_data.download_corpus(root=tmp_path, force=True)
    assert not officeqa.corpus_ready(tmp_path)
    (corpus / "report.txt").write_text("Partial", encoding="utf-8")
    report.write_text(valid, encoding="utf-8")
    download_data.download_corpus(root=tmp_path)
    assert (corpus / "report.txt").read_text(encoding="utf-8") == "Complete\n"


def test_download_index_installs_atomically_and_reuses_local_index(tmp_path: Path, monkeypatch) -> None:
    download_data = load_script("download_data")

    # Missing index at revision/path raises a clear error pointing to build_index.py / --index-revision.
    monkeypatch.setattr(download_data, "snapshot_download", lambda *args, **kwargs: str(kwargs["local_dir"]))
    with pytest.raises(RuntimeError, match="not found at .*@main"):
        download_data.download_index(root=tmp_path)

    calls = []

    def fake_snapshot_download(*args, **kwargs):
        calls.append(kwargs)
        target = Path(kwargs["local_dir"]) / "indexes/nemotron-3.5-embed-1b/blocks.lance/_versions"
        target.mkdir(parents=True)
        (target / "1.manifest").write_bytes(b"ok")
        return str(kwargs["local_dir"])

    monkeypatch.setattr(download_data, "snapshot_download", fake_snapshot_download)
    installed = download_data.download_index(root=tmp_path)
    assert installed == tmp_path / "data/index"
    assert (installed / "blocks.lance/_versions/1.manifest").read_bytes() == b"ok"
    assert len(calls) == 1
    assert calls[0]["revision"] is None
    assert calls[0]["allow_patterns"] == ["indexes/nemotron-3.5-embed-1b/blocks.lance/**"]

    # Second call reuses data/index without touching HF Hub.
    assert download_data.download_index(root=tmp_path) == installed
    assert download_data.download_index(root=tmp_path, revision="main") == installed
    with pytest.raises(RuntimeError, match="Move it aside"):
        download_data.download_index(root=tmp_path, revision="different")
    with pytest.raises(RuntimeError, match="Move it aside"):
        download_data.download_index(root=tmp_path, path="indexes/other")
    assert len(calls) == 1

    # Explicit revision override still uses the default index path.
    other = tmp_path / "other"
    download_data.download_index(root=other, revision="refs/pr/4")
    assert len(calls) == 2
    assert calls[1]["revision"] == "refs/pr/4"
    assert calls[1]["allow_patterns"] == ["indexes/nemotron-3.5-embed-1b/blocks.lance/**"]
