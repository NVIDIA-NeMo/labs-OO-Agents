# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A corpus of two reports and its semantic index, in tmp_path/data, for the tests of the agent and the evaluation.

NeMo Retriever builds and searches the index with a local embedding endpoint, which gives each text of VECTORS its
vector and refuses any other text. The first run downloads the model's tokenizer, with which NeMo Retriever checks every
text's length.
"""

import importlib.util
import json
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from nooa_officeqa.agent import Corpus, SemanticIndex

TABLE = "<table><tr><td>From fees on letters patent</td><td>1,408,527.94</td></tr></table>"
SCRIPTS = Path(__file__).parents[1] / "scripts"
MODEL, DIMENSIONS = "nvidia/nemotron-3.5-embed-1b", 2048


def vector(*components: float) -> list[float]:
    return [*components, *[0.0] * (DIMENSIONS - len(components))]


# A query scores the table 0.8, the text 0.6 and the text of 1901 0.7.
VECTORS = {
    "patent fees": vector(0.8, 0.6),
    "fees": vector(0.8, 0.6),
    "the table": vector(1),
    "the text": vector(0, 1),
    "a text of 1901": vector(0.5, 0.5, 0.5**0.5),
}


class Embeddings(BaseHTTPRequestHandler):
    def do_POST(self):
        texts = json.loads(self.rfile.read(int(self.headers["Content-Length"]))).get("input") or []
        if not texts or any(text not in VECTORS for text in texts):  # NIM answers an empty input with 400 too
            body, status = {"error": "no vector for the text"}, 400
        else:
            body, status = {"data": [{"index": i, "embedding": VECTORS[text]} for i, text in enumerate(texts)]}, 200
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *args):
        pass


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # for its dataclasses
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session", autouse=True)
def embedding_endpoint():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Embeddings)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("EMBEDDING_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        patch.setenv("EMBEDDING_API_KEY", "test")
        patch.setenv("EMBEDDING_MODEL", MODEL)
        patch.delenv("EMBEDDING_SERVED_MODEL", raising=False)
        patch.delenv("EMBEDDING_MODEL_PROVIDER_PREFIX", raising=False)
        patch.delenv("EMBEDDING_MODEL_REVISION", raising=False)
        yield
    server.shutdown()


@pytest.fixture
def corpus(tmp_path: Path) -> Corpus:
    directory = tmp_path / "data/corpus"
    directory.mkdir(parents=True)
    (directory / "report__1901.txt").write_text(f"Receipts\n\n{TABLE}", encoding="utf-8")
    (directory / "report__1902.txt").write_text("Expenditures of the Patent Office in 1902", encoding="utf-8")
    (tmp_path / "data/secret.txt").write_text("not part of the corpus", encoding="utf-8")
    return Corpus(directory)


@pytest.fixture(scope="session")
def built_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two blocks, the table of 1901 and the text of 1902, built once for every test that searches them."""
    build_index = load_script("build_index")
    table_start = len("Receipts\n\n")
    blocks = [
        (
            build_index.Block("report__1901.txt", 1901, 3, table_start, table_start + len(TABLE), "table", "Receipts"),
            "the table",
        ),
        (build_index.Block("report__1902.txt", 1902, 1, 0, 41, "text", ""), "the text"),
    ]
    directory = tmp_path_factory.mktemp("index")
    build_index.write_index(directory, blocks, run_mode="inprocess")
    return directory


@pytest.fixture
def index(tmp_path: Path, corpus: Corpus, built_index: Path) -> SemanticIndex:
    directory = tmp_path / "data/index"
    shutil.copytree(built_index, directory)
    return SemanticIndex(directory, corpus)
