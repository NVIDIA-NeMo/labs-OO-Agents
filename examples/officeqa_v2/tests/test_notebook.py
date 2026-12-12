# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import asyncio
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/officeqa_pro_v2.ipynb"


@pytest.mark.parametrize(
    ("state", "setup_mode"),
    [
        ("access_denied", "hosted"),
        ("ready", "configured"),
        ("agent_error", "configured"),
        ("ready", "hosted"),
        ("ready", "self-hosted"),
    ],
)
def test_notebook_runs_the_agent_directly_and_opens_its_trace(tmp_path, monkeypatch, capsys, state, setup_mode):
    root = tmp_path
    notebook_path = root / "notebooks/officeqa_pro_v2.ipynb"
    notebook_path.parent.mkdir()
    notebook_path.write_bytes(NOTEBOOK.read_bytes())
    monkeypatch.chdir(notebook_path.parent)

    displayed = []
    questions = []
    opened_traces = []
    clients_closed = []
    local_embedding_starts = []
    trace_dir = root / "data/notebook-logs/traces"
    trace_dir.mkdir(parents=True)
    (trace_dir / "zzz-old-run.jsonl").write_text("older trace", encoding="utf-8")

    embedding_model = "nvidia/nemotron-3.5-embed-1b"
    local_embedding_url = "http://127.0.0.1:8000/v1"
    hosted_embedding_url = "https://embedding.example/v1"
    reasoning_url = "https://reasoning.example/v1"
    reasoning_key = "test-reasoning-secret"
    ngc_key = "test-ngc-secret"
    embedding_key = "test-embedding-secret"
    configured_environment = {}
    if state == "access_denied":
        settings = []
        keys = []
    elif setup_mode == "hosted":
        settings = [
            ("Embedding option", "2"),
            ("Embedding API base URL", hosted_embedding_url),
            ("Embedding model ID", "hosted-embedding"),
            ("Reasoning API base URL", reasoning_url),
            ("Reasoning model ID", "example"),
            ("Reasoning API type", "responses"),
        ]
        keys = [("Embedding API key", embedding_key), ("Reasoning API key", reasoning_key)]
    elif setup_mode == "self-hosted":
        settings = [
            ("Embedding option", "1"),
            ("Reasoning API base URL", reasoning_url),
            ("Reasoning model ID", "example"),
            ("Reasoning API type", ""),
        ]
        keys = [("Reasoning API key", reasoning_key), ("NGC API key", ngc_key)]
    else:
        settings = []
        keys = []
        configured_environment = {
            "LLM_MODEL": "openai/example",
            "LLM_BASE_URL": reasoning_url,
            "LLM_CLIENT_TYPE": "responses",
            "LLM_API_KEY": reasoning_key,
            "EMBEDDING_BASE_URL": hosted_embedding_url,
        }

    expected_embedding_environment = {
        "EMBEDDING_MODEL": embedding_model,
        "EMBEDDING_BASE_URL": local_embedding_url if setup_mode == "self-hosted" else hosted_embedding_url,
        "EMBEDDING_SERVED_MODEL": {
            "self-hosted": "local-embedding",
            "hosted": "hosted-embedding",
            "configured": "",
        }[setup_mode],
        "EMBEDDING_API_KEY": embedding_key if setup_mode == "hosted" else "",
    }

    def install(name, **members):
        module = ModuleType(name)
        vars(module).update(members)
        monkeypatch.setitem(sys.modules, name, module)

    class SetupUnavailable(Exception):
        pass

    def prepare_setup(root, release, *, use_local_index, get_hf_token=None):
        assert not use_local_index
        if state == "access_denied":
            raise SetupUnavailable("Check your Hugging Face token and access to OfficeQA Pro v2, then retry.")
        return SimpleNamespace(corpus=root / "data/corpus", index=root / "data/index")

    def start_local_embedding(example_root, *, get_ngc_key):
        assert example_root == root
        assert get_ngc_key() == ngc_key
        local_embedding_starts.append(example_root)
        return "local-embedding"

    def make_corpus(path):
        assert path == root / "data/corpus"
        return object()

    async def search(request):
        assert request.kind == "table"
        return []

    def make_index(path, corpus):
        assert path == root / "data/index"
        for name, value in expected_embedding_environment.items():
            assert os.getenv(name, "") == value
        return SimpleNamespace(corpus=corpus, semantic_search=search)

    async def close_client():
        clients_closed.append(True)

    def make_llm(alias, *, config):
        assert alias == "officeqa"
        options = config[alias]
        assert options["model"] == "openai/example"
        assert options["api_base"] == reasoning_url
        assert options["adapter"] == ("litellm-chat" if setup_mode == "self-hosted" else "litellm-responses")
        assert os.environ[options["api_key_env"]] == reasoning_key
        return SimpleNamespace(aclose=close_client)

    active_session = None

    @contextmanager
    def session_scope(session):
        nonlocal active_session
        assert active_session is None
        active_session = session
        try:
            yield
        finally:
            active_session = None

    def make_agent(*, llm, corpus, index):
        assert llm.aclose == close_client
        assert index.corpus is corpus

        async def answer(question):
            assert active_session is not None
            questions.append(question)
            (trace_dir / f"{active_session}.jsonl").write_text("test trace", encoding="utf-8")
            if state == "agent_error":
                raise RuntimeError(f"Endpoint returned {reasoning_key}")
            return SimpleNamespace(final_answer="Example answer", rationale="Example calculation")

        def query(*, type, limit):
            assert (type, limit) == ("Summary", 1)
            if len(questions) == 1:
                return [SimpleNamespace(summary_tag="2..3", summary_text="Kept the revised Treasury figure")]
            return []

        return SimpleNamespace(answer=answer, events=SimpleNamespace(query=query))

    class TraceExplorer:
        @classmethod
        async def from_file(cls, path):
            assert path != trace_dir / "zzz-old-run.jsonl"
            assert path.read_text(encoding="utf-8") == "test trace"
            opened_traces.append(path)
            return cls()

        async def get_overview(self):
            return "## Agent call tree"

    def read_medicare_columns(corpus, report_year):
        return {
            year: {
                "fiscal_year": year,
                "report_year": report_year,
                "column": f"FY{year}",
                "printed_value": f"{amount:,}",
                "value_millions": amount,
                "start": 0,
                "end": 100,
            }
            for year, amount in [(report_year, report_year * 100), (report_year - 1, (report_year - 1) * 100 + 1)]
        }

    install("IPython.display", display=displayed.append, FileLink=str, Markdown=str)
    install(
        "notebook_setup",
        SetupUnavailable=SetupUnavailable,
        load_release=lambda root: SimpleNamespace(embedding_model=embedding_model),
        prepare_setup=prepare_setup,
    )
    install(
        "notebook_embedding",
        LOCAL_EMBEDDING_URL=local_embedding_url,
        EmbeddingSetupError=RuntimeError,
        start_local_embedding=start_local_embedding,
    )
    install(
        "nooa_officeqa.agent",
        Corpus=make_corpus,
        SemanticIndex=make_index,
        OfficeQAAgentWithRules=make_agent,
        SearchRequest=SimpleNamespace,
    )
    install("nooa.llm", load_llm=make_llm, close_llm_connections=close_client)
    install(
        "nooa.tracing",
        enable_tracing=lambda **kwargs: None,
        flush_traces=lambda: None,
        exporters=SimpleNamespace(jsonl=lambda path: path),
        session_scope=session_scope,
    )
    install("nooa.trace_explorer", TraceExplorer=TraceExplorer)
    install(
        "notebook_evidence",
        read_medicare_columns=read_medicare_columns,
        read_source_span=lambda *args: None,
        table_rows=lambda *args: [],
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("The notebook launched a command."))
    for name in (
        *expected_embedding_environment,
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_CLIENT_TYPE",
        "LLM_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "NGC_API_KEY",
        "HF_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in configured_environment.items():
        monkeypatch.setenv(name, value)

    def next_answer(answers, prompt):
        if not answers:
            pytest.fail(f"Unexpected notebook prompt: {prompt}")
        prefix, answer = answers.pop(0)
        assert prompt.startswith(prefix)
        return answer

    monkeypatch.setattr("builtins.input", lambda prompt: next_answer(settings, prompt))
    monkeypatch.setattr("getpass.getpass", lambda prompt: next_answer(keys, prompt))

    cells = {
        cell["id"]: "".join(cell["source"])
        for cell in json.loads(notebook_path.read_text())["cells"]
        if cell["cell_type"] == "code"
    }
    scope = {}

    def run_cell(cell_id):
        program = compile(cells[cell_id], cell_id, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        if asyncio.iscoroutine(result := eval(program, scope)):
            asyncio.run(result)

    for cell_id in cells:
        run_cell(cell_id)

    assert not settings
    assert not keys
    assert local_embedding_starts == ([root] if setup_mode == "self-hosted" else [])
    for name in expected_embedding_environment:
        assert os.getenv(name) == configured_environment.get(name)
    output = capsys.readouterr().out
    if state == "access_denied":
        assert "Check your Hugging Face token" in output
        assert questions == opened_traces == clients_closed == []
        assert scope["outlays_by_year"] == {}
        return

    assert len(questions) == 1
    assert questions[0].startswith("Between FY1990 and FY1994 inclusive")
    assert clients_closed == [True]
    assert opened_traces == [scope["trace_path"]]
    assert "## Agent call tree" in [output for output in displayed if isinstance(output, str)]
    for secret in (reasoning_key, embedding_key, ngc_key):
        assert secret not in output

    if state == "agent_error":
        assert "[credential removed]" in output
        assert scope["outlays_by_year"] == {}
        return

    assert "Agent answer: Example answer" in output
    assert "Kept the revised Treasury figure" in output
    assert scope["outlays_by_year"] == {1990: 199_001, 1991: 199_101, 1992: 199_201, 1993: 199_301, 1994: 199_400}
    assert "$99.80 million per fiscal year" in output

    scope["hits"] = [{"document": "old"}]
    run_cell("official-trial")
    assert scope["hits"] == [] and scope["outlays_by_year"] == {}
    run_cell("inspect-trace")
    assert len(opened_traces) == 2
    assert opened_traces[1] == scope["trace_path"] != opened_traces[0]
    assert "This run recorded no compaction summary." in capsys.readouterr().out

    if setup_mode == "configured":
        monkeypatch.delenv("LLM_CLIENT_TYPE")
        settings.append(("Reasoning API type", "completion"))
        run_cell("configuration")
        assert scope["LLM_CLIENT_TYPE"] == "completion"
