# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tracing works in an install without LiteLLM, the optional extra nooa[litellm]."""

from __future__ import annotations

import subprocess
import sys
import textwrap


def test_tracing_and_the_message_journal_work_without_litellm(tmp_path):
    """Without LiteLLM, enable_tracing skips the LiteLLM instrumentation, the journal exporters
    install their callbacks, and journal_llm_call writes the call to the file journal."""
    script = textwrap.dedent(
        """
        import importlib.abc, json, pathlib, sys

        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "litellm" or name.startswith("litellm."):
                    raise ModuleNotFoundError("No module named 'litellm'", name="litellm")
                return None

        sys.meta_path.insert(0, Block())
        from nooa.tracing import enable_tracing, exporters, journal_llm_call
        from nooa.tracing._litellm_journal import _CALLBACKS_WITHOUT_LITELLM

        trace_dir = pathlib.Path(sys.argv[1])
        journal_file = exporters.journal_file(trace_dir)
        live = exporters.journal("http://127.0.0.1:9")
        enable_tracing([journal_file])
        journal_llm_call(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            session_id="s1",
            use_rendered_context=False,
        )
        records = [json.loads(line) for line in (trace_dir / "s1.nooa.jsonl").read_text().splitlines()]
        assert any(r.get("nooaJournal", {}).get("type") == "call" for r in records), records
        live.shutdown()
        journal_file.shutdown()
        assert _CALLBACKS_WITHOUT_LITELLM == []
        assert "litellm" not in sys.modules
        print("ok")
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().endswith("ok")
