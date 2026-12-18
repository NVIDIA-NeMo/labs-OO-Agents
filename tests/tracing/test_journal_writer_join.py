# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A replacement journal must contain the blocks its completion record references."""

import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider

import nooa.tracing as tracing
from nooa.tracing import exporters
from nooa.tracing._context_sideband import JournalPayload, set_journal_payload


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_completion_replays_input_blocks_to_each_current_journal(tmp_path, replace, fails):
    provider = TracerProvider(shutdown_on_exit=False)
    old = exporters.journal_file(tmp_path / "old")
    tracing._add_exporters(provider, [old])
    tracing.set_session("input-replay")
    text = "input content created before replacement"
    digest = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    payload = JournalPayload(
        skeleton=[{"role": "user", "parts": [{"block_hash": digest}]}],
        blocks={digest: text},
    )
    callback = old._callback
    kwargs = {"litellm_call_id": "replay-call", "model": "local-test"}
    set_journal_payload(payload)
    callback.log_pre_api_call("local-test", [{"role": "user", "content": text}], kwargs)
    target = old
    try:
        if replace:
            target = exporters.journal_file(tmp_path / "replacement")
            tracing._replace_exporters(provider, [target])
        now = datetime(2026, 1, 1, tzinfo=UTC)
        if fails:
            callback.log_failure_event(kwargs, RuntimeError("failed local response"), now, now)
        else:
            response = SimpleNamespace(
                choices=[SimpleNamespace(message={"role": "assistant", "content": "answer"})],
                usage=None,
            )
            callback.log_success_event(kwargs, response, now, now)
        path = target.trace_dir / "input-replay.nooa.jsonl"
        records = [json.loads(line)["nooaJournal"] for line in path.read_text().splitlines()]
        blocks = [
            block for record in records if record["type"] == "blocks" for block in record["blocks"]
        ]
        matching = [block for block in blocks if block["hash"] == digest]
        assert matching == [{"hash": digest, "content": text}]
        calls = [record["call"] for record in records if record["type"] == "call"]
        assert len(calls) == 1 and calls[0]["input_skeleton"] == payload.skeleton
        assert "replay-call" not in callback._call_inputs
        assert "replay-call" not in callback._call_input_blocks
    finally:
        provider.shutdown()
