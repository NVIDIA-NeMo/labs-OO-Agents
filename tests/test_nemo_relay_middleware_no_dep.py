# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Codec and optional dependency checks for the typed LLM boundary."""

import sys
from unittest.mock import MagicMock

import pytest

import nooa.nemo_relay_middleware as nm
from nooa.llm import LLMResponse, LLMUsage, Output, Reasoning, Text


def test_complete_response_roundtrip_keeps_opaque_parts_and_live_values():
    from nooa._relay_codec import LocalValues, decode_response, encode_response

    raw = object()
    response = LLMResponse(
        output=Output(
            parts=(
                Reasoning(text="reasoning", native={"encrypted_content": "opaque"}),
                Text(text="answer"),
            ),
            replay_scope="provider-model",
        ),
        raw_response=raw,
        parsed={"value": 42},
        model_name="test-model",
        usage=LLMUsage(input_tokens=12, output_tokens=3),
    )
    with LocalValues() as values:
        payload = encode_response(response, values)
        assert payload["output"]["parts"][0]["native"] == {"encrypted_content": "opaque"}
        restored = decode_response(payload, values)
        assert restored.output == response.output
        assert restored.raw_response is raw
        assert restored.parsed is response.parsed
        assert restored.usage == response.usage


@pytest.fixture()
def _no_nemo_relay(monkeypatch):
    """Simulate nemo_relay not being installed."""
    monkeypatch.setitem(sys.modules, "nemo_relay", None)


class TestImportErrorWhenMissing:
    """Verify ImportError is raised when nemo_relay is not available."""

    @pytest.mark.usefixtures("_no_nemo_relay")
    def test_install_nemo_relay_raises_import_error(self):
        """install_nemo_relay() raises ImportError when nemo_relay is not installed."""
        from nooa.runtime.event_manager import EventManager

        em = EventManager()
        with pytest.raises(ImportError, match="nemo_relay is required"):
            nm.install_nemo_relay(em)

    @pytest.mark.usefixtures("_no_nemo_relay")
    @pytest.mark.asyncio
    async def test_nemo_relay_scope_raises_import_error(self):
        """nemo_relay_scope() raises ImportError when nemo_relay is not installed."""
        agent = MagicMock()
        agent.event_manager = MagicMock()
        with pytest.raises(ImportError, match="nemo_relay is required"):
            async with nm.nemo_relay_scope(agent, "test-scope"):
                pass
