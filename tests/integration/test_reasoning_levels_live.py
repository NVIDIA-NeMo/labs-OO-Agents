# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in model config acceptance probes, capped at 256 output tokens per alias.

NOOA_RUN_REASONING_LEVELS_LIVE=1 NOOA_REASONING_TEST_MODELS=alias1,alias2 uv run \
    pytest -m integration -s tests/integration/test_reasoning_levels_live.py

Each alias is loaded from the model config with ``reasoning_level="low"`` and
must send its ``low`` level on the wire: the entry's ``reasoning_settings.low``
when it has one, else the adapter's reasoning field.
"""

import json
import os

import httpx
import httpx2
import pytest

from nooa.llm import ConfigError, Input, LLMRequest, RetrySettings, load_llm
from nooa.llm.loader import read_llm_config

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("NOOA_RUN_REASONING_LEVELS_LIVE") != "1", reason="opt-in paid provider test"
    ),
]
ALIASES = [
    alias.strip()
    for alias in os.getenv("NOOA_REASONING_TEST_MODELS", "").split(",")
    if alias.strip()
]
# Where each adapter sends its reasoning field.
REASONING_FIELD = {
    "openai-chat": ("reasoning_effort",),
    "litellm-chat": ("reasoning_effort",),
    "openai-responses": ("reasoning", "effort"),
    "litellm-responses": ("reasoning", "effort"),
    "anthropic-messages": ("output_config", "effort"),
}


def _wire_value(body, path):
    for key in path:
        if not isinstance(body, dict):
            return None
        body = body.get(key)
    return body


def _expected_fields(entry):
    """The wire fields (path, value) that say the ``low`` level was sent."""
    settings = (entry.get("reasoning_settings") or {}).get("low")
    if settings is None:
        return [(REASONING_FIELD[entry["adapter"]], "low")]
    fields = []
    for key, value in settings.items():
        if key == "extra_body":  # sent as top-level request fields
            fields.extend(((sub,), sub_value) for sub, sub_value in value.items())
        else:
            fields.append(((key,), value))
    return fields


@pytest.mark.parametrize("alias", ALIASES)
async def test_low_effort_on_configured_route(alias, monkeypatch):
    from nooa.secrets import load_secrets_into_env

    load_secrets_into_env()
    entry = read_llm_config().get(alias)
    if not entry:
        pytest.skip(f"Model alias {alias!r} is not configured")
    try:
        llm = load_llm(
            alias,
            reasoning_level="low",
            max_output_tokens=256,
            retry=RetrySettings(max_retries=0, rate_limit_extra_retries=0),
        )
    except ConfigError as exc:
        pytest.skip(f"Model alias {alias!r} is not usable: {exc}")
    expected = _expected_fields(entry)
    sent = []
    for package in (httpx, httpx2):  # the Anthropic SDK sends with httpx2
        original_send = package.AsyncClient.send

        async def send(client, request, *args, _original=original_send, **kwargs):
            if request.method == "POST":
                body = json.loads(request.content)
                sent.append([_wire_value(body, path) for path, _ in expected])
            return await _original(client, request, *args, **kwargs)

        monkeypatch.setattr(package.AsyncClient, "send", send)
    response = await llm.acall(
        LLMRequest(turns=(Input(parts=("Compute 17 times 19. Reply with only the number.",)),))
    )
    # Exactly one attempt, with the declared wire fields.
    assert sent == [[value for _, value in expected]]
    assert response.usage is not None and response.usage.input_tokens > 0
    print(
        json.dumps(
            {
                "model": alias,
                "level": "low",
                "usage": response.usage.model_dump(),
            }
        )
    )
