# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ResponsesClient keeps an explicit tool_choice and defaults to "auto"."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from nooa.unifiedllm import ResponsesClient, create_tool_from_callable


def do_thing() -> str:
    """Do a thing."""
    return "done"


def _response():
    return SimpleNamespace(
        output=[
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hi"}],
            }
        ],
        usage=None,
        status="completed",
        incomplete_details=None,
    )


TOOLS = [create_tool_from_callable(do_thing)]
MESSAGES = [{"role": "user", "content": "Hi"}]


@pytest.mark.parametrize(("given", "sent"), [(None, "auto"), ("none", "none")])
def test_sync_tool_choice(given, sent):
    kwargs = {} if given is None else {"tool_choice": given}
    with patch("litellm.responses", return_value=_response()) as call:
        ResponsesClient(model="test-model").call(MESSAGES, tools=TOOLS, **kwargs)
    assert call.call_args.kwargs["tool_choice"] == sent


@pytest.mark.asyncio
@pytest.mark.parametrize(("given", "sent"), [(None, "auto"), ("none", "none")])
async def test_async_tool_choice(given, sent):
    kwargs = {} if given is None else {"tool_choice": given}
    with patch("litellm.aresponses", new_callable=AsyncMock, return_value=_response()) as call:
        await ResponsesClient(model="test-model").acall(MESSAGES, tools=TOOLS, **kwargs)
    assert call.call_args.kwargs["tool_choice"] == sent
