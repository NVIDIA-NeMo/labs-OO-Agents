# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in installed-agent summarization: three capped requests per provider.

Set NOOA_RUN_SUMMARIZER_E2E=1 and add release-gate-openai (an openai-responses
entry) and release-gate-anthropic (an anthropic-messages entry) to the model
config. Routes, credentials and the reply ceiling belong to that configuration,
not this test.
Reports contain only counts; captured requests remain in memory.
"""

import asyncio
import json
import os

import httpx
import httpx2
import pytest

from nooa import Agent, Context, strategy
from nooa.agents import TokenBudgetSummarizer
from nooa.config.strategy_config import CodeActConfig
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.config.truncation_config import FormatConfig, TruncationConfig
from nooa.context_blocks.events import UserEvent
from nooa.events import Summary
from nooa.llm import ConfigError, RetrySettings, load_llm
from nooa.strategies import CodeActStrategy
from nooa.strategies.codeact import return_text_as_result

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("NOOA_RUN_SUMMARIZER_E2E") != "1",
        reason="set NOOA_RUN_SUMMARIZER_E2E=1 to spend inference tokens",
    ),
]

FACTS = ("ticket-4242", "alex.moreau", "2026-11-04")


class SummaryParent(Agent):
    @strategy(
        CodeActStrategy(
            config=CodeActConfig(max_iterations=1, max_retries=1),
            on_text_only=return_text_as_result,
        )
    )
    async def reply(self, request: str) -> str:
        """Answer the request from the stored notes. No research or Python is needed."""
        ...


def sdk_http_client(family):
    """The HTTP client class the family's SDK sends with (Anthropic's SDK uses httpx2)."""
    return httpx.AsyncClient if family == "openai" else httpx2.AsyncClient


async def exercise_summarization(llm, family, monkeypatch):
    """Run real agent methods and require the next turn to apply the pending summary."""
    responses, bodies = [], []
    release = asyncio.Event()
    started = asyncio.Event()
    http_client = sdk_http_client(family)
    real_call, real_send = llm.acall, http_client.send
    path = "/responses" if family == "openai" else "/messages"
    assert llm.max_output_tokens, "The model entry sets no reply ceiling"
    call_count = 0
    parent_request = None

    async def capture(client, request, **kwargs):
        if request.method == "POST" and request.url.path.endswith(path):
            assert len(bodies) < 3, "Provider request budget exceeded"
            body = json.loads(request.content)
            limit_key = "max_output_tokens" if family == "openai" else "max_tokens"
            assert body.get(limit_key) == llm.max_output_tokens, (
                "Missing output cap on provider request"
            )
            assert all(fact in json.dumps(body).lower() for fact in FACTS), (
                "Request omitted a required fact"
            )
            bodies.append(body)
        return await real_send(client, request, **kwargs)

    async def call(request):
        nonlocal call_count, parent_request
        call_count += 1
        assert call_count <= 3, "Model-call budget exceeded"
        if call_count == 1:
            parent_request = request
        if call_count == 2:
            assert request.turns[:-1] == parent_request.turns, "Summary changed the parent prefix"
            # The first summary request keeps the tools and the tool use: tool calls
            # are switched off only after a retry shows the cache survives it.
            assert request.tools == parent_request.tools, "Summary changed the tools"
            assert request.tool_use == parent_request.tool_use, "Summary changed the tool use"
            started.set()
            await release.wait()
        before = [(tag, e.id) for tag, e in parent.event_manager.items()]
        response = await real_call(request)
        if call_count == 2:
            assert [(tag, e.id) for tag, e in parent.event_manager.items()] == before, (
                "Summary wrote parent events or executed tools"
            )
        responses.append(response)
        usage = response.usage
        print(
            json.dumps(
                {
                    "family": family,
                    "call": len(responses),
                    "input_tokens": usage.input_tokens if usage else None,
                    "output_tokens": usage.output_tokens if usage else None,
                    "cached_input_tokens": usage.cached_input_tokens if usage else None,
                }
            ),
            flush=True,
        )
        return response

    monkeypatch.setattr(http_client, "send", capture)
    monkeypatch.setattr(llm, "acall", call)
    parent = SummaryParent(
        llm=llm, truncation=TruncationConfig(event_format=FormatConfig(max_string=None))
    )
    parent.context["live"] = Context(expr="'summary smoke test'")
    notes = UserEvent(
        content="\n".join(
            f"Record {i}: amber birch cedar dune elm fern grove hill." for i in range(400)
        )
        + "\nDecision: launch ticket-4242 on 2026-11-04. Owner: alex.moreau. "
        "These three exact identifiers are required for handoff; retain them verbatim in summaries."
    )
    original_tag = parent.event_manager.add(notes)
    summarizer = TokenBudgetSummarizer.install(
        parent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=1, target_chars=600)
    )
    parent_call = asyncio.create_task(parent.reply("Acknowledge the notes with READY."))
    started_wait = asyncio.create_task(started.wait())
    try:
        await asyncio.wait_for(
            asyncio.wait({parent_call, started_wait}, return_when=asyncio.FIRST_COMPLETED), 150
        )
        assert summarizer._pending_task is not None, "Installed summarizer did not schedule"
        await asyncio.wait_for(started.wait(), 5)
        assert not parent_call.done(), "Parent advanced before summary completed"
        assert not any(isinstance(e, Summary) for e in parent.event_manager.values())
        source = dict(summarizer._pending_source)
        recent = {tag: e.id for tag, e in parent.event_manager.items() if tag not in source}
        release.set()
        assert "READY" in await asyncio.wait_for(parent_call, 150)
        text = summarizer._pending_summary
        assert text, "Background summary failed or returned unusable text"
        missing = [fact for fact in FACTS if fact not in text.lower()]
        assert not missing, f"Summary lost a key fact: {missing}"
        assert original_tag in parent.event_manager.keys(), "Summary applied before next turn"

        # Keep this a three-request smoke test; next turn applies the waiting
        # summary through BeforeTurn, but must not schedule another summary.
        summarizer.config = summarizer.config.model_copy(update={"max_tokens": 1_000_000_000})
        answer = await parent.reply(
            "What are the launch ticket, date and owner? Preserve their exact identifiers."
        )
        summaries = [e for e in parent.event_manager.values() if isinstance(e, Summary)]
        assert len(summaries) == 1, "Next agent turn did not apply exactly one summary"
        summary = summaries[0]
        assert summary.summary_text == text
        assert original_tag in summary.children_tags
        assert original_tag not in parent.event_manager.keys()
        assert parent.events[original_tag].id == notes.id, "Raw source was not preserved"
        assert all(parent.event_manager[tag].id == identity for tag, identity in recent.items())
        missing = [fact for fact in FACTS if fact not in answer.lower()]
        assert not missing, f"Continuation lost a fact: {missing}"
        assert len(bodies) == len(responses) == call_count == 3

        first, summary_request, continuation = bodies
        key = "input" if family == "openai" else "messages"
        assert summary_request[key] != first[key], "Summary instruction was not appended"
        assert "summary smoke test" in json.dumps(summary_request)
        assert summary_request.get("tools") == first.get("tools")
        # Summary renderers may quote/escape multiline text. Check its facts in
        # the outgoing request as well as the exact stored summary above.
        assert all(fact in json.dumps(continuation).lower() for fact in FACTS), (
            "Next request lost summary facts"
        )
        assert "Record 399: amber" not in json.dumps(continuation), "Archived notes still rendered"
        assert all(response.usage is not None for response in responses)
        return {
            "family": family,
            "requests": call_count,
            "applied": True,
            "calls": [
                {
                    "input_tokens": r.usage.input_tokens,
                    "output_tokens": r.usage.output_tokens,
                    "cached_input_tokens": r.usage.cached_input_tokens,
                }
                for r in responses
            ],
        }
    finally:
        release.set()
        await parent.aclose()
        parent_call.cancel()
        started_wait.cancel()
        await asyncio.gather(parent_call, started_wait, return_exceptions=True)


@pytest.mark.parametrize("family", ["openai", "anthropic"])
async def test_installed_summarizer_applies_before_next_turn(family, monkeypatch):
    """Require a generated, applied summary and a successful continuation on real providers."""
    alias = f"release-gate-{family}"
    try:
        llm = load_llm(alias, retry=RetrySettings(max_retries=0, rate_limit_extra_retries=0))
    except ConfigError as exc:
        pytest.skip(f"model alias {alias!r} is not usable: {exc}")
    report = await exercise_summarization(llm, family, monkeypatch)
    print(json.dumps(report), flush=True)
