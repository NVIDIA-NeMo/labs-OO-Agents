# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TEMPORARY bridge: an old ``nooa.unifiedllm`` client behind the ``nooa.llm.LLM`` call path.

TODO(remove-unifiedllm): remove this module together with ``nooa.unifiedllm``. The hosts
in this repository (Atom, the CLI, the bench runner) load ``nooa.llm`` LLMs,
but an agent may still be given an old client (``UnifiedLLM``,
``FakeLLMClient`` or any object with the old
``acall(messages, tools=, output_model=, **kwargs)``): the deprecated
nooa-acp host, the bench gym policy client, user code and examples that call
``get_llm_client``, and tests that use ``FakeLLMClient``.
The runtime calls every model through ``LLM.acall(LLMRequest)``; this module
wraps such a client so it takes that path too:

- the turns go back into the old message list (system/user/tool dictionaries,
  stored turns as the old ``LLMResponse`` events, the old ``CacheBoundary``);
- no history rule and no retries here: the old client still projects history
  and retries itself, as before;
- the old client's exceptions pass through unchanged, except a context-window
  error, which becomes ``ContextExceeded`` so the runtime's overflow
  recovery sees one type;
- the old client's response event is kept (``stored_turn``), so the stored
  turn is the object the client returned, as before, unless middleware
  replaced the response;
- ``old_messages`` also gives the OpenAI-shaped trace view of a request that
  middleware changed, and ``new_tool`` converts an old ``Tool`` that a caller
  still passes;
- the old client's own errors and metrics hook are found here (``loaded_legacy``
  and the helpers below it), only once the old stack is imported, so the
  runtime itself never imports ``nooa.unifiedllm``.
"""

from __future__ import annotations

import sys
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from nooa.llm.capabilities import Capabilities, MediaSupport
from nooa.llm.errors import ContextExceeded
from nooa.llm.llm import LLM, RetrySettings
from nooa.llm.types import (
    CacheBoundary,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Tool,
    ToolResult,
)

__all__ = [
    "is_admission_queue_full",
    "is_legacy_client",
    "is_legacy_error",
    "legacy_incomplete",
    "legacy_llm",
    "legacy_terminal_errors",
    "loaded_legacy",
    "new_tool",
    "old_messages",
    "prebuilt_messages",
    "stored_turn",
]

# Everything, so the LLM class would mask nothing; the old client decides.
_ANY_MEDIA = MediaSupport(inline=True, url=True)
_CAPABILITIES: dict[str, Any] = {
    "tools": True,
    "media_input": {
        "image/*": _ANY_MEDIA,
        "application/pdf": _ANY_MEDIA,
        "audio/*": _ANY_MEDIA,
        "video/*": _ANY_MEDIA,
    },
}
_NO_RETRIES = RetrySettings(max_retries=0, rate_limit_extra_retries=0)
_bridges: weakref.WeakKeyDictionary[Any, _LegacyClientLLM] = weakref.WeakKeyDictionary()
# Clients that can't be weakly referenced: by id, the bridge keeping the client alive.
_bridges_by_id: dict[int, _LegacyClientLLM] = {}

# The request the runtime built for the current call and the old formatter's
# message list for it (see ``prebuilt_messages``).
_prebuilt_var: ContextVar[tuple[LLMRequest, list[Any]] | None] = ContextVar(
    "nooa_legacy_prebuilt_messages", default=None
)


@contextmanager
def prebuilt_messages(request: LLMRequest, messages: list[Any]) -> Iterator[None]:
    """While the runtime sends ``request``, the old client receives ``messages`` for it.

    ``messages`` is the old message list, stored turns included, so the old
    client receives exactly what it received before, including the stored
    response objects themselves. A request that middleware built inside this
    call by appending turns to this one (a summary fork sharing the cached
    prefix) gets the same list plus the converted new turns; any other
    request is converted with ``old_messages``.
    """
    token = _prebuilt_var.set((request, messages))
    try:
        yield
    finally:
        _prebuilt_var.reset(token)


def _messages_for(request: LLMRequest) -> list[Any]:
    """The old message list for ``request`` (see ``prebuilt_messages``)."""
    entry = _prebuilt_var.get()
    if entry is None:
        return old_messages(request.turns)
    built, messages = entry
    if request is built:
        return messages
    turns = request.turns
    prefix = built.turns
    if (
        prefix
        and len(prefix) < len(turns)
        and all(a is b for a, b in zip(prefix, turns, strict=False))
    ):
        return [*messages, *old_messages(turns[len(prefix) :])]
    return old_messages(turns)


def is_legacy_client(client: Any) -> bool:
    """Whether ``client`` is an old-style client (``acall``) rather than an ``LLM``."""
    return not isinstance(client, LLM) and callable(getattr(client, "acall", None))


def legacy_llm(client: Any) -> LLM:
    """``client`` itself when it is an ``LLM``, else the bridge around the old client (cached)."""
    if not is_legacy_client(client):
        return client
    try:
        bridge = _bridges.get(client)
    except TypeError:  # not weak-referenceable: the bridge keeps the client (and its id)
        bridge = _bridges_by_id.get(id(client))
        if bridge is None or bridge.legacy_client is not client:
            bridge = _bridges_by_id[id(client)] = _LegacyClientLLM(client)
        return bridge
    if bridge is None:
        bridge = _LegacyClientLLM(client)
        _bridges[client] = bridge
    return bridge


def stored_turn(response: LLMResponse) -> Any | None:
    """The old client's own response event, if ``response`` is the bridge's own reply.

    Only the exact object the bridge returned qualifies: a response that
    middleware replaced (even a copy keeping ``raw_response``) is stored from
    its own fields, so the edit is kept.
    """
    from nooa.llm_types import LLMResponse as StoredTurn

    raw = response.raw_response
    if (
        isinstance(raw, _OldEvent)
        and raw.response is response
        and isinstance(raw.event, StoredTurn)
    ):
        return raw.event
    return None


def legacy_incomplete(response: LLMResponse | None) -> bool:
    """Whether ``response`` is an old client's reply that was cut off or refused.

    A ``nooa.llm`` adapter raises ``OutputLimit`` or ``Refused`` for these; an
    old client returns them with ``finish_reason`` ``length`` or ``error``.
    """
    event = stored_turn(response) if response is not None else None
    return getattr(event, "finish_reason", None) in {"length", "error"}


class _OldEvent:
    """Carries the old client's event through ``LLMResponse.raw_response``.

    ``response`` is the bridged response it was made for (see ``stored_turn``).
    """

    def __init__(self, event: Any) -> None:
        self.event = event
        self.response: LLMResponse | None = None


class _LegacyAdapter:
    """Adapter-shaped wrapper of an old client (see the module docstring)."""

    # The old client applies its own reply ceiling; the bridge sends none.
    max_output_tokens: int | None = None

    def __init__(self, client: Any) -> None:
        self.client = client

    @property
    def capabilities(self) -> Capabilities:
        window = getattr(self.client, "context_window", None)
        if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
            window = None
        return Capabilities(**_CAPABILITIES, context_window=window)

    async def asend(self, request: LLMRequest) -> LLMResponse:
        kwargs: dict[str, Any] = {}
        if request.tools:
            kwargs["tool_choice"] = "none" if request.tool_use == "must_not" else "auto"
        messages = _messages_for(request)
        try:
            event = await self.client.acall(
                messages,
                tools=[_old_tool(tool) for tool in request.tools] or None,
                output_model=request.output_type,
                **kwargs,
            )
        except Exception as exc:
            if _is_context_window_error(exc):
                raise ContextExceeded(str(exc)) from exc
            raise
        return _response(event)

    def send(self, request: LLMRequest) -> LLMResponse:
        raise NotImplementedError("the bridge to an old client is async only")


class _LegacyClientLLM(LLM):
    """An ``LLM`` around an old client: no history rule, no retries, exceptions unchanged.

    The old client reports its token usage itself (its metrics callback), so
    the runtime doesn't count it again (``counts_own_usage``).
    """

    counts_own_usage = True

    def __init__(self, client: Any) -> None:
        super().__init__(
            _LegacyAdapter(client), model=getattr(client, "model", "") or "", retry=_NO_RETRIES
        )
        self.legacy_client = client

    @property
    def model(self) -> str:
        return getattr(self.legacy_client, "model", "") or ""

    @property
    def reasoning_level(self) -> Any:
        return getattr(self.legacy_client, "reasoning_level", None)

    def get_context_limits(self, overrides: Any = None, *, fallback_reserve: int = 0) -> Any:
        from nooa.unifiedllm.limits import context_limits_for

        return context_limits_for(self.legacy_client, overrides, fallback_reserve=fallback_reserve)

    async def acall(self, request: LLMRequest) -> LLMResponse:
        return await self._adapter.asend(request)


def old_messages(turns: tuple[Any, ...]) -> list[Any]:
    """The old client's message list for ``turns``."""
    from nooa.llm_types import CacheBoundary as OldBoundary
    from nooa.llm_types import LLMResponse as StoredTurn
    from nooa.runtime.media_capture import media_to_content_block

    out: list[Any] = []
    for turn in turns:
        if isinstance(turn, Instructions):
            out.append({"role": "system", "content": turn.text})
        elif isinstance(turn, CacheBoundary):
            out.append(OldBoundary())
        elif isinstance(turn, Output):
            # A stored turn, as the old client received it: it projects it itself.
            out.append(StoredTurn(parts=turn.parts, replay_scope=turn.replay_scope))
        elif isinstance(turn, Input):
            pending: list[Any] = []
            # A tool message carries text only (OpenAI chat), so the media of
            # the tool results follow them in one user message.
            tool_media: list[Any] = []
            for part in turn.parts:
                if isinstance(part, ToolResult):
                    if pending:
                        out.append(_user_message(pending, media_to_content_block))
                        pending = []
                    content = part.content
                    if not isinstance(content, str):
                        tool_media.extend(c for c in content if not isinstance(c, str))
                        content = "".join(c for c in content if isinstance(c, str))
                    out.append(
                        {"role": "tool", "tool_call_id": part.tool_call_id, "content": content}
                    )
                else:
                    if tool_media:
                        out.append(_user_message(tool_media, media_to_content_block))
                        tool_media = []
                    pending.append(part)
            if tool_media:
                out.append(_user_message(tool_media, media_to_content_block))
            if pending:
                out.append(_user_message(pending, media_to_content_block))
    return out


def _user_message(parts: list[Any], to_block: Any) -> dict[str, Any]:
    texts = [p for p in parts if isinstance(p, str)]
    media = [p for p in parts if not isinstance(p, str)]
    if not media:
        return {"role": "user", "content": "".join(texts)}
    content: list[dict[str, Any]] = [{"type": "text", "text": "".join(texts)}] if texts else []
    content.extend(to_block(item) for item in media)
    return {"role": "user", "content": content}


def new_tool(tool: Any) -> Tool:
    """``tool`` as a ``nooa.llm.Tool``; an old ``nooa.unifiedllm.Tool`` is converted."""
    if isinstance(tool, Tool):
        return tool
    return Tool.from_callable(
        tool.callable,
        name=tool.name,
        description=tool.description,
        parameters_model=tool.parameters_model,
    )


def _unused_callable(**_: Any) -> str:  # the runtime executes tools itself
    return ""


def _old_tool(tool: Any) -> Any:
    from nooa.unifiedllm import Tool as OldTool

    return OldTool(
        name=tool.name,
        description=tool.description,
        callable=_unused_callable,
        parameters_model=tool.parameters_model,
    )


def _response(event: Any) -> LLMResponse:
    """A ``nooa.llm.LLMResponse`` for the old client's event, keeping the event."""
    from nooa.llm_types import lenient_tool_call

    parts = tuple(
        lenient_tool_call(p) if getattr(p, "kind", None) == "tool_call" else p
        for p in getattr(event, "parts", ())
    )
    output = Output.model_construct(
        kind="output", parts=parts, replay_scope=getattr(event, "replay_scope", None)
    )
    usage = None
    old = getattr(event, "usage", None)
    if old is not None:
        usage = LLMUsage(
            **{
                key: max(0, getattr(old, key, 0) or 0)
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "cached_input_tokens",
                    "cache_write_input_tokens",
                    "reasoning_tokens",
                )
            },
            cost_usd=_cost(getattr(old, "cost_usd", None)),
        )
    carrier = _OldEvent(event)
    response = LLMResponse.model_construct(
        output=output,
        parsed=getattr(event, "parsed", None),
        raw_response=carrier,
        usage=usage,
        model_name=getattr(event, "model_name", "") or "",
    )
    carrier.response = response
    return response


def _cost(value: Any) -> float | None:
    """The old usage's cost in USD; ``None`` when it is unknown."""
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def _is_context_window_error(exc: BaseException) -> bool:
    """The old runtime's recognition of a context-window error (litellm and message text)."""
    try:
        from litellm.exceptions import ContextWindowExceededError
    except Exception:  # pragma: no cover - litellm is optional at import time
        ContextWindowExceededError = None  # type: ignore[assignment]

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if ContextWindowExceededError is not None and isinstance(cur, ContextWindowExceededError):
            return True
        name = type(cur).__name__.lower()
        msg = str(cur).lower()
        if (
            "contextwindowexceeded" in name
            or "context length" in msg
            or "context_length_exceeded" in msg
            or "context window" in msg
            or "prompt is too long" in msg
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


# --- Old-stack names the runtime still recognizes (TODO(remove-unifiedllm)) ---
#
# An old client can still raise its own errors (reasoning replay, admission) and
# report metrics through its own context variable. The runtime looks these up
# here, and only in a module that is already imported: when nothing imported
# ``nooa.unifiedllm`` no old client exists, so none of its errors can occur and
# the runtime need not load the old stack (and LiteLLM) to check for them.


def loaded_legacy(module: str, name: str, default: Any = None) -> Any:
    """``name`` of the old-stack ``module`` if that module is already imported, else ``default``."""
    loaded = sys.modules.get(module)
    return getattr(loaded, name, default) if loaded is not None else default


def legacy_terminal_errors() -> tuple[type[BaseException], ...]:
    """The old client's errors a strategy does not retry (reasoning replay, admission)."""
    return loaded_legacy("nooa.unifiedllm.errors", "TERMINAL_LLM_ERRORS", ())


def is_legacy_error(exc: BaseException, module: str, name: str) -> bool:
    """True if ``exc`` is the old stack's ``module.name`` exception (only if it is loaded)."""
    cls = loaded_legacy(module, name)
    return isinstance(cls, type) and isinstance(exc, cls)


def is_admission_queue_full(exc: BaseException | None) -> bool:
    """True if ``exc`` is the old admission queue's ``AdmissionQueueFullError``."""
    return exc is not None and is_legacy_error(
        exc, "nooa.unifiedllm.admission", "AdmissionQueueFullError"
    )
