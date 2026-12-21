# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider-anchored input estimates, independent of model dispatch and policy."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol


class _CallInput(Protocol):
    """The request portion of LLMCallContext; no concrete client dependency."""

    @property
    def messages(self) -> Sequence[Any]: ...

    @property
    def params(self) -> Mapping[str, Any]: ...

    @property
    def client(self) -> Any: ...

    @property
    def token_anchor_valid(self) -> bool: ...


@dataclass(frozen=True)
class TokenMeasurement:
    """Estimated input size and the provider measurement supporting it.

    ``tokens`` includes ``anchor_tokens`` plus ``estimated_tokens``. Even an
    anchored result is an estimate: the provider measured an earlier input,
    not this candidate. Cached input is already included in the anchor.
    """

    tokens: int
    source: Literal["estimate", "anchored_estimate"]
    anchor_tokens: int = 0
    anchor_response_id: str | None = None

    @property
    def estimated_tokens(self) -> int:
        """Locally estimated part of the total, excluding provider-measured input."""
        return self.tokens - self.anchor_tokens


def count_context_tokens(context: _CallInput, *, media_tokens: int = 1200) -> TokenMeasurement:
    """Estimate the input of an assembled ``LLMCallContext`` without sending it.

    Use the latest non-error response with positive input usage as an anchor
    when its model matches the candidate and ``context.token_anchor_valid``
    is true. Estimate the suffix INCLUDING that response: its output was not
    part of its measured input. Otherwise estimate the whole input, including
    instructions, tool definitions and structured-output schemas.

    The caller must set ``token_anchor_valid=False`` after compaction,
    eviction, edits to measured input, or changes to tools, instructions,
    output schema or provider route. This flag is an explicit assertion by
    the caller, not an automatic edit detector. Rebuilding messages does not
    by itself make an old anchor valid. Missing or unknown model identity
    also prevents anchoring. ``response`` on the call context is ignored.

    The heuristic is one token per four characters, rounded up. Every media
    attachment costs ``media_tokens`` (default 1200), independent of encoded
    size; this is a rough allowance, not a provider-specific media count.
    No files or URLs are opened. Unknown payload objects raise ``TypeError``
    rather than silently counting their repr or dropping content.

    Client ``config`` supplies input defaults; ``params`` overrides them.
    Python tools are read through their public ``get_parameter_schema()``
    method and Pydantic output classes through ``model_json_schema()``.
    No tokenizer, calibration, request dispatch, output reserve, budget check,
    context assembly or history mutation is performed.
    """
    from nooa.llm_types import LLMResponse

    if not isinstance(media_tokens, int) or isinstance(media_tokens, bool) or media_tokens < 0:
        raise ValueError("media_tokens must be a non-negative integer")

    defaults = getattr(context.client, "config", {}) or {}
    params = {**defaults, **context.params}
    model = params.get("model", getattr(context.client, "model", None))
    messages = context.messages
    if context.token_anchor_valid and isinstance(model, str) and model:
        for index in range(len(messages) - 1, -1, -1):
            response = messages[index]
            if (
                not isinstance(response, LLMResponse)
                or response.finish_reason == "error"
                or response.usage is None
                or response.usage.input_tokens <= 0
            ):
                continue
            # Do not search past a newer measurement from another model.
            if response.model_name != model:
                break
            estimated = _estimate(messages[index:], media_tokens)
            actual = response.usage.input_tokens
            return TokenMeasurement(
                tokens=actual + estimated,
                source="anchored_estimate",
                anchor_tokens=actual,
                anchor_response_id=response.id,
            )

    # Only input-bearing options are counted. Credentials, sampling settings,
    # reply caps and runtime metadata are neither tokenized nor retained.
    payload = {
        key: params[key]
        for key in ("instructions", "tools", "functions", "output_model", "response_format", "text")
        if params.get(key) is not None
    }
    payload["messages"] = messages
    return TokenMeasurement(tokens=_estimate(payload, media_tokens), source="estimate")


def _estimate(value: Any, media_tokens: int) -> int:
    return (_characters(value, media_tokens) + 3) // 4


def _characters(value: Any, media_tokens: int) -> int:
    """Count text and JSON structure, substituting a fixed cost for media."""
    from nooa.llm_types import CacheBoundary, LLMResponse
    from nooa.media import Media

    if isinstance(value, CacheBoundary):
        return 0
    if isinstance(value, LLMResponse):
        return _characters(value.public_message(), media_tokens)
    if isinstance(value, Media):
        return media_tokens * 4
    if isinstance(value, str):
        return len(value)
    if isinstance(value, Mapping):
        kind = value.get("type")
        if isinstance(kind, str) and kind in {
            "image",
            "image_url",
            "input_image",
            "audio",
            "input_audio",
            "audio_url",
            "video",
            "video_url",
            "input_video",
            "file",
            "input_file",
            "document",
        }:
            return media_tokens * 4
        return 2 + sum(
            len(key) + 3 + _characters(item, media_tokens) + 1 for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return sum(_characters(item, media_tokens) for item in value)
    if value is None:
        return 4
    if isinstance(value, (bool, int, float)):
        return len(str(value))
    if callable(schema := getattr(value, "model_json_schema", None)):
        return _characters(schema(), media_tokens)
    if callable(schema := getattr(value, "get_parameter_schema", None)):
        return _characters(
            {"name": value.name, "description": value.description, "parameters": schema()},
            media_tokens,
        )
    raise TypeError(f"Unsupported token-counting input: {type(value).__name__}")


def char_approximate_token_counter(text: str) -> int:
    """Approximate token count using character length divided by 4.

    A rough heuristic: English text averages ~4 characters per token.
    Accurate enough for context-window budget decisions; not suitable
    for billing or fine-grained limits.

    Usage::

        from nooa import char_approximate_token_counter

        class MyLLM:
            count_tokens = staticmethod(char_approximate_token_counter)
            ...

    Args:
        text: The text whose token count is approximated.

    Returns:
        Estimated number of tokens (``len(text) // 4``).
    """
    return len(text) // 4
