# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``DecisionModel`` class: the one way NOOA code calls a decision model.

A decision model answers typed questions (yes/no, a choice, a score) with
probabilities instead of writing chat turns. ``DecisionModel`` wraps one
decision adapter and does what must behave the same for every decision API,
like ``LLM`` does for chat: the request checks, retries with backoff and
Retry-After, admission through an optional shared ``Limiter`` and turning
any other exception into a ``ModelError`` subclass. It uses the request and
response types of ``nooa.decisions`` (``DecisionRequest``,
``DecisionResponse``).
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import re
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, ClassVar

from nooa.llm._retry import raise_as_failure, send_with_retries, send_with_retries_sync
from nooa.llm.adapter import DecisionAdapter
from nooa.llm.capabilities import Capabilities, normalized_mime
from nooa.llm.errors import BadRequest, MediaLimit, MediaRejected
from nooa.llm.limiter import Limiter
from nooa.llm.llm import RetrySettings
from nooa.llm.types import LLMUsage
from nooa.llm.usage import add_usage

if TYPE_CHECKING:
    from nooa.decisions.requests import DecisionRequest, DecisionResponse

__all__ = ["DecisionModel"]


class DecisionModel:
    """A decision model to call: ``model``, ``capabilities``, ``adecide`` and ``decide``.

    ``model`` is the provider model id of the loaded entry, for logs and
    traces. The ``image/...`` keys of ``capabilities.media_input`` say whether a
    request may carry images, and which.

    Retries, the limiter and the exception rule are the ``LLM`` class's,
    with the same ``RetrySettings``: ``RateLimited``, ``Transient`` and
    ``CallTimeout`` are retried (Retry-After honoured), each attempt of
    ``adecide`` holds a slot of ``limiter`` under ``limiter_key`` and a rate
    limit pauses the endpoint there; blocking ``decide`` bypasses the
    limiter. A ``TimeoutError`` becomes ``CallTimeout``, any other
    ``OSError`` ``Transient``, and any other exception that is not a
    ``ModelError`` ``BadRequest`` (logged, not retried). ``sleep`` and
    ``sleep_sync`` wait between retries; tests replace them.

    Before any call, the request is checked (see ``adecide``), so a request
    the model can't take fails without a network call.

    Each ``adecide`` and ``decide`` adds the reply's ``input_tokens`` and
    ``output_tokens`` to every active usage counter (see
    ``nooa.llm.usage``); a count the reply doesn't report is unknown.
    """

    provides_probabilities: ClassVar[bool] = True
    """Whether the answers carry real probabilities: the decision adapters
    return the provider's; a decision model built on a chat model sets it
    ``False``."""

    _counts_usage: ClassVar[bool] = True
    """Whether this class adds its replies' usage to the active counters; a
    decision model whose own ``LLM`` already counts its calls sets it ``False``."""

    def __init__(
        self,
        adapter: DecisionAdapter,
        *,
        model: str,
        retry: RetrySettings | None = None,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        sleep_sync: Callable[[float], object] = time.sleep,
        limiter: Limiter | None = None,
        limiter_key: str | None = None,
    ) -> None:
        if limiter is not None and not limiter_key:
            raise ValueError("a limiter needs a limiter_key naming the endpoint")
        self._adapter = adapter
        self._model = model
        self._limiter = limiter
        self._limiter_key = limiter_key or ""
        self._retry = retry or RetrySettings()
        self._sleep = sleep
        self._sleep_sync = sleep_sync

    @property
    def model(self) -> str:
        """The provider model id of the loaded entry, such as ``"typesafe/jev-1.13"``."""
        return self._model

    @property
    def capabilities(self) -> Capabilities:
        """What this model can take; read it, never work it out."""
        return self._adapter.capabilities

    async def adecide(self, request: DecisionRequest) -> DecisionResponse:
        """Ask the questions of ``request`` and return the answers; raises ``ModelError``.

        The request is checked first, without a network call: images need
        an ``image/...`` key of ``capabilities.media_input`` and must be well-formed
        ``DecisionAttachment``s with unique aliases and input names (else
        ``BadRequest``), must be of a listed type and transport with valid
        data (else ``MediaRejected``) and within the count and size limits
        (else ``MediaLimit``); the state must be JSON
        and refer to each image by its alias in ``state["inputs"]`` (else
        ``BadRequest``). A model that refuses a question raises
        ``Refused``, whose message names the refused questions. Each attempt
        holds a slot of the limiter, if there is one.

        ``state`` and ``questions`` are copied once, before the check; the
        check, every attempt and the reading of the reply use that copy, so
        changing the caller's request during a wait has no effect.
        """
        try:
            request = _snapshot(request)
            self._check(request)
            response = await send_with_retries(
                lambda: self._adapter.asend(request),
                retry=self._retry,
                sleep=self._sleep,
                limiter=self._limiter,
                limiter_key=self._limiter_key,
            )
            return self._counted(_checked(response))
        except Exception as exc:
            raise_as_failure(exc)

    def decide(self, request: DecisionRequest) -> DecisionResponse:
        """Blocking twin of ``adecide``, through the adapter's ``send``.

        It bypasses the limiter: it neither waits for a slot nor reports
        rate limits to it.
        """
        try:
            request = _snapshot(request)
            self._check(request)
            response = send_with_retries_sync(
                lambda: self._adapter.send(request),
                retry=self._retry,
                sleep_sync=self._sleep_sync,
            )
            return self._counted(_checked(response))
        except Exception as exc:
            raise_as_failure(exc)

    def _counted(self, response: DecisionResponse) -> DecisionResponse:
        """Add ``response``'s usage to the active counters (unless ``_counts_usage`` is off) and return it."""
        if self._counts_usage:
            add_usage(_usage(response.usage))
        return response

    def _check(self, request: DecisionRequest) -> None:
        """Check ``request`` against the capabilities; see ``adecide``."""
        check_decision_attachments(request)
        check_decision_state(request)
        if request.attachments:
            if self.capabilities.media_support("image") is None:
                raise BadRequest(
                    "this decision model can't take images, but the request has "
                    f"{len(request.attachments)}; check model.capabilities.media_input "
                    "before attaching images",
                )
            check_decision_images(request, self.capabilities)


def _snapshot(request: DecisionRequest) -> DecisionRequest:
    """Return ``request`` with deep copies of its mutable ``state`` and ``questions``.

    The request dataclass is frozen, but its ``state`` and ``questions``
    are plain containers the caller can still change. The attachments are
    frozen dataclasses in a tuple and are kept as they are.
    """
    from nooa.decisions.requests import DecisionRequest

    if not isinstance(request, DecisionRequest):
        raise BadRequest(f"expected a DecisionRequest, got {type(request).__name__}")
    try:
        state = copy.deepcopy(request.state)
        questions = copy.deepcopy(request.questions)
    except Exception as exc:
        raise BadRequest(
            f"the decision request can't be copied: {type(exc).__name__}: {exc}"
        ) from exc
    return dataclasses.replace(request, state=state, questions=questions)


def check_decision_attachments(request: DecisionRequest) -> None:
    """Raise ``BadRequest`` unless the attachments are well-formed ``DecisionAttachment``s.

    These are request-structure checks, run before anything reads the
    attachments: each is a ``DecisionAttachment`` with a unique
    ``<decision-image-N>`` alias, unique nonempty input names and a valid
    ``detail`` hint. The image itself (type, transport, size, encoding) is
    checked by ``check_decision_images``.
    """
    from nooa.decisions.media import DecisionAttachment

    aliases: set[str] = set()
    names: set[str] = set()
    for attachment in request.attachments:
        if not isinstance(attachment, DecisionAttachment):
            raise BadRequest(
                f"decision attachments must be DecisionAttachment images, "
                f"got {type(attachment).__name__}",
            )
        alias = attachment.alias
        if (
            not isinstance(alias, str)
            or not re.fullmatch(r"<decision-image-[0-9]+>", alias)
            or alias in aliases
        ):
            raise BadRequest("decision image aliases must be unique <decision-image-N> tokens")
        aliases.add(alias)
        input_names = attachment.input_names
        if (
            not isinstance(input_names, tuple)
            or not input_names
            or any(not isinstance(name, str) or not name or name in names for name in input_names)
            or len(set(input_names)) != len(input_names)
        ):
            raise BadRequest("decision images need unique nonempty named input associations")
        names.update(input_names)
        if attachment.detail not in (None, "low", "high", "auto", "original"):
            raise BadRequest("decision image detail must be low, high, auto or original")


def check_decision_state(request: DecisionRequest) -> None:
    """Raise ``BadRequest`` unless the state is JSON and names each image by its alias.

    Requests built by hand or changed by middleware have not gone through
    the decision schema, so the state is checked again. Images need a
    structured ``state["inputs"]`` in which each named input of an
    attachment holds exactly that attachment's alias, and no other input
    holds an alias.
    """
    from nooa.decisions.schema import _json_value

    try:
        _json_value(request.state)
    except (TypeError, ValueError) as exc:
        raise BadRequest(f"the decision state is not JSON: {exc}") from exc
    if not request.attachments:
        return
    state = request.state
    inputs = state.get("inputs") if isinstance(state, dict) else None
    if not isinstance(inputs, dict):
        raise BadRequest(
            "decision image attachments need a structured state with named references "
            "in state.inputs",
        )
    associations = {
        name: attachment.alias
        for attachment in request.attachments
        for name in attachment.input_names
    }
    aliases = {attachment.alias for attachment in request.attachments}
    if any(inputs.get(name) != alias for name, alias in associations.items()) or any(
        isinstance(value, str) and value in aliases and associations.get(name) != value
        for name, value in inputs.items()
    ):
        raise BadRequest(
            "decision image input names must be referenced by their exact attachment "
            "aliases in state.inputs",
        )


def check_decision_images(request: DecisionRequest, capabilities: Capabilities) -> None:
    """Check the request's images against ``capabilities.media_input`` and the decision limits.

    Too many images, or images too large, are ``MediaLimit``; an image of a
    type or transport the model doesn't take, or whose data or URL is
    malformed, is ``MediaRejected``. The limits are those of
    ``nooa.decisions.media``. Call ``check_decision_attachments`` first: the
    request structure (aliases, input names, detail) is checked there, so
    a ``ValueError`` of ``validate_attachments`` here is about the image.
    """
    from nooa.decisions import media

    attachments = request.attachments
    if len(attachments) > media.MAX_DECISION_IMAGES:
        raise MediaLimit(
            f"decision requests take at most {media.MAX_DECISION_IMAGES} images, "
            f"got {len(attachments)}",
        )
    total = 0
    for attachment in attachments:
        url = attachment.image_url if isinstance(attachment.image_url, str) else ""
        remote = url[:8].lower().startswith(("http://", "https://"))
        # A remote image without a type may be any image type the model takes.
        kind = attachment.media_type or ("image" if remote else "")
        support = capabilities.media_support(kind) if kind else None
        if support is None or normalized_mime(kind).split("/")[0] != "image":
            types = ", ".join(key for key in capabilities.media_input if key.startswith("image/"))
            raise MediaRejected(
                f"this decision model takes {types or 'no'} images, "
                f"not {attachment.media_type or 'an image without a type'}",
            )
        if remote and not support.url:
            raise MediaRejected("this decision model takes images inline only, not as URLs")
        if not remote and not support.inline:
            raise MediaRejected("this decision model takes images as URLs only, not inline")
        if url.startswith("data:"):
            encoded = url.partition(",")[2]
            size = len(encoded) * 3 // 4 - len(encoded) + len(encoded.rstrip("="))
            if size > media.MAX_DECISION_IMAGE_BYTES:
                raise MediaLimit(
                    f"a decision image is larger than {media.MAX_DECISION_IMAGE_BYTES} bytes",
                )
            total += size
    if total > media.MAX_DECISION_TOTAL_IMAGE_BYTES:
        raise MediaLimit(
            f"the decision images are larger than {media.MAX_DECISION_TOTAL_IMAGE_BYTES} "
            "bytes in total",
        )
    try:
        media.validate_attachments(attachments)
    except ValueError as exc:  # the structure passed check_decision_attachments
        raise MediaRejected(f"invalid decision image: {exc}") from exc


def _usage(usage: object) -> LLMUsage:
    """The token counts of a decision reply's ``usage`` mapping; one not reported (or invalid) is unknown."""

    def count(key: str) -> int | None:
        value = usage.get(key) if isinstance(usage, dict) else None
        return (
            value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
        )

    return LLMUsage(input_tokens=count("input_tokens"), output_tokens=count("output_tokens"))


def _checked(response: object) -> DecisionResponse:
    """``response`` if the adapter returned a ``DecisionResponse``; else ``BadRequest``."""
    from nooa.decisions.requests import DecisionResponse

    if not isinstance(response, DecisionResponse):
        raise BadRequest(
            f"the decision adapter returned {type(response).__name__}, not a DecisionResponse",
        )
    return response
