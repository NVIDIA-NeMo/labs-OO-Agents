# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adapter protocols: the only provider-specific code, one class per API.

``LLMAdapter`` is the protocol of LLM adapters (wrapped by ``LLM``),
``DecisionAdapter`` the protocol of decision adapters (wrapped by
``DecisionModel``). Every LLM adapter inherits ``LLMAdapterBase``, the
default token estimate and its calibration.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import InvalidOutput, OutputLimit, Refused
from nooa.llm.estimate import (
    DEFAULT_TOKENS_PER_CHAR,
    Calibration,
    Part,
    calibrated,
    default_estimate,
)
from nooa.llm.types import LLMRequest, LLMResponse, LLMUsage, Turn

if TYPE_CHECKING:
    from nooa.decisions.requests import DecisionRequest, DecisionResponse

__all__ = ["DecisionAdapter", "LLMAdapter", "LLMAdapterBase"]


@runtime_checkable
class LLMAdapter(Protocol):
    """Translates one request into one API call and the reply back.

    ``capabilities`` are read-only facts about the model at this endpoint.
    ``send`` (blocking) and ``asend`` (async) each make exactly one API call,
    with SDK retries off. Every failure is raised as a ``ModelError``
    subclass (``RateLimited``, ``BadRequest``...), never as an SDK or HTTP
    exception.

    ``max_output_tokens`` is the reply ceiling the adapter sends on every
    call (``None``: it sends none, so the server's default applies). The
    ``LLM`` reports it, so the runtime can reserve room for the reply.

    ``connection_settings`` (on the class) names the adapter's settings whose
    values must not be shared between loads: entries that differ in one of
    them get their own connections and their own limiter key, entries that
    differ only in other settings share both. The loader reads it, so it
    never needs to know an adapter's setting names. Default: none.

    ``estimate_tokens(items)`` returns the estimated input tokens of a
    request or of some turns and parts; it is synchronous and local, never
    any I/O. Inherit it from ``LLMAdapterBase`` (characters times a ratio the
    adapter calibrates from the usage of its own replies); override it for a
    better local estimate, such as a tokenizer.
    """

    connection_settings: ClassVar[tuple[str, ...]] = ()
    capabilities: Capabilities
    max_output_tokens: int | None

    def send(self, request: LLMRequest) -> LLMResponse: ...

    async def asend(self, request: LLMRequest) -> LLMResponse: ...

    def estimate_tokens(self, items: LLMRequest | Sequence[Turn | Part]) -> int: ...


class LLMAdapterBase:
    """The default token estimate of an LLM adapter: every LLM adapter inherits it.

    ``estimate_tokens`` is local and synchronous by contract: it never makes
    a network call or any other I/O, so callers may use it anywhere. The
    default counts characters (see ``nooa.llm.estimate.default_estimate``)
    times the adapter's ratio of tokens per character. An adapter may
    override it, with a local tokenizer for example.

    The adapter calibrates the ratio itself: its ``send``/``asend`` wrap
    their one-call function with ``_calibrating``/``_acalibrating``, which
    hand each request as it was actually sent (after any masking) and the
    usage that came back, also that of the partial reply an ``OutputLimit``,
    ``Refused`` or ``InvalidOutput`` carries, to ``_calibrate``. That folds
    the reported ``input_tokens`` into the adapter's ``Calibration`` (see
    ``nooa.llm.estimate.calibrated``), so larger requests weigh more. The
    calibration is one immutable tuple per adapter, shared by all its
    callers and replaced in one assignment: concurrent replies never leave
    it half-updated, and when two land at once the last writer wins.
    """

    _calibration: Calibration | None = None  # None until the first reply calibrates it

    def estimate_tokens(self, items: LLMRequest | Sequence[Turn | Part]) -> int:
        """The estimated input tokens of a request, or of just these turns and parts."""
        calibration = self._calibration
        ratio = DEFAULT_TOKENS_PER_CHAR if calibration is None else calibration.ratio
        return default_estimate(items, ratio)

    def _calibrate(self, request: LLMRequest, usage: LLMUsage | None) -> None:
        """Fold the usage reported for the sent ``request`` into the calibration."""
        self._calibration = calibrated(self._calibration, request, usage)

    def _calibrating(
        self, send_once: Callable[[LLMRequest], LLMResponse]
    ) -> Callable[[LLMRequest], LLMResponse]:
        """``send_once``, calibrating from each reply (or partial reply) it gets."""

        def send(request: LLMRequest) -> LLMResponse:
            try:
                response = send_once(request)
            except (OutputLimit, Refused, InvalidOutput) as exc:
                if exc.partial is not None:
                    self._calibrate(request, exc.partial.usage)
                raise
            self._calibrate(request, response.usage)
            return response

        return send

    def _acalibrating(
        self, send_once: Callable[[LLMRequest], Awaitable[LLMResponse]]
    ) -> Callable[[LLMRequest], Awaitable[LLMResponse]]:
        """Async twin of ``_calibrating``."""

        async def send(request: LLMRequest) -> LLMResponse:
            try:
                response = await send_once(request)
            except (OutputLimit, Refused, InvalidOutput) as exc:
                if exc.partial is not None:
                    self._calibrate(request, exc.partial.usage)
                raise
            self._calibrate(request, response.usage)
            return response

        return send


@runtime_checkable
class DecisionAdapter(Protocol):
    """Translates one decision request into one call of its API and back.

    ``capabilities`` are read-only facts about the decision model at this
    endpoint; only ``media_input`` (which images a request may carry) applies to
    decisions. ``send`` (blocking) and ``asend`` (async) make exactly one
    API call each: no retries, and no request checks beyond what the wire
    format needs to be built (an adapter may keep defensive image checks,
    unreachable through ``DecisionModel``); the ``DecisionModel`` that
    wraps the adapter does the retries and the request checks. Every failure is
    raised as a ``ModelError`` subclass; no HTTP exception leaks out.
    ``connection_settings`` works as for ``LLMAdapter``.
    """

    connection_settings: ClassVar[tuple[str, ...]] = ()
    capabilities: Capabilities

    def send(self, request: DecisionRequest) -> DecisionResponse: ...

    async def asend(self, request: DecisionRequest) -> DecisionResponse: ...
