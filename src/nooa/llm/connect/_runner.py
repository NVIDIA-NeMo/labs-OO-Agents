# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a plugin's checks through ``load_llm`` and the real adapter.

For each ``Check`` the runner builds a candidate entry (the adapter, the
settings, the check's settings, its timeout and its trial capabilities),
loads it the way the runtime does (``load_llm``, or ``load_decision_model``
for a decision adapter) with retries off, sends the check's request through
the loaded ``LLM`` or ``DecisionModel`` and lets the check judge the reply.
Nothing reads HTTP bodies: the reply and its usage are the evidence, and the
adapter's own tests cover how it builds requests.

Failures are read by their ``ModelError`` class (see ``default_failure``);
a plugin may refine that per check (``ConnectPlugin.failure``). An
``AuthError`` stops the run. A candidate that doesn't load is ``invalid``
and is never sent; so is a check whose call fails with ``ConfigError``
(for example a setting LiteLLM won't send for the model), unless the
plugin reads that failure as a finding. The run stops before a check whose token estimate would
take it over ``budget_tokens``.

The run closes the shared HTTP clients its loads added when it ends
(``scoped_connections``); clients a host loaded before stay open.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import os
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from typing import Any, TypedDict

from nooa.llm.adapters._shared import healed_media_rejections
from nooa.llm.connect._records import CheckResult, scrub_media
from nooa.llm.connect._secrets import secret_values
from nooa.llm.connect._types import Check, ConnectPlugin, Finding
from nooa.llm.errors import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    ContextExceeded,
    InvalidOutput,
    MediaLimit,
    MediaRejected,
    ModelError,
    OutputLimit,
    RateLimited,
    Refused,
    Transient,
)
from nooa.llm.llm import RetrySettings
from nooa.llm.loader import load_decision_model, load_llm, scoped_connections
from nooa.llm.registry import adapter_spec, load_adapter_classes
from nooa.llm.types import LLMRequest, LLMResponse

__all__ = ["NO_RETRY", "default_failure", "estimate_tokens", "run_checks"]

NO_RETRY = RetrySettings(max_retries=0, rate_limit_extra_retries=0)
"""Checks are sent once: a retry would hide what the endpoint does."""

_KEY_PREFIX = "NOOA_CONNECT_KEY_"
_GRACE_SECONDS = 5.0


def estimate_tokens(checks: Sequence[Check]) -> int:
    """The sum of the checks' token estimates, to show before anything is sent."""
    return sum(check.token_estimate for check in checks)


def default_failure(check: Check, exc: ModelError) -> Finding:
    """How a failed call reads, by its error class.

    - ``BadRequest``, ``MediaRejected`` and ``MediaLimit``: ``failed``, the
      feature is left out.
    - ``InvalidOutput`` (the answer does not fit the check's output type):
      ``failed``, the feature is left out.
    - ``ContextExceeded``: ``failed``, and the context window may be wrong.
    - ``RateLimited``, ``Transient`` and ``CallTimeout``: ``unclear``, the
      feature is left out and the check should be run again.
    - ``OutputLimit`` (the reply was cut off at its ceiling): ``unclear``;
      a higher reply cap may help.
    - ``Refused`` (the model or a content filter declined the check):
      ``unclear``, the check's content was refused, not the feature.
    - ``AuthError``: ``failed``; the runner stops the run.
    - any other ``ModelError``: ``unclear``.
    """
    message = exc.message
    if isinstance(exc, AuthError):
        return Finding("failed", detail=f"the endpoint refused the key: {message}")
    if isinstance(exc, ContextExceeded):
        return Finding(
            "failed",
            detail=f"the endpoint says the request is longer than its context window; "
            f"check context_window: {message}",
        )
    if isinstance(exc, (BadRequest, MediaRejected, MediaLimit)):
        return Finding("failed", detail=f"the endpoint rejected the check: {message}")
    if isinstance(exc, InvalidOutput):
        return Finding("failed", detail=f"the answer does not fit the check's type: {message}")
    if isinstance(exc, (RateLimited, Transient, CallTimeout)):
        return Finding(
            "unclear",
            detail=f"no clear answer ({type(exc).__name__}); run the check again later: {message}",
        )
    if isinstance(exc, OutputLimit):
        return Finding(
            "unclear", detail=f"the reply hit the reply cap; raise the reply cap: {message}"
        )
    if isinstance(exc, Refused):
        return Finding("unclear", detail=f"the model declined the check's content: {message}")
    return Finding("unclear", detail=f"no clear answer ({type(exc).__name__}): {message}")


class _Scrubber:
    """Takes the secrets and the temporary variable's name out of every text the run keeps.

    The secrets are the typed key and ``secret_values`` of the settings:
    the value of every variable a ``*_env`` setting names and the
    credential headers (an endpoint may echo what it refused); values
    shorter than four characters are left, as they would match ordinary text.
    """

    def __init__(
        self,
        key: str | None,
        variable: str | None,
        user_variable: str | None,
        settings: Mapping[str, Any],
    ) -> None:
        values = [key, *secret_values(settings)]
        self._keys = sorted(
            {value for value in values if value and len(value) >= 4}, key=len, reverse=True
        )
        self._variable = variable
        self._user_variable = user_variable or "the API key variable"

    def text(self, value: str) -> str:
        for key in self._keys:
            value = value.replace(key, "***")
        if self._variable:
            value = value.replace(self._variable, self._user_variable)
        return scrub_media(value)

    def data(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, Mapping):
            return {key: self.data(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.data(item) for item in value]
        return value

    def finding(self, finding: Finding) -> Finding:
        return dataclasses.replace(
            finding,
            detail=self.text(finding.detail),
            capabilities=self.data(finding.capabilities),
            settings=self.data(finding.settings),
            reasoning_settings=self.data(finding.reasoning_settings),
        )

    def result(self, result: CheckResult) -> CheckResult:
        return dataclasses.replace(
            result,
            detail=self.text(result.detail),
            finding=None if result.finding is None else self.finding(result.finding),
            usage=None if result.usage is None else self.data(result.usage),
            model_name=None if result.model_name is None else self.text(result.model_name),
        )


def _candidate(
    adapter: str,
    settings: Mapping[str, Any],
    check: Check,
    fields: Mapping[str, Any],
    key_variable: str | None,
) -> dict[str, Any]:
    """The entry one check loads: adapter, settings, the check's settings, timeout and trial."""
    entry: dict[str, Any] = {"adapter": adapter, **settings, **check.settings}
    if "timeout" in fields:
        entry["timeout"] = check.timeout_seconds
    if key_variable is not None:
        entry["api_key_env"] = key_variable
    capabilities = check.trial.model_dump(mode="json", exclude_defaults=True)
    if capabilities:
        entry["capabilities"] = capabilities
    if check.reasoning_settings is not None:
        entry["reasoning_settings"] = {
            level: dict(values) for level, values in check.reasoning_settings.items()
        }
    return entry


def _unclaimed(request: LLMRequest, trial: Any) -> str | None:
    """What the request uses that the trial capabilities don't claim, or ``None``.

    The ``LLM`` class would reject the tools or mask the media before the
    request reaches the endpoint, so such a check could never test them.
    Media are judged by the history rule itself: the media type and how it
    is sent (inline or as a link).
    """
    from nooa.llm._history import _media_label, _media_note
    from nooa.media import Media

    if request.tools and not trial.tools:
        return "tools"
    for turn in request.turns:
        parts = getattr(turn, "parts", None)
        if not isinstance(parts, (list, tuple)):
            continue
        for part in parts:
            content = getattr(part, "content", None)
            inner = content if isinstance(content, (list, tuple)) else [part]
            for item in inner:
                if isinstance(item, Media) and _media_note(item, trial) is not None:
                    inline = item.data_url[:5].lower() == "data:"
                    return f"{_media_label(item)} media {'inline' if inline else 'as a link'}"
    return None


class _Reported(TypedDict):
    """What a reply reported, passed on to the check's ``CheckResult``."""

    usage: Mapping[str, Any] | None
    model_name: str | None
    tokens: int


def _usage_tokens(usage: Mapping[str, Any] | None) -> int | None:
    """The tokens a reply reported: its total, else input plus output; ``None`` if unknown.

    A count with only one side known is unknown, so the check's estimate applies.
    """
    if not usage:
        return None

    def count(value: Any) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    total = count(usage.get("total_tokens"))
    if total is not None:
        return total
    input_tokens, output_tokens = (
        count(usage.get("input_tokens")),
        count(usage.get("output_tokens")),
    )
    if input_tokens is None or output_tokens is None:
        return None
    return input_tokens + output_tokens


async def _run_one(
    plugin: ConnectPlugin,
    alias: str,
    kind: str,
    entry: dict[str, Any],
    check: Check,
) -> CheckResult:
    """Load the candidate, send the check once and judge the reply."""
    start = time.monotonic()
    again: Any = None  # the loaded LLM's call, for a follow-up request
    call: Any  # the first call: an LLM's acall or a decision model's adecide

    def result(status: Any, **fields: Any) -> CheckResult:
        return CheckResult(check.name, status, seconds=time.monotonic() - start, **fields)

    try:
        if kind == "decision":
            from nooa.decisions.requests import DecisionRequest

            if not isinstance(check.request, DecisionRequest):
                return result("invalid", detail="a decision check needs a DecisionRequest")
            if check.reasoning_level is not None or check.reply_cap is not None:
                return result(
                    "invalid", detail="decision models have no reasoning level or reply cap"
                )
            if check.follow_up is not None:
                return result("invalid", detail="a decision check has no follow-up call")
            if check.request.attachments and check.trial.media_support("image") is None:
                return result(
                    "invalid",
                    detail="the request has images, which the check's trial capabilities "
                    "don't claim",
                )
            model = load_decision_model(alias, config={alias: entry}, retry=NO_RETRY)
            call = model.adecide(check.request)
        else:
            if not isinstance(check.request, LLMRequest):
                return result("invalid", detail="an LLM check needs an LLMRequest")
            unclaimed = _unclaimed(check.request, check.trial)
            if unclaimed is not None:
                return result(
                    "invalid",
                    detail=f"the request uses {unclaimed}, which the check's trial "
                    "capabilities don't claim",
                )
            standard = {
                "reasoning_level": check.reasoning_level,
                "max_output_tokens": check.reply_cap,
            }
            llm = load_llm(
                alias,
                config={alias: entry},
                retry=NO_RETRY,
                **{key: value for key, value in standard.items() if value is not None},
            )
            call = llm.acall(check.request)
            again = llm.acall
    except ConfigError as exc:
        return result("invalid", detail=f"the candidate does not load: {exc.message}")

    # With a follow-up the estimate covers both calls: a call without usage is charged its half.
    calls = 2 if check.follow_up is not None and again is not None else 1
    leg_estimate = -(-check.token_estimate // calls)

    async def send(call: Any) -> tuple[Any, CheckResult | None]:
        """The reply, or the result that ends the check because the call failed."""
        try:
            # a refused attachment is retried without it by the adapter: the
            # check still failed, the reply never saw the media
            with healed_media_rejections() as healed:
                reply = await asyncio.wait_for(call, check.timeout_seconds + _GRACE_SECONDS)
            if not healed:
                return reply, None
            exc: ModelError = healed[0]
        except (ModelError, TimeoutError) as caught:
            exc = (
                caught
                if isinstance(caught, ModelError)
                else CallTimeout(f"no reply within {check.timeout_seconds:g} seconds")
            )
        refined = plugin.failure(check, exc)
        if isinstance(exc, ConfigError) and refined is None:
            return None, result("invalid", detail=f"the check can't be sent: {exc.message}")
        finding = refined or default_failure(check, exc)
        return None, result(
            finding.status,
            detail=finding.detail,
            finding=finding,
            error=type(exc).__name__,
            tokens=leg_estimate,
            stopped=isinstance(exc, AuthError),
        )

    reply, failed = await send(call)
    if failed is not None:
        return failed

    if isinstance(reply, LLMResponse):
        usage = None if reply.usage is None else reply.usage.model_dump(mode="json")
        model_name: str | None = reply.model_name
    else:  # a DecisionResponse
        usage = dict(reply.usage) if reply.usage else None
        model_name = reply.model or None
    tokens = _usage_tokens(usage)
    reported: _Reported = {
        "usage": usage,
        "model_name": model_name,
        "tokens": leg_estimate if tokens is None else tokens,
    }
    if check.follow_up is not None and again is not None:
        try:
            follow = check.follow_up(reply)
        except Exception as exc:  # a follow-up that fails is a bug in the plugin
            return result("invalid", detail=f"the check's follow-up failed: {exc!r}", **reported)
        if isinstance(follow, Finding):
            return result(follow.status, detail=follow.detail, finding=follow, **reported)
        if not isinstance(follow, LLMRequest):
            return result(
                "invalid",
                detail=f"the follow-up returned {type(follow).__name__}, not an LLMRequest",
                **reported,
            )
        reply, failed = await send(again(follow))
        if failed is not None:
            return dataclasses.replace(failed, tokens=reported["tokens"] + failed.tokens)
        second = None if reply.usage is None else reply.usage.model_dump(mode="json")
        second_tokens = _usage_tokens(second)
        reported = {
            "usage": second,
            "model_name": reply.model_name,
            "tokens": reported["tokens"]
            + (leg_estimate if second_tokens is None else second_tokens),
        }
    try:
        finding = check.judge(reply)
    except Exception as exc:  # a judge that fails is a bug in the plugin
        return result("invalid", detail=f"the check's judge failed: {exc!r}", **reported)
    if not isinstance(finding, Finding):
        return result(
            "invalid",
            detail=f"the judge returned {type(finding).__name__}, not a Finding",
            **reported,
        )
    return result(finding.status, detail=finding.detail, finding=finding, **reported)


@contextlib.asynccontextmanager
async def _private_connections() -> AsyncIterator[Callable[[Awaitable[Any]], Awaitable[Any]]]:
    """A ``scoped_connections`` block that a private task owns, and a way to await calls in it.

    ``run_checks`` is a generator, which can't hold the block across a
    ``yield``: the block's context variable would stay set in the consumer,
    whose own loads would then borrow the run's clients and lose them when
    the run ends. The task awaits each call given to the returned function
    inside the block, one at a time, and closes the block on exit.
    """
    requests: asyncio.Queue[tuple[Awaitable[Any], asyncio.Future[Any]] | None] = asyncio.Queue()

    async def own() -> None:
        async with scoped_connections():
            while (request := await requests.get()) is not None:
                call, done = request
                try:
                    done.set_result(await call)
                except Exception as exc:
                    done.set_exception(exc)

    worker = asyncio.create_task(own())

    async def scoped(call: Awaitable[Any]) -> Any:
        done = asyncio.get_running_loop().create_future()
        requests.put_nowait((call, done))
        try:
            await asyncio.wait({done, worker}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            worker.cancel()
            raise
        if not done.done():  # the task ended: its failure is the call's
            await worker
            raise RuntimeError("the connection scope ended before the call")
        return done.result()

    try:
        yield scoped
    finally:
        if not worker.done():
            requests.put_nowait(None)
        await worker


async def run_checks(
    plugin: ConnectPlugin,
    alias: str,
    settings: Mapping[str, Any],
    checks: Sequence[Check],
    *,
    budget_tokens: int | None = None,
    api_key: str | None = None,
) -> AsyncIterator[CheckResult]:
    """Run ``checks`` in order and yield one ``CheckResult`` per check.

    ``settings`` are the entry's adapter settings (``plugin.settings(...)``),
    ``alias`` the name the candidate loads under. A check is ``skipped`` when
    a check it ``needs`` did not pass, when every check named in its
    ``unless`` passed or any named in its ``unless_any``, when its token estimate would take the run over
    ``budget_tokens`` (``None``: no budget; the run stops there), or after
    an ``AuthError`` stopped the run. The settings a passed check found
    (``Finding.settings``) apply to the checks after it, as they will in
    the written entry; a check's own ``settings`` still win.

    ``api_key`` is a key the user typed instead of setting the variable: it
    goes into a temporary variable of this process for the run only (the
    candidates' ``api_key_env`` names it), the user's environment is never
    changed, and neither the key nor the temporary name appears in any
    result. Nor does any value ``secret_values`` finds in the settings
    (the variables every ``*_env`` setting names, the adapter's defaults
    included, and credential headers), which an endpoint may echo in an error. Without ``api_key`` the variable the settings name must be set;
    else this raises ``ConfigError`` before anything is sent. An adapter
    without ``api_key_env`` can't take a typed key (``ConfigError``).

    The shared HTTP clients the run's loads added are closed when it ends
    (also when the caller stops early: close the iterator, for example with
    ``contextlib.aclosing``); clients cached before the run stay open.
    """
    spec = adapter_spec(plugin.adapter)
    _, settings_model = load_adapter_classes(plugin.adapter)
    fields = settings_model.model_fields
    variable_field = fields.get("api_key_env")
    user_variable = settings.get("api_key_env")
    if user_variable is None and "api_key_env" not in settings and variable_field is not None:
        user_variable = variable_field.get_default(call_default_factory=True)
    key_variable: str | None = None
    if api_key is not None:
        if variable_field is None:
            raise ConfigError(f"adapter {plugin.adapter} takes no API key variable (api_key_env)")
        key_variable = _KEY_PREFIX + secrets.token_hex(8).upper()
    elif isinstance(user_variable, str) and not os.environ.get(user_variable):
        raise ConfigError(
            f"the API key variable {user_variable} is not set; set it or give the key"
        )
    # The adapter's own defaults count too: a variable it reads unless told otherwise.
    defaults = {
        name: field.get_default(call_default_factory=True)
        for name, field in fields.items()
        if name.endswith(("_env", "headers")) and name not in settings
    }
    scrub = _Scrubber(
        api_key,
        key_variable,
        user_variable if isinstance(user_variable, str) else None,
        {**defaults, **settings},
    )
    passed: set[str] = set()
    found: dict[str, Any] = {}  # the settings of passed findings, applied to later checks
    spent = 0
    stopped: str | None = None
    if key_variable is not None and api_key is not None:
        os.environ[key_variable] = api_key
    try:
        async with _private_connections() as scoped:
            for check in checks:
                if stopped is not None:
                    yield CheckResult(check.name, "skipped", detail=stopped)
                    continue
                missing = [name for name in check.needs if name not in passed]
                if missing:
                    yield CheckResult(
                        check.name, "skipped", detail=f"needs {', '.join(missing)} to pass first"
                    )
                    continue
                if check.unless and all(name in passed for name in check.unless):
                    yield CheckResult(
                        check.name,
                        "skipped",
                        detail=f"not needed: {', '.join(check.unless)} passed",
                    )
                    continue
                instead = [name for name in check.unless_any if name in passed]
                if instead:
                    yield CheckResult(
                        check.name, "skipped", detail=f"not needed: {', '.join(instead)} passed"
                    )
                    continue
                if budget_tokens is not None and spent + check.token_estimate > budget_tokens:
                    stopped = (
                        f"not sent: the token budget ({budget_tokens}) would be exceeded "
                        f"({spent} spent, this check needs about {check.token_estimate})"
                    )
                    yield CheckResult(check.name, "skipped", detail=stopped)
                    continue
                entry = _candidate(
                    plugin.adapter, {**settings, **found}, check, fields, key_variable
                )
                outcome = scrub.result(
                    await scoped(_run_one(plugin, alias, spec.kind, entry, check))
                )
                spent += outcome.tokens
                if outcome.status == "passed":
                    passed.add(check.name)
                    if outcome.finding is not None:
                        found.update(outcome.finding.settings)
                if outcome.stopped:
                    stopped = "not sent: the endpoint refused the key"
                yield outcome
    finally:
        if key_variable is not None:
            os.environ.pop(key_variable, None)
