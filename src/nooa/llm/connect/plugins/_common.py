# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the plugins of the OpenAI-style and Anthropic adapters share.

The checks here are built from ``nooa.llm`` requests only; each plugin
picks the ones its adapter supports and adds its own settings. Judges read
the reply (text, tool calls, parsed answer, reasoning and usage) and never
the HTTP traffic. Every check after the first ``needs`` the detect check
(``"text"``), so a server that doesn't answer at all is asked once.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from nooa.llm.capabilities import Capabilities, MediaSupport
from nooa.llm.connect._fixtures import AUDIO_TYPES, IMAGE_TYPES, VIDEO_TYPES, media_fixture
from nooa.llm.connect._types import Check, Endpoint, Finding, ModelFacts, Preference
from nooa.llm.types import (
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    Reasoning,
    Text,
    Tool,
    ToolCall,
)

__all__ = [
    "MEDIA_TYPES",
    "base_settings",
    "detect_check",
    "instruction_role_checks",
    "kinds_to_check",
    "known_from_metadata",
    "media_checks",
    "open_preferences",
    "reasoning_level_checks",
    "reply_text",
    "role_preference",
    "structured_output_checks",
    "switched_reasoning_checks",
    "tools_check",
]

TEXT = "text"
"""The name of the detect check; every other check needs it."""

MEDIA_TYPES: Mapping[str, tuple[str, ...]] = {
    "image": IMAGE_TYPES,
    "pdf": ("application/pdf",),
    "audio": AUDIO_TYPES,
    "video": VIDEO_TYPES,
}
"""The fixture types per media kind."""

_REPLY_CAP = 1_024
_REASONING_CAP = 4_096
_LOW_LEVELS = ("none", "minimal", "off")
"""Levels for which a reply without reasoning is expected."""


def reply_text(response: LLMResponse) -> str:
    """The reply's text parts, joined."""
    return "".join(part.text for part in response.output.parts if isinstance(part, Text))


def observed_reasoning(response: LLMResponse) -> bool:
    """Whether the reply shows reasoning: reasoning tokens, or a reasoning part."""
    if response.usage is not None and response.usage.reasoning_tokens > 0:
        return True
    return any(
        isinstance(part, Reasoning) and (part.text or part.native) for part in response.output.parts
    )


def _said(word: str, response: LLMResponse) -> bool:
    return word.lower() in reply_text(response).lower()


def _ask(text: str, *parts: Any, instructions: str | None = None) -> LLMRequest:
    turns: list[Any] = []
    if instructions is not None:
        turns.append(Instructions(text=instructions))
    turns.append(Input(parts=(*parts, text)))
    return LLMRequest(turns=tuple(turns))


def base_settings(endpoint: Endpoint, answers: Mapping[str, Any]) -> dict[str, Any]:
    """``model``, ``base_url`` (when given), ``api_key_env`` and the answers that were given.

    ``api_key_env`` is always written: ``None`` (an endpoint without a key)
    is written as ``null`` so the schema's default variable isn't used.
    """
    settings: dict[str, Any] = {"model": endpoint.model}
    if endpoint.base_url:
        settings["base_url"] = endpoint.base_url
    settings["api_key_env"] = endpoint.api_key_env
    settings.update({key: value for key, value in answers.items() if value is not None})
    return settings


def known_from_metadata(facts: ModelFacts | None) -> dict[str, Any]:
    """``context_window`` and ``max_output_tokens`` from the metadata, when it gives them."""
    if facts is None:
        return {}
    known: dict[str, Any] = {}
    if facts.context_window:
        known["context_window"] = facts.context_window
    if facts.max_output_tokens:
        known["max_output_tokens"] = facts.max_output_tokens
    return known


def _replied(response: LLMResponse) -> Finding:
    text = reply_text(response).strip()
    if not text:
        return Finding("unclear", detail="the endpoint answered with no text")
    return Finding("passed", detail=f"replied: {text[:60]}")


def detect_check() -> Check:
    """The cheapest call: one short question, no instructions, no extras."""
    return Check(
        TEXT,
        _ask("Reply with the single word OK."),
        _replied,
        reply_cap=_REPLY_CAP,
        token_estimate=300,
    )


def record_city(city: str) -> None:
    """Record the name of a city."""


def tools_check() -> Check:
    """The model should call ``record_city``; passing writes ``tools: true``.

    No tool choice is sent (the request has none): the model may call the
    tool or answer, so a reply without the call fails the check.
    """

    def judge(response: LLMResponse) -> Finding:
        calls = [p for p in response.output.parts if isinstance(p, ToolCall)]
        if any(call.name == "record_city" for call in calls):
            return Finding("passed", capabilities={"tools": True}, detail="called record_city")
        if calls:
            return Finding("unclear", detail=f"called {calls[0].name}, not record_city")
        return Finding("failed", detail="answered without calling the tool")

    return Check(
        "tools",
        LLMRequest(
            turns=(Input(parts=("Record the city Paris with the record_city tool.",)),),
            tools=(Tool.from_callable(record_city),),
        ),
        judge,
        trial=Capabilities(tools=True),
        reply_cap=_REPLY_CAP,
        token_estimate=500,
        needs=(TEXT,),
    )


class City(BaseModel):
    """The answer of the structured-output checks."""

    name: str = Field(description="the city's name")
    country: str = Field(description="the country the city is in")


def structured_output_checks(setting: str, modes: Sequence[Any]) -> list[Check]:
    """One check per value of the adapter's structured-output ``setting``, each on its own.

    How an adapter asks for an output type is one of its settings
    (``response_format`` or ``text_format``: ``json_schema`` or
    ``json_object``; ``structured_outputs: true`` for anthropic-messages);
    without it the adapter asks in a last instruction, which every model
    takes. Each check sends the request with ``setting`` set to one of
    ``modes`` and passes when the parsed answer is right; a passed check
    sets ``setting``. The merge keeps the last passed setting, so ``modes``
    go from the least to the most preferred (``json_object``, then
    ``json_schema``). The check names are ``structured_output:<mode>``.
    """

    def check(mode: Any) -> Check:
        name = mode if isinstance(mode, str) else setting

        def judge(response: LLMResponse) -> Finding:
            answer = response.parsed
            if isinstance(answer, City) and "paris" in answer.name.lower():
                return Finding("passed", settings={setting: mode}, detail="parsed City")
            return Finding("unclear", detail=f"parsed {answer!r}, not the expected city")

        return Check(
            f"structured_output:{name}",
            LLMRequest(
                turns=(Input(parts=("Which city is the capital of France?",)),),
                output_type=City,
            ),
            judge,
            settings={setting: mode},
            reply_cap=_REPLY_CAP,
            token_estimate=500,
            needs=(TEXT,),
        )

    return [check(mode) for mode in modes]


def instruction_role_checks(default: str, roles: Iterable[str]) -> list[Check]:
    """One check per instruction role; the schema's ``default`` role runs last.

    Each passed check sets ``instruction_role``; the merge keeps the last
    one that passed and drops it when it is the default, so the role is
    written only when the default role failed and another one passed.
    """
    order = [role for role in roles if role != default] + [default]

    def check(role: str) -> Check:
        def judge(response: LLMResponse) -> Finding:
            if _said("maple", response):
                return Finding(
                    "passed", settings={"instruction_role": role}, detail="followed instructions"
                )
            return Finding("unclear", detail="the reply did not follow the instructions")

        return Check(
            f"instruction_role:{role}",
            _ask("What is the code word?", instructions="The code word is MAPLE."),
            judge,
            settings={"instruction_role": role},
            reply_cap=_REPLY_CAP,
            token_estimate=400,
            needs=(TEXT,),
        )

    return [check(role) for role in order]


_MEDIA_PROMPTS: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "image": ("What colour is this image? Reply with one word.", ("red",)),
    "pdf": ("What word is written in this document? Reply with the word only.", ("maple",)),
    "audio/wav": (
        "How many separate tones (beeps) are in this audio clip? Reply with the number only.",
        ("2", "two"),
    ),
    "audio": ("Describe this audio clip in a few words.", ()),
    "video": ("What colour is the first frame of this video? Reply with one word.", ("red",)),
}
"""The question and the accepted answers per MIME type, else per kind; no answers: not verified."""


def media_checks(
    kinds: Mapping[str, Sequence[str]],
    *,
    url: bool = False,
) -> list[Check]:
    """One check per media kind and MIME type, the fixture sent inline.

    ``kinds`` maps a kind (``image``, ``pdf``, ``audio``, ``video``) to the
    MIME types to check; a passed check adds its MIME type to
    ``capabilities.media`` (``{inline: true, url: <url>}``).

    The image, PDF, WAV and video checks ask what the fixture shows (red,
    the word MAPLE, two tones, a red first frame); a reply without it is
    ``unclear``, since a server may drop what it can't read. The MP3 check
    (one second of silence) passes when the clip is accepted and answered;
    its content isn't verified.
    """
    checks: list[Check] = []
    for kind, media_types in kinds.items():
        for media_type in media_types:
            prompt, expected = _MEDIA_PROMPTS.get(media_type) or _MEDIA_PROMPTS[kind]
            patch = {"media": {media_type: {"inline": True, "url": url}}}

            def judge(
                response: LLMResponse,
                expected: tuple[str, ...] = expected,
                patch: Mapping[str, Any] = patch,
                media_type: str = media_type,
            ) -> Finding:
                if not expected:
                    return Finding(
                        "passed",
                        capabilities=patch,
                        detail=f"{media_type} accepted; its content was not verified",
                    )
                if any(_said(answer, response) for answer in expected):
                    return Finding("passed", capabilities=patch, detail=f"read {media_type}")
                return Finding(
                    "unclear",
                    detail=f"{media_type} accepted, but the reply did not say {expected[0]!r}",
                )

            trial = Capabilities(media={media_type: MediaSupport(inline=True)})
            checks.append(
                Check(
                    f"media:{media_type}",
                    _ask(prompt, media_fixture(kind, media_type)),
                    judge,
                    trial=trial,
                    reply_cap=_REPLY_CAP,
                    token_estimate=1_500,
                    needs=(TEXT,),
                )
            )
    return checks


def kinds_to_check(
    facts: ModelFacts | None, sendable: Mapping[str, Sequence[str]]
) -> dict[str, Sequence[str]]:
    """The kinds to check: what the metadata advertises, else all the adapter can send."""
    if facts is None or facts.media is None:
        return dict(sendable)
    return {kind: types for kind, types in sendable.items() if kind in facts.media}


_PUZZLE = "What is 17 multiplied by 23? Think it through, then reply with the number only."


def _reasoning_judge(
    level: str, *, patch: Mapping[str, Any], reasoning: Mapping[str, Any], expect: bool | None
) -> Any:
    def judge(response: LLMResponse) -> Finding:
        if not _said("391", response):
            return Finding("unclear", detail=f"level {level}: the answer was wrong")
        seen = observed_reasoning(response)
        tokens = 0 if response.usage is None else response.usage.reasoning_tokens
        if expect is False and seen:
            return Finding("failed", detail=f"level {level}: the model still reasoned")
        if expect is not False and not seen and level not in _LOW_LEVELS:
            return Finding(
                "unclear", detail=f"level {level} was accepted, but the reply shows no reasoning"
            )
        return Finding(
            "passed",
            capabilities=patch,
            reasoning_settings=reasoning,
            detail=f"level {level}: {tokens} reasoning tokens",
        )

    return judge


def reasoning_level_checks(levels: Sequence[str], *, unless: tuple[str, ...] = ()) -> list[Check]:
    """One check per level, sent as the adapter's own reasoning setting.

    A level passes when the reply is right and shows reasoning (reasoning
    tokens or a reasoning part); ``none`` and ``minimal`` pass without.
    A level that was accepted but shows no reasoning is ``unclear``: the
    server may ignore the setting. ``unless`` names checks that make these
    unneeded when they all passed (see ``Check.unless``).
    """
    return [
        Check(
            f"reasoning:{level}",
            _ask(_PUZZLE),
            _reasoning_judge(level, patch={"reasoning_levels": [level]}, reasoning={}, expect=None),
            trial=Capabilities(reasoning_levels=(level,)),
            reasoning_level=level,
            reply_cap=_REASONING_CAP,
            token_estimate=3_000,
            unless=unless,
            needs=(TEXT,),
        )
        for level in levels
    ]


TOGGLE_CHECKS = ("reasoning:on", "reasoning:off")
"""The names of the two ``reasoning_toggle_checks``."""


def switched_reasoning_checks(
    levels: Sequence[str], on: Mapping[str, Any], off: Mapping[str, Any]
) -> list[Check]:
    """The toggle checks first, then the effort ``levels`` only if the toggle didn't work.

    For servers that may switch thinking by a setting (vLLM, SGLang) and
    publish no levels. Such a server often accepts ``reasoning_effort`` and
    ignores it while the model thinks anyway, so every effort level would
    seem to work; when ``on`` and ``off`` both pass, the levels are those
    two and the effort checks are skipped.
    """
    return [
        *reasoning_toggle_checks(on, off),
        *reasoning_level_checks(levels, unless=TOGGLE_CHECKS),
    ]


def reasoning_toggle_checks(on: Mapping[str, Any], off: Mapping[str, Any]) -> list[Check]:
    """``on`` and ``off`` levels for a model whose thinking is switched by a setting.

    ``on`` and ``off`` are the adapter settings of each level (for example
    ``extra_body`` with ``chat_template_kwargs``). ``reasoning:on`` passes
    when the reply shows reasoning; ``reasoning:off`` (after ``on`` passed)
    when it shows none. Each passed level is written in
    ``capabilities.reasoning_levels`` with its ``reasoning_settings``.
    """
    settings = {"on": dict(on), "off": dict(off)}
    trial = Capabilities(reasoning_levels=("off", "on"))

    def check(level: str, expect: bool, needs: tuple[str, ...]) -> Check:
        return Check(
            f"reasoning:{level}",
            _ask(_PUZZLE),
            _reasoning_judge(
                level,
                patch={"reasoning_levels": [level]},
                reasoning={level: settings[level]},
                expect=expect,
            ),
            trial=trial,
            reasoning_settings=settings,
            reasoning_level=level,
            reply_cap=_REASONING_CAP,
            token_estimate=3_000,
            needs=needs,
        )

    return [check("on", True, (TEXT,)), check("off", False, (TEXT, "reasoning:on"))]


def role_preference(default: str, other: str, passed: Collection[str]) -> list[Preference]:
    """``instruction_role`` with the ``default`` role, offering ``other`` only if its check passed.

    Without a passed ``instruction_role:<other>`` check there is nothing to
    choose, so no preference is written.
    """
    if f"instruction_role:{other}" not in passed:
        return []
    return [Preference("instruction_role", default, f"or {other}")]


def open_preferences(
    preferences: Iterable[Preference],
    settings: Mapping[str, Any],
    capabilities: Capabilities,
    *,
    level_setting: str = "reasoning_effort",
) -> list[Preference]:
    """The preferences whose key the entry doesn't set already.

    ``level_setting`` (the adapter's setting for a reasoning level) stays
    out when the model has no reasoning levels, and when the entry's
    ``reasoning_settings`` (in ``settings``, when it has them) say how
    every level is sent: the level names are then not values of that
    setting, such as ``on`` and ``off``.
    """
    levels = capabilities.reasoning_levels
    mapped = settings.get("reasoning_settings") or {}
    by_setting = bool(levels) and not all(level in mapped for level in levels)
    kept: list[Preference] = []
    for preference in preferences:
        if preference.key in settings:
            continue
        if preference.key == level_setting and not by_setting:
            continue
        kept.append(preference)
    return kept
