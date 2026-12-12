# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Media recovery in the runtime: the request image limit and its harness counters.

:class:`ImageLimitRecovery` is a request recovery
(:mod:`nooa.runtime.request_recovery`): when a request fails with
``MediaLimit``, it keeps the newest images up to the limit the provider's
message states (the newest half when it states none), collapses the older
image events and asks for a retry; later requests of the session stay under
that count.

The counters live in the ``media`` extension of :class:`HarnessMetrics`
(span keys ``harness.media.<name>``), not on every agent's core metrics.
Importing this module (``nooa.runtime`` does) registers the recovery, the
extension and the unifiedllm metric events ``media_rejected_retry``,
``media_recovery_probe`` and ``media_unsendable``. With a ``nooa.llm``
model the runtime counts ``media_unsendable`` itself
(:func:`record_unsendable_media`).
"""

from __future__ import annotations

import logging
import re
from typing import Any, ClassVar

from pydantic import Field

from nooa.runtime.harness_metrics import (
    HarnessMetrics,
    HarnessMetricsExtension,
    SchemaEntry,
    get_harness_metrics,
    register_harness_metrics_extension,
    register_llm_metric_event,
)
from nooa.runtime.request_recovery import register_request_recovery

__all__ = [
    "ImageLimitRecovery",
    "MediaHarnessMetrics",
    "image_block_count",
    "record_unsendable_media",
]

logger = logging.getLogger(__name__)


@register_harness_metrics_extension
class MediaHarnessMetrics(HarnessMetricsExtension):
    """Media recovery counters: rejected attachments and the request image limit."""

    namespace: ClassVar[str] = "media"

    # A provider rejected an attachment; it stays replaced by a note (kind).
    # Counted only when the request finally succeeded without it.
    rejected_retries: list[str] = Field(default_factory=list)
    # Attachments the filter replaced before sending (kind:reason), once each
    unsendable_replaced: list[str] = Field(default_factory=list)
    # Requests media recovery added to find a bad attachment (mode: rejected/fallback)
    recovery_probes: list[str] = Field(default_factory=list)
    image_limit_collapses: list[int] = Field(default_factory=list)  # image count kept per recovery
    image_limit_events_collapsed: int = 0
    # Totals of the three lists above: the lists keep only a bounded sample.
    rejected_retry_total: int = 0
    unsendable_total: int = 0
    recovery_probe_total: int = 0

    span_schema: ClassVar[tuple[SchemaEntry, ...]] = (
        SchemaEntry(
            "image_limit_collapsed.count",
            "Image-limit recoveries (oldest images collapsed)",
            "Media Recovery",
            lambda m: len(m.image_limit_collapses),
        ),
        SchemaEntry(
            "image_limit_collapsed.limits",
            "Provider image limits hit",
            "Media Recovery",
            lambda m: m.image_limit_collapses,
            True,
        ),
        SchemaEntry(
            "image_limit_collapsed.events",
            "Image events collapsed for the image limit",
            "Media Recovery",
            lambda m: m.image_limit_events_collapsed,
        ),
        SchemaEntry(
            "rejected_retry.count",
            "Rejected attachments retried without them",
            "Media Recovery",
            lambda m: m.rejected_retry_total,
        ),
        SchemaEntry(
            "unsendable_replaced.count",
            "Attachments replaced by a note before sending (format)",
            "Media Recovery",
            lambda m: m.unsendable_total,
        ),
        SchemaEntry(
            "unsendable_replaced.reasons",
            "Formats replaced before sending",
            "Media Recovery",
            lambda m: m.unsendable_replaced,
            True,
        ),
        SchemaEntry(
            "recovery_probes.count",
            "Requests media recovery added to find a bad attachment",
            "Media Recovery",
            lambda m: m.recovery_probe_total,
        ),
        SchemaEntry(
            "rejected_retry.kinds",
            "Rejected attachment kinds",
            "Media Recovery",
            lambda m: m.rejected_retries,
            True,
        ),
    )

    def image_limit_collapsed(self, limit: int, events: int) -> None:
        """The request's images exceeded the provider limit ``limit``; ``events`` were collapsed."""
        self._append_item(self.image_limit_collapses, int(limit))
        self.image_limit_events_collapsed += int(events)

    def rejected_retry(self, kind: Any) -> None:
        """The provider rejected an attachment; the request was retried without it."""
        self._append(self.rejected_retries, str(kind or "unknown"))
        self.rejected_retry_total += 1

    def unsendable(self, reason: Any) -> None:
        """The filter replaced an attachment it cannot send (``image:image/svg+xml``)."""
        self._append(self.unsendable_replaced, str(reason or "unknown"))
        self.unsendable_total += 1

    def recovery_probe(self, mode: Any) -> None:
        """Media recovery sent one more request to find the attachment at fault."""
        self._append(self.recovery_probes, str(mode or "unknown"))
        self.recovery_probe_total += 1


def _record_unsendable(metrics: HarnessMetrics, reason: Any) -> None:
    metrics.extension(MediaHarnessMetrics).unsendable(reason)


def _record_rejected_retry(metrics: HarnessMetrics, kind: Any) -> None:
    metrics.extension(MediaHarnessMetrics).rejected_retry(kind)


def _record_recovery_probe(metrics: HarnessMetrics, mode: Any) -> None:
    metrics.extension(MediaHarnessMetrics).recovery_probe(mode)


# TODO(remove-unifiedllm): only the old client fires media_rejected_retry and
# media_recovery_probe; a nooa.llm model does neither.
register_llm_metric_event("media_rejected_retry", _record_rejected_retry)
register_llm_metric_event("media_recovery_probe", _record_recovery_probe)
# The old client fires media_unsendable itself; for a nooa.llm model the
# runtime counts it (record_unsendable_media).
register_llm_metric_event("media_unsendable", _record_unsendable)

# A bound on the attachments remembered as counted; a recount after it is harmless.
_UNSENDABLE_REPORTED_MAX = 10_000


def record_unsendable_media(turns: Any, capabilities: Any, reported: set[Any]) -> None:
    """Count ``media_unsendable`` once per attachment the LLM replaces with a note.

    ``turns`` is the request about to go to a ``nooa.llm`` model with
    ``capabilities``; the model's history rule puts a note in place of the
    media its ``capabilities.media`` leave out (``unsendable_note``). Every
    request repeats the history, so ``reported`` (kept by the caller)
    remembers the attachments already counted. Nothing is counted when
    ``capabilities`` is not known.
    """
    from nooa.llm import Capabilities, Input, ToolResult
    from nooa.llm._history import _media_note
    from nooa.media import Media

    if not isinstance(capabilities, Capabilities):
        return
    for turn in turns:
        if not isinstance(turn, Input):
            continue
        for part in turn.parts:
            items = part.content if isinstance(part, ToolResult) else (part,)
            for item in items if isinstance(items, tuple) else ():
                if not isinstance(item, Media) or _media_note(item, capabilities) is None:
                    continue
                key = (type(item).__name__, item.media_type, hash(item.data_url))
                if key in reported:
                    continue
                if len(reported) >= _UNSENDABLE_REPORTED_MAX:
                    reported.clear()
                reported.add(key)
                get_harness_metrics().extension(MediaHarnessMetrics).unsendable(
                    f"{type(item).__name__.lower()}:{item.media_type.lower()}"
                )


def image_block_count(event: Any, capabilities: Any = None) -> int:
    """The image blocks an event sends to a model with ``capabilities``.

    Counts ``image_url``, ``input_image`` and native ``image`` blocks that are
    images (``attachment_kind``), leaving out those the model gets a note for
    instead (``unsendable_note``: its ``capabilities.media`` leave out the
    type or transport). With ``capabilities`` None (not known) every image
    counts.
    """
    from nooa.media_inputs import attachment_kind
    from nooa.runtime.media_capture import unsendable_note

    images = getattr(event, "images", None)
    if not isinstance(images, list):
        return 0
    return sum(
        1
        for block in images
        if isinstance(block, dict)
        and attachment_kind(block) == "image"
        and unsendable_note(block, capabilities) is None
    )


# "Too many images: 7 (max 5)" (GLM 5.3 hub) and generic phrasings of a
# per-request image count limit. The number captured is the limit, unless a
# size unit follows it (_SIZE_UNIT_RE: "Image limit is 5 MB" is not a count).
_IMAGE_LIMIT_RES = (
    re.compile(r"too many images\b.{0,40}?\b(?:max(?:imum)?|limit)\D{0,12}(\d+)"),
    re.compile(
        r"\b(?:at most|maximum of|max(?:imum)?(?: number of)?|up to|no more than|limit of)"
        r"\s*:?\s*(\d+)\s*(?:images?|image inputs?|image_url)\b"
    ),
    re.compile(
        r"\b(?:images?|image inputs?) (?:per request |count |number )?"
        r"(?:limit|maximum|max)\s*(?:is|of|=|:)?\s*(\d+)\b"
    ),
    re.compile(r"\bexceeds? the (?:maximum|max|limit) of (\d+) images?\b"),
    # "Exceeded maximum number of images (50) allowed in the request." (Azure OpenAI).
    re.compile(r"\bmax(?:imum)?(?:\s+number\s+of)?\s+images?\s*\(\s*(\d+)\s*\)"),
)
# A number these follow is a size, not an image count.
_SIZE_UNIT_RE = re.compile(r"\s*(?:[kmgt]i?b|bytes?|px|pixels?|tokens?)\b")


def _stated_image_limit(exc: BaseException) -> int | None:
    """The per-request image limit a provider's error message states, else None.

    Reads the exception's message, a provider ``body`` error message, and
    those of its cause chain (``Too many images: 7 (max 5)`` gives 5).
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        body = getattr(cur, "body", None)
        error = body.get("error", body) if isinstance(body, dict) else None
        texts = [str(cur)]
        if isinstance(error, dict) and error.get("message"):
            texts.append(str(error["message"]))
        for text in texts:
            lowered = text.lower()
            if "image" not in lowered:
                continue
            for pattern in _IMAGE_LIMIT_RES:
                for match in pattern.finditer(lowered):
                    if not _SIZE_UNIT_RE.match(lowered, match.end(1)):
                        return int(match.group(1))
        cur = cur.__cause__ or cur.__context__
    return None


@register_request_recovery
class ImageLimitRecovery:
    """A provider's per-request image limit: learn one and collapse old image events.

    A ``MediaLimit`` means too much media or media too large, and
    carries no number, but the provider's message often states an image
    count (``Too many images: 7 (max 5)``). The recovery keeps the newest
    images up to that count, collapses older image events and retries;
    later requests of the session stay under it (at least one image). When
    the message states no count, this one retry keeps the newest half of the
    images the request sent, and no limit is remembered.
    """

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        # The per-request image count learned from a refused request, if any.
        self.limit: int | None = None

    def before_send(self) -> bool:
        """A limit learned earlier in this session: keep this request under it."""
        return self.limit is not None and self.collapse(self.limit) > 0

    def recover(self, exc: BaseException) -> bool | None:
        """Keep the newest images under the limit and retry (True).

        The limit is the image count the error message states, kept for the
        session's later requests; else half the images sent, for this retry
        only. None if not a ``MediaLimit`` or nothing is left to collapse.
        """
        from nooa.llm import MediaLimit

        if not isinstance(exc, MediaLimit):
            return None
        stated = _stated_image_limit(exc)
        limit = stated if stated is not None else self.included_image_count() // 2
        if self.collapse(limit) == 0:
            return None  # nothing left to collapse: the same request would fail again
        if stated is not None:
            self.limit = max(stated, 1)  # the session's later requests stay under it
        logger.warning(
            "Provider media limit: kept the newest %d images and retrying: %s",
            limit,
            str(exc)[:300],
        )
        return True

    def included_image_count(self) -> int:
        """The images the active events put in the request."""
        return sum(count for _tag, count, _event in self._image_events())

    def _image_events(self) -> list[tuple[str, int, Any]]:
        """``(tag, image count, event)`` of each included image-bearing event, oldest first."""
        from nooa.runtime.media_capture import _current_capabilities

        capabilities = _current_capabilities()
        em = self.runtime.event_manager
        # Only the events the view put in the request: an excluded event neither
        # uses the budget nor gets collapsed.
        included = self.runtime._included_event_ids()
        found: list[tuple[str, int, Any]] = []
        for tag in em.keys():
            try:
                event = em[tag]
            except Exception:  # noqa: BLE001
                continue
            if included is not None and event.id not in included:
                continue
            count = image_block_count(event, capabilities)
            if count:
                found.append((tag, count, event))
        return found

    def collapse(self, limit: int) -> int:
        """Keep the newest ``limit`` images in the active events; collapse older image events.

        Each image-bearing event (a ``Task`` or ``PythonOutput`` with image
        blocks) older than the newest ``limit`` images is collapsed on its
        own. Only its images go: the summary carries the event's text (the
        cell's printed output, the task prompt) followed by a short note in
        place of the images, and the original stays readable at
        ``self.events["<tag>"]``. Returns the number collapsed.
        """
        from nooa.agentdoc import pformat

        em = self.runtime.event_manager
        found = self._image_events()
        events = {tag: event for tag, _count, event in found}
        kept = 0
        to_collapse: list[str] = []
        for tag, count, _event in reversed(found):
            if kept + count <= limit:
                kept += count
            else:
                to_collapse.append(tag)
                kept = limit  # an older, smaller event must not slip in after a skipped one
        collapsed = 0
        for tag in reversed(to_collapse):
            try:
                text = pformat(events[tag])  # images are repr=False: the event's text only
            except Exception:  # noqa: BLE001
                text = ""
            summary_text = (text + "\n" if text else "") + (
                f"[image collapsed (request image limit {limit}); "
                f'original: self.events["{tag}"]; show it again: '
                f'show(Image.from_url(self.events["{tag}"].images[0]["image_url"]["url"]))]'
            )
            try:
                em.collapse(tag, tag, summary_text=summary_text)
            except Exception as exc:  # noqa: BLE001
                logger.debug("image-limit collapse failed for %s: %s", tag, exc)
                continue
            collapsed += 1
        if collapsed:
            get_harness_metrics().extension(MediaHarnessMetrics).image_limit_collapsed(
                limit, collapsed
            )
        return collapsed
