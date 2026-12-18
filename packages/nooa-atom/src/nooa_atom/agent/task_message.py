# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Show the turn method's task text once, not at the start of every turn.

Atom runs one method (``handle``) once per turn on one transcript, so every
turn records the same ``Task`` prompt. Each call still records its ``Task``
(the call's start: ``call.task_tag``, done-reflection, memory, export and
summarisation rely on it). What changes is the request: Atom's context view
passes its history through ``once_per_prompt``, which leaves out a ``Task``
while an identical earlier one is still in that history.

The rule runs each time a request is built, so once the earlier ``Task`` is
gone (summarised or collapsed, even during a call) the next request shows the
later one's full text again: a request holds exactly one copy of each prompt.
"""

from collections.abc import Iterable

from nooa.context_blocks.events import EventBase
from nooa.events import Task


def once_per_prompt(events: Iterable[EventBase]) -> tuple[EventBase, ...]:
    """Return ``events`` without each ``Task`` that repeats an earlier one in them.

    Two tasks repeat when their prompt and attached media are equal.
    """
    seen: dict[str, list[list[dict]]] = {}
    kept: list[EventBase] = []
    for event in events:
        if isinstance(event, Task):
            media = seen.setdefault(event.prompt, [])
            if event.images in media:
                continue
            media.append(event.images)
        kept.append(event)
    return tuple(kept)
