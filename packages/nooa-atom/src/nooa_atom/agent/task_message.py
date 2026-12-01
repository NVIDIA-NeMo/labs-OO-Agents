# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Show the turn method's task text once, not at the start of every turn.

Atom runs one method (``handle``) once per turn on one transcript, so the
strategy would record the same task prompt every turn. This plugin for
``CodeActConfig.task_message`` records it only while it is not already there.
"""

from typing import Any

from nooa.events import Task


class TaskOnce:
    """Record a task prompt only when the transcript does not already hold it.

    The first turn records the full prompt. Later turns record none while that
    prompt is still in the transcript, word for word, and the full prompt
    again once it is gone (for example summarised away).
    """

    def get_text(self, call: Any, text: str, runtime: Any) -> str | None:
        manager = runtime.event_manager
        for tag in manager.keys():
            event = manager.get(tag)
            if isinstance(event, Task) and event.prompt == text:
                return None
        return text
