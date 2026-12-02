# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stop requests on running method calls: end a call at its next turn boundary.

A request names one call by its generation id (``BeforeTurn.generation_id``).
The call's strategy checks it at its own turn boundary, after the running
cell has finished and its output is recorded and before the next model call,
and raises ``CancelledError`` there. A request addressed to an outer call
is not passed to the methods it calls: their generations differ, so a nested
call runs on and the outer call stops at its own next boundary.

The strategy raises the error itself because the call may run in a task of
its own (the agent's), not in the task that asked: cancelling the asker's
task at the boundary lands only after the model call has started.
"""

_requests: set[str] = set()


def request_stop(generation_id: str) -> None:
    """Ask the call with this generation id to stop at its next turn boundary."""
    _requests.add(generation_id)


def withdraw_stop(generation_id: str) -> bool:
    """Take back a request the call has not acted on; return whether one was pending."""
    if generation_id in _requests:
        _requests.discard(generation_id)
        return True
    return False


def stop_requested(generation_id: str | None) -> bool:
    """Whether the call with this generation id has a pending stop request."""
    return generation_id is not None and generation_id in _requests
