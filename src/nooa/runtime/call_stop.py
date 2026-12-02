# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stop requests on running method calls: end a call at its next turn boundary.

A request names one running call by its generation id
(``BeforeTurn.generation_id``). The call's strategy checks it at its own
turn boundary, after the running cell has finished and its output is
recorded and before the next model call, and raises ``CancelledError``
there. A request addressed to an outer call is not passed to the methods it
calls: their generations differ, so a nested call runs on and the outer call
stops at its own next boundary.

Only ``CodeActStrategy`` checks for requests. A request on a call run by
another strategy has no effect and is dropped when the call ends.

The strategy raises the error itself because the call may run in a task of
its own (the agent's), not in the task that asked: cancelling the asker's
task at the boundary lands only after the model call has started.
"""

_running: set[str] = set()
_requests: set[str] = set()


def begin_call(generation_id: str) -> None:
    """Mark a call as running (the actor, when it starts a strategy call)."""
    _running.add(generation_id)


def end_call(generation_id: str) -> None:
    """Mark a call as ended and drop a request it never reached."""
    _running.discard(generation_id)
    _requests.discard(generation_id)


def request_stop(generation_id: str) -> bool:
    """Ask a running call to stop at its next turn boundary.

    Returns ``False``, and records nothing, when no call with this id is running.
    """
    if generation_id not in _running:
        return False
    _requests.add(generation_id)
    return True


def withdraw_stop(generation_id: str) -> bool:
    """Take back a request the call has not acted on; return whether one was pending."""
    if generation_id in _requests:
        _requests.discard(generation_id)
        return True
    return False


def stop_requested(generation_id: str | None) -> bool:
    """Whether the call with this generation id has a pending stop request."""
    return generation_id is not None and generation_id in _requests
