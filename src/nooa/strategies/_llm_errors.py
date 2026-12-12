# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model failures that end a strategy's call instead of being retried by the strategy.

Retrying the same request cannot repair these: the ``LLM`` class already
retried what can be retried (rate limits, transient failures, timeouts), the
runtime already tried its one compaction for a context-window overflow (and
its registered recoveries, such as the media limit), and a request the
provider rejected (``BadRequest``) or media it refused (``MediaRejected``)
is rejected again.

``OutputLimit`` is not here: an adapter raises it only for a reply with an
output type cut off at the reply ceiling. The loop strategies send no output
type (they see a cut-off reply as ``finish_reason == "length"`` and ask again
in smaller steps), and Predict lets every model failure propagate.
"""

from nooa.llm import (
    AuthError,
    BadRequest,
    ConfigError,
    ContextExceeded,
    MediaRejected,
)
from nooa.unifiedllm import TERMINAL_LLM_ERRORS as _OLD_TERMINAL_LLM_ERRORS

__all__ = ["TERMINAL_LLM_ERRORS"]

TERMINAL_LLM_ERRORS: tuple[type[BaseException], ...] = (
    ContextExceeded,
    AuthError,
    ConfigError,
    BadRequest,
    MediaRejected,
    # TODO(remove-unifiedllm): the old client's terminal errors (reasoning replay, admission),
    # raised while agents still hold an old client.
    *_OLD_TERMINAL_LLM_ERRORS,
)
"""Failures a strategy does not retry: it ends the call and re-raises them."""
