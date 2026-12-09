# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolate the fork diagnostic from unrelated pytest background workers."""

import threading
from unittest.mock import patch

from nooa._platform import require_posix
from nooa.tracing._litellm_journal import _PENDING_THREADS, _post_json, flush_pending


def main() -> None:
    """A child owns no copy of the parent's one deliberately paused HTTP worker."""
    require_posix("HTTP journal completion process-isolation test")
    import os
    import signal

    entered, release = threading.Event(), threading.Event()

    class Response:
        status = 200

        def __enter__(self):
            """Provide the response protocol without any network connection."""
            return self

        def __exit__(self, *args):
            """There is no physical response to close."""

    def send(*args, **kwargs):
        """Hold the only pending worker outside all admission/registry locks."""
        entered.set()
        assert release.wait(timeout=10)
        return Response()

    with patch("nooa.tracing._litellm_journal.urllib.request.urlopen", send):
        post = _post_json("http://parent.invalid/v1/journal/calls", {})
        assert entered.wait(timeout=5)
        try:
            assert _PENDING_THREADS == {post}
            child = os.fork()
            if child == 0:
                signal.alarm(3)
                os._exit(0 if flush_pending(timeout=0.02) else 1)
            _, status = os.waitpid(child, 0)
            assert os.waitstatus_to_exitcode(status) == 0
            assert post in _PENDING_THREADS
            assert flush_pending(timeout=0) is False
        finally:
            release.set()
            assert flush_pending(timeout=5) is True
    print("process-local pending ownership preserved")


if __name__ == "__main__":
    main()
