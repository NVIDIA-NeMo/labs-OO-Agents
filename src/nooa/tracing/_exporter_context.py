# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thread-scoped callback guards and transparent public-exporter leases."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

_local = threading.local()


@contextmanager
def exporter_callback() -> Iterator[None]:
    """A callback may revoke routes, but must not join another callback's work."""
    depth = getattr(_local, "depth", 0)
    _local.depth = depth + 1
    try:
        yield
    finally:
        _local.depth = depth


def in_exporter_callback() -> bool:
    """Cover cross-selection and cross-provider synchronous callback cycles."""
    return bool(getattr(_local, "depth", 0))


@contextmanager
def exporter_lease(
    exporter: object, generation: int, checkpoint: int | None = None
) -> Iterator[None]:
    """Carry lifecycle metadata through an unchanged overridable public method."""
    previous = getattr(_local, "lease", None)
    _local.lease = (exporter, generation, checkpoint)
    try:
        yield
    finally:
        _local.lease = previous


def leased_generation(exporter: object) -> int | None:
    """Do not lend one exporter's captured admission to a different exporter."""
    lease = getattr(_local, "lease", None)
    return lease[1] if lease is not None and lease[0] is exporter else None


def leased_checkpoint(exporter: object) -> int | None:
    """None means a direct caller should capture its own current boundary."""
    lease = getattr(_local, "lease", None)
    return lease[2] if lease is not None and lease[0] is exporter else None
