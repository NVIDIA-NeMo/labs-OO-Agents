# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A separate model call (a history summary) doesn't inherit the caller's prompt context."""

from __future__ import annotations

from nooa.context_blocks.scoped import _scoped_blocks_var
from nooa.runtime.actor import _decorator_context_var, without_inherited_prompt_context


def test_the_inherited_prompt_context_is_dropped_inside_and_back_after():
    decorator_token = _decorator_context_var.set({"note": "from the caller"})
    scoped_token = _scoped_blocks_var.set(("scoped",))  # pyright: ignore[reportArgumentType]
    try:
        with without_inherited_prompt_context():
            assert _decorator_context_var.get() is None
            assert _scoped_blocks_var.get() is None
        assert _decorator_context_var.get() == {"note": "from the caller"}
        assert _scoped_blocks_var.get() == ("scoped",)
    finally:
        _scoped_blocks_var.reset(scoped_token)
        _decorator_context_var.reset(decorator_token)
