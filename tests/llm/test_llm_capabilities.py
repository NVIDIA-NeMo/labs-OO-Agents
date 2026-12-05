# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capabilities: defaults, validation and the standard keys."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nooa.llm import Capabilities, MediaCapabilities, MediaSupport


def test_unknown_means_not_supported():
    caps = Capabilities()
    assert caps.tools is False
    assert caps.structured_output == ()
    assert all(caps.media.get(kind) is None for kind in ("image", "pdf", "audio", "video"))
    assert caps.context_window is None
    assert caps.max_output_tokens is None
    assert caps.reasoning_levels == ()


def test_standard_keys_only():
    assert set(Capabilities.model_fields) == {
        "tools",
        "structured_output",
        "media",
        "context_window",
        "max_output_tokens",
        "reasoning_levels",
    }
    assert set(MediaCapabilities.model_fields) == {"image", "pdf", "audio", "video"}
    with pytest.raises(ValidationError):
        Capabilities(vision=True)


def test_reads_a_capabilities_block():
    block = {
        "context_window": 400000,
        "max_output_tokens": 128000,
        "tools": True,
        "structured_output": ["json_schema"],
        "reasoning_levels": ["minimal", "low", "medium", "high"],
        "media": {
            "image": {
                "mime_types": ["image/png", "image/jpeg"],
                "inline": True,
                "url": True,
            },
            "pdf": {"inline": True, "url": False},
        },
    }
    caps = Capabilities.model_validate(block)
    assert caps.media.image == MediaSupport(mime_types=("image/png", "image/jpeg"), url=True)
    assert caps.media.pdf == MediaSupport(inline=True, url=False)
    assert caps.media.audio is None
    assert caps.reasoning_levels == ("minimal", "low", "medium", "high")
    assert Capabilities.model_validate(caps.model_dump()) == caps


def test_frozen_and_checked():
    caps = Capabilities(tools=True)
    with pytest.raises(ValidationError):
        caps.tools = False
    with pytest.raises(ValidationError):
        MediaSupport(inline=False, url=False)
    with pytest.raises(ValidationError):
        Capabilities(context_window=0)
