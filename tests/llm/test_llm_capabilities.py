# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capabilities: defaults, validation and the standard keys."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nooa.llm import Capabilities, MediaSupport


def test_unknown_means_not_supported():
    caps = Capabilities()
    assert caps.tools is False
    assert caps.media_output == ()
    assert dict(caps.media) == {}
    assert all(caps.media_support(t) is None for t in ("image", "image/png", "application/pdf"))
    assert caps.context_window is None
    assert caps.max_output_tokens is None
    assert caps.reasoning_levels == ()


def test_standard_keys_only():
    assert set(Capabilities.model_fields) == {
        "tools",
        "media",
        "media_output",
        "context_window",
        "max_output_tokens",
        "reasoning_levels",
    }
    assert set(MediaSupport.model_fields) == {"inline", "url"}
    with pytest.raises(ValidationError):
        Capabilities(vision=True)


def test_reads_a_capabilities_block():
    block = {
        "context_window": 400000,
        "max_output_tokens": 128000,
        "tools": True,
        "media_output": ["image", "audio"],
        "reasoning_levels": ["minimal", "low", "medium", "high"],
        "media": {
            "image/png": {"inline": True, "url": True},
            "Image/JPG": {},
            "application/pdf": {"inline": True, "url": False},
        },
    }
    caps = Capabilities.model_validate(block)
    assert dict(caps.media) == {
        "image/png": MediaSupport(url=True),
        "image/jpeg": MediaSupport(),
        "application/pdf": MediaSupport(),
    }
    assert caps.reasoning_levels == ("minimal", "low", "medium", "high")
    assert caps.media_output == ("image", "audio")
    assert Capabilities.model_validate(caps.model_dump()) == caps


def test_media_support_matches_the_exact_type_then_the_kind():
    caps = Capabilities(
        media={
            "image/*": MediaSupport(),
            "image/png": MediaSupport(inline=False, url=True),
            "audio/wav": MediaSupport(),
        }
    )
    assert caps.media_support("image/png") == MediaSupport(inline=False, url=True)
    assert caps.media_support("IMAGE/GIF") == MediaSupport()
    assert caps.media_support("image/png; charset=binary") == MediaSupport(inline=False, url=True)
    assert caps.media_support("audio/wav") == MediaSupport()
    assert caps.media_support("audio/mpeg") is None
    assert caps.media_support("application/pdf") is None
    assert caps.media_support("video") is None


def test_a_kind_alone_matches_any_type_of_that_kind():
    caps = Capabilities(
        media={"audio/wav": MediaSupport(), "audio/mpeg": MediaSupport(inline=False, url=True)}
    )
    assert caps.media_support("audio") == MediaSupport(inline=True, url=True)
    assert caps.media_support("image") is None


def test_frozen_and_checked():
    caps = Capabilities(tools=True)
    with pytest.raises(ValidationError):
        caps.tools = False
    with pytest.raises(ValidationError):
        MediaSupport(inline=False, url=False)
    with pytest.raises(ValidationError):
        MediaSupport(mime_types=("image/png",))
    with pytest.raises(ValidationError):
        Capabilities(context_window=0)
    with pytest.raises(ValidationError):
        Capabilities(media_output=("pdf",))
    with pytest.raises(ValidationError, match="more than once"):
        Capabilities(media_output=("image", "image"))
    with pytest.raises(ValidationError, match="more than once"):
        Capabilities(media={"image/jpg": {}, "image/jpeg": {}})
    for key in ("image", "pdf", "*/*", "image/", "image/png/x"):
        with pytest.raises(ValidationError, match="not a MIME type"):
            Capabilities(media={key: {}})
    with pytest.raises(ValidationError):
        Capabilities(structured_output=("json_schema",))
