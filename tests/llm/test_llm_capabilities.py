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
    assert dict(caps.media_input) == {}
    assert all(caps.media_support(t) is None for t in ("image", "image/png", "application/pdf"))
    assert caps.context_window is None
    assert caps.max_output_tokens is None
    assert caps.reasoning_levels == ()


def test_standard_keys_only():
    assert set(Capabilities.model_fields) == {
        "tools",
        "media_input",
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
        "media_output": ["image/*", "Audio/MPEG", "image/jpg"],
        "reasoning_levels": ["minimal", "low", "medium", "high"],
        "media_input": {
            "image/png": {"inline": True, "url": True},
            "Image/JPG": {},
            "application/pdf": {"inline": True, "url": False},
        },
    }
    caps = Capabilities.model_validate(block)
    assert dict(caps.media_input) == {
        "image/png": MediaSupport(url=True),
        "image/jpeg": MediaSupport(),
        "application/pdf": MediaSupport(),
    }
    assert caps.reasoning_levels == ("minimal", "low", "medium", "high")
    assert caps.media_output == ("image/*", "audio/mpeg", "image/jpeg")
    assert Capabilities.model_validate(caps.model_dump()) == caps


def test_media_support_matches_the_exact_type_then_the_kind():
    caps = Capabilities(
        media_input={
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
        media_input={
            "audio/wav": MediaSupport(),
            "audio/mpeg": MediaSupport(inline=False, url=True),
        }
    )
    assert caps.media_support("audio") == MediaSupport(inline=True, url=True)
    assert caps.media_support("image") is None


def test_produces_matches_the_exact_type_then_the_kind():
    caps = Capabilities(media_output=("image/png", "audio/*"))
    assert caps.produces("image/png")
    assert caps.produces("IMAGE/PNG; charset=binary")
    assert not caps.produces("image/jpeg")
    assert caps.produces("audio/wav")
    assert caps.produces("audio/mpeg")
    assert not caps.produces("video/mp4")
    assert Capabilities(media_output=("image/jpg",)).produces("image/jpeg")


def test_produces_a_kind_alone_matches_any_type_of_that_kind():
    caps = Capabilities(media_output=("image/png", "audio/*"))
    assert caps.produces("image")
    assert caps.produces("audio")
    assert not caps.produces("video")
    assert not Capabilities().produces("image")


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
    with pytest.raises(ValidationError, match="more than once"):
        Capabilities(media_output=("image/*", "IMAGE/*"))
    with pytest.raises(ValidationError, match="more than once"):
        Capabilities(media_output=("image/jpg", "image/jpeg"))
    with pytest.raises(ValidationError, match="more than once"):
        Capabilities(media_input={"image/jpg": {}, "image/jpeg": {}})
    for key in ("image", "pdf", "*/*", "image/", "image/png/x"):
        with pytest.raises(ValidationError, match="media_input key .* not a MIME type"):
            Capabilities(media_input={key: {}})
        with pytest.raises(ValidationError, match="media_output key .* not a MIME type"):
            Capabilities(media_output=(key,))
    with pytest.raises(ValidationError):
        Capabilities(media={"image/png": {}})
    with pytest.raises(ValidationError):
        Capabilities(structured_output=("json_schema",))
