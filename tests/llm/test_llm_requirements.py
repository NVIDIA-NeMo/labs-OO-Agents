# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Requirements: Need flags, number limits and the check at load."""

from __future__ import annotations

import pytest

from nooa.llm import Capabilities, LLMFailure, Need, Requirements
from nooa.llm.requirements import check_requirements, missing_requirements

IMAGE = {"image": {"mime_types": ["image/png"]}}


def caps(**fields) -> Capabilities:
    return Capabilities.model_validate(fields)


def test_flags_are_the_design_set():
    assert [flag.name for flag in Need] == ["IMAGES", "PDFS", "AUDIO", "VIDEO", "TOOLS"]
    combined = Need.IMAGES | Need.TOOLS
    assert Need.IMAGES in combined and Need.PDFS not in combined


def test_default_requires_nothing():
    assert Requirements() == Requirements(Need(0), min_context=None)
    check_requirements(None, Capabilities())
    check_requirements(Requirements(), Capabilities())
    check_requirements(Need(0), Capabilities())


def test_requirements_validate():
    with pytest.raises(TypeError):
        Requirements(4)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Requirements(min_context=0)
    with pytest.raises(TypeError):
        check_requirements("images", Capabilities())  # type: ignore[arg-type]


def test_met_requirements_pass():
    full = caps(
        tools=True,
        context_window=200_000,
        media={"image": {}, "pdf": {}, "audio": {}, "video": {}},
    )
    check_requirements(
        Requirements(Need.IMAGES | Need.PDFS | Need.AUDIO | Need.VIDEO | Need.TOOLS, 128_000),
        full,
    )


def test_one_missing_capability_is_named():
    with pytest.raises(LLMFailure) as info:
        check_requirements(Need.IMAGES, caps(tools=True), alias="text-only")
    assert info.value.kind == "config"
    assert info.value.message == "model 'text-only' lacks what is required: images"


def test_every_missing_capability_is_named():
    require = Requirements(Need.IMAGES | Need.PDFS | Need.TOOLS | Need.VIDEO, min_context=128_000)
    with pytest.raises(LLMFailure) as info:
        check_requirements(require, caps(media=IMAGE, context_window=32_000))
    message = info.value.message
    assert message.startswith("the model lacks what is required: ")
    assert "PDFs" in message and "video" in message and "tools" in message
    assert "images" not in message
    assert "a context window of at least 128000 tokens (it has 32000)" in message


def test_unknown_context_window_does_not_meet_min_context():
    assert missing_requirements(Requirements(min_context=8000), Capabilities()) == [
        "a context window of at least 8000 tokens (the window is unknown)"
    ]
    assert missing_requirements(Requirements(min_context=8000), caps(context_window=8000)) == []
