# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Requirements: Need flags, number limits and the check at load."""

from __future__ import annotations

import pytest

from nooa.llm import Capabilities, ConfigError, ModelError, Need, Requirements
from nooa.llm.requirements import check_requirements, missing_requirements

IMAGE = {"image/png": {}}


def caps(**fields) -> Capabilities:
    return Capabilities.model_validate(fields)


def test_flags_are_the_design_set():
    assert [flag.name for flag in Need] == [
        "IMAGES",
        "PDFS",
        "AUDIO",
        "VIDEO",
        "TOOLS",
        "IMAGE_OUTPUT",
        "AUDIO_OUTPUT",
        "VIDEO_OUTPUT",
    ]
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
        media_input={"image/*": {}, "application/pdf": {}, "audio/wav": {}, "video/*": {}},
    )
    check_requirements(
        Requirements(Need.IMAGES | Need.PDFS | Need.AUDIO | Need.VIDEO | Need.TOOLS, 128_000),
        full,
    )


def test_one_missing_capability_is_named():
    with pytest.raises(ModelError) as info:
        check_requirements(Need.IMAGES, caps(tools=True), alias="text-only")
    assert type(info.value) is ConfigError
    assert info.value.message == "model 'text-only' lacks what is required: images"


def test_the_message_names_who_needs_the_model():
    with pytest.raises(ConfigError) as info:
        check_requirements(Need.IMAGES, caps(), alias="gpt-5", needed_by="agent Researcher")
    assert info.value.message == "model 'gpt-5' for agent Researcher lacks what is required: images"


def test_every_missing_capability_is_named():
    require = Requirements(Need.IMAGES | Need.PDFS | Need.TOOLS | Need.VIDEO, min_context=128_000)
    with pytest.raises(ModelError) as info:
        check_requirements(require, caps(media_input=IMAGE, context_window=32_000))
    message = info.value.message
    assert message.startswith("the model lacks what is required: ")
    assert "PDFs" in message and "video" in message and "tools" in message
    assert "images" not in message
    assert "a context window of at least 128000 tokens (it has 32000)" in message


def test_media_needs_are_met_by_any_type_of_their_kind():
    assert missing_requirements(Need.IMAGES, caps(media_input={"image/webp": {}})) == []
    assert missing_requirements(Need.IMAGES, caps(media_input={"image/*": {}})) == []
    assert missing_requirements(Need.AUDIO, caps(media_input={"audio/mpeg": {}})) == []
    only_pdf = caps(media_input={"application/pdf": {}})
    assert missing_requirements(Need.IMAGES | Need.PDFS, only_pdf) == ["images"]
    assert missing_requirements(Need.PDFS, caps(media_input={"application/json": {}})) == ["PDFs"]


def test_media_output_needs_are_read_from_media_output():
    require = Need.IMAGE_OUTPUT | Need.AUDIO_OUTPUT | Need.VIDEO_OUTPUT
    assert missing_requirements(require, caps(media_output=["audio/mpeg"])) == [
        "image output",
        "video output",
    ]
    check_requirements(require, caps(media_output=["image/png", "audio/*", "video/mp4"]))
    # Taking images in is not producing them.
    assert missing_requirements(Need.IMAGE_OUTPUT, caps(media_input=IMAGE)) == ["image output"]


def test_unknown_context_window_does_not_meet_min_context():
    assert missing_requirements(Requirements(min_context=8000), Capabilities()) == [
        "a context window of at least 8000 tokens (the window is unknown)"
    ]
    assert missing_requirements(Requirements(min_context=8000), caps(context_window=8000)) == []
