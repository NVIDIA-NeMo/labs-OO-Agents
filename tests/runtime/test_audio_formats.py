# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""#597 item 2 and review missed case: audio format names and URL audio."""

import pytest

from nooa.media import Audio
from nooa.media_inputs import audio_format_name
from nooa.runtime.media_capture import media_to_content_block


@pytest.mark.parametrize(
    "media_type,expected",
    [
        ("audio/mpeg", "mp3"),
        ("audio/mp3", "mp3"),
        ("audio/x-wav", "wav"),
        ("audio/wave", "wav"),
        ("audio/vnd.wave", "wav"),
        ("audio/wav", "wav"),
        ("audio/mp4", "mp4"),  # never relabelled as mp3: it is not a codec conversion
        ("audio/ogg", "ogg"),
    ],
)
def test_audio_mime_subtypes_map_to_provider_format_names(media_type, expected):
    assert audio_format_name(media_type) == expected
    block = media_to_content_block(Audio.from_bytes(b"RIFF", media_type=media_type))
    assert block["input_audio"]["format"] == expected


def test_mp3_and_wav_from_file_become_input_audio_blocks(tmp_path):
    for name in ("clip.mp3", "clip.wav"):
        path = tmp_path / name
        path.write_bytes(b"\x00" * 8)
        block = media_to_content_block(Audio.from_file(path))
        assert block["input_audio"]["format"] in {"mp3", "wav"}


def test_audio_from_a_data_url_becomes_an_input_audio_block():
    audio = Audio.from_url("data:audio/wav;base64,UklGRg==")
    block = media_to_content_block(audio)
    assert block["input_audio"] == {"data": "UklGRg==", "format": "wav"}
