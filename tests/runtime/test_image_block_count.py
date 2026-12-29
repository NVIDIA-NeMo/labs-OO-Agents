# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The image count used for provider image limits counts only images that are sent."""

from nooa.llm import Capabilities, MediaSupport
from nooa.runtime.media_recovery import image_block_count

PNG = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBO"}}
SVG = {"type": "image", "source": {"type": "base64", "media_type": "image/svg+xml", "data": "PHN2"}}


class _Event:
    def __init__(self, images):
        self.images = images


def test_image_block_count_counts_only_images_that_are_sent():
    png_url = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBO"}}
    svg_url = {"type": "image_url", "image_url": {"url": "data:image/svg+xml;base64,PHN2"}}
    unknown = {"type": "image_url", "image_url": {"url": "data:application/octet-stream;base64,AA"}}
    input_image = {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/"}
    event = _Event([png_url, svg_url, unknown, input_image, PNG, SVG])

    assert image_block_count(event) == 5
    png_only = Capabilities(media_input={"image/png": MediaSupport(), "image/jpeg": MediaSupport()})
    assert image_block_count(event, png_only) == 4
    assert image_block_count(event, Capabilities()) == 3
