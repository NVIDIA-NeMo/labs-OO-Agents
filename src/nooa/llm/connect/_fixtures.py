# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny generated attachments for the media checks; user files are never sent.

Each fixture has a known answer, so a check can tell an attachment the model
read from one it never saw: the images are solid red, the PDF shows the
single word MAPLE, the WAV holds two separate tones and the video shows red,
then blue. The MP3 is one second of silence. Images and video are stored as
bytes (generated locally; Apache-2.0 like this file); PNG, WAV, MP3 and PDF
are built here. No encoder, network access or extra dependency is needed.
"""

from __future__ import annotations

import base64
import io
import math
import struct
import wave
import zlib

from nooa.media import Audio, File, Image, Media, Video

__all__ = [
    "AUDIO_TYPES",
    "IMAGE_TYPES",
    "VIDEO_TYPES",
    "media_fixture",
    "mp3_fixture",
    "pdf_fixture",
    "png_fixture",
    "video_fixture",
    "wav_fixture",
]

IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
AUDIO_TYPES = ("audio/wav", "audio/mpeg")
VIDEO_TYPES = ("video/mp4",)

# 32x32 solid red images, saved with Pillow (JPEG quality 90, lossless WebP).
_JPEG = (
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4R"
    "DgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU"
    "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAgACADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAA"
    "AAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAk"
    "M2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKT"
    "lJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QA"
    "HwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdh"
    "cRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hp"
    "anN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk"
    "5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD50ooor8MP9UwooooAKKKKACiiigD/2Q=="
)
_GIF = "R0lGODdhIAAgAIEAAP8AAAAAAAAAAAAAACwAAAAAIAAgAEAINQABCBxIsKDBgwgTKlzIsKHDhxAjSpxIsaLFixgzatzIsaPHjyBDihxJsqTJkyhTqlzJUmRAADs="
_WEBP = "UklGRhwAAABXRUJQVlA4TA8AAAAvH8AHAAcQ/Y/+ByKi/wEA"
# Four 64x64 solid-colour frames at 4 fps, two red then two blue: H.264,
# yuv420p, MP4 with faststart, 1 second, no audio (FFmpeg with libx264).
_VIDEO = (
    "AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAANAbW9vdgAAAGxtdmhkAAAAAAAAAAAAAAAAAAAD6AAA"
    "A+gAAQAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAgAAAmt0cmFrAAAAXHRraGQAAAADAAAAAAAAAAAAAAABAAAAAAAAA+gAAAAAAAAAAAAA"
    "AAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAEAAAABAAAAAAAAkZWR0cwAAABxlbHN0"
    "AAAAAAAAAAEAAAPoAAAgAAABAAAAAAHjbWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAABAAAAAQABVxAAAAAAALWhk"
    "bHIAAAAAAAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAABjm1pbmYAAAAUdm1oZAAAAAEAAAAAAAAA"
    "AAAAACRkaW5mAAAAHGRyZWYAAAAAAAAAAQAAAAx1cmwgAAAAAQAAAU5zdGJsAAAArnN0c2QAAAAAAAAAAQAAAJ5h"
    "dmMxAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAEAAQABIAAAASAAAAAAAAAABFUxhdmM2Mi4xMS4xMDAgbGlieDI2"
    "NAAAAAAAAAAAAAAAGP//AAAANGF2Y0MBZAAK/+EAF2dkAAqs2UQmhAAAAwAEAAADACA8SJZYAQAGaOvjyyLA/fj4"
    "AAAAABRidHJ0AAAAAAAAGNgAAAAAAAAAGHN0dHMAAAAAAAAAAQAAAAQAABAAAAAAFHN0c3MAAAAAAAAAAQAAAAEA"
    "AAAYY3R0cwAAAAAAAAABAAAABAAAIAAAAAAcc3RzYwAAAAAAAAABAAAAAQAAAAQAAAABAAAAJHN0c3oAAAAAAAAA"
    "AAAAAAQAAALOAAAADgAAACwAAAATAAAAFHN0Y28AAAAAAAAAAQAAA3AAAABhdWR0YQAAAFltZXRhAAAAAAAAACFo"
    "ZGxyAAAAAAAAAABtZGlyYXBwbAAAAAAAAAAAAAAAACxpbHN0AAAAJKl0b28AAAAcZGF0YQAAAAEAAAAATGF2ZjYy"
    "LjMuMTAwAAAACGZyZWUAAAMjbWRhdAAAAp8GBf//m9xF6b3m2Ui3lizYINkj7u94MjY0IC0gY29yZSAxNjUgLSBI"
    "LjI2NC9NUEVHLTQgQVZDIGNvZGVjIC0gQ29weWxlZnQgMjAwMy0yMDI1IC0gaHR0cDovL3d3dy52aWRlb2xhbi5v"
    "cmcveDI2NC5odG1sIC0gb3B0aW9uczogY2FiYWM9MSByZWY9MyBkZWJsb2NrPTE6MDowIGFuYWx5c2U9MHgzOjB4"
    "MTEzIG1lPWhleCBzdWJtZT03IHBzeT0xIHBzeV9yZD0xLjAwOjAuMDAgbWl4ZWRfcmVmPTEgbWVfcmFuZ2U9MTYg"
    "Y2hyb21hX21lPTEgdHJlbGxpcz0xIDh4OGRjdD0xIGNxbT0wIGRlYWR6b25lPTIxLDExIGZhc3RfcHNraXA9MSBj"
    "aHJvbWFfcXBfb2Zmc2V0PS0yIHRocmVhZHM9MSBsb29rYWhlYWRfdGhyZWFkcz0xIHNsaWNlZF90aHJlYWRzPTAg"
    "bnI9MCBkZWNpbWF0ZT0xIGludGVybGFjZWQ9MCBibHVyYXlfY29tcGF0PTAgY29uc3RyYWluZWRfaW50cmE9MCBi"
    "ZnJhbWVzPTMgYl9weXJhbWlkPTIgYl9hZGFwdD0xIGJfYmlhcz0wIGRpcmVjdD0xIHdlaWdodGI9MSBvcGVuX2dv"
    "cD0wIHdlaWdodHA9MiBrZXlpbnQ9MjUwIGtleWludF9taW49NCBzY2VuZWN1dD00MCBpbnRyYV9yZWZyZXNoPTAg"
    "cmNfbG9va2FoZWFkPTQwIHJjPWNyZiBtYnRyZWU9MSBjcmY9MjMuMCBxY29tcD0wLjYwIHFwbWluPTAgcXBtYXg9"
    "NjkgcXBzdGVwPTQgaXBfcmF0aW89MS40MCBhcT0xOjEuMDAAgAAAACdliIQAEf/+5+P8CmsrEcS/TVAozem13Ki6"
    "Nce2KM2pLx924Q9sRn8AAAAKQZohbEEP/qpX3gAAAChBiJCAT//+6uP8yy2wFzYKpaojjX1uV1NPSEkTCFsv+B9b"
    "M0IF+5UZAAAAD0GaY0nhDyZTAgh//qpX3g=="
)


def png_fixture() -> bytes:
    """A valid 32x32 RGB PNG, entirely red."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 32) * 32))
        + chunk(b"IEND", b"")
    )


def wav_fixture() -> bytes:
    """Two separate 440 Hz tones, with silence before, between and after."""
    rate = 8000
    samples: list[int] = []
    for tone, duration in [(False, 0.2), (True, 0.3), (False, 0.3), (True, 0.3), (False, 0.2)]:
        samples.extend(
            int(12000 * math.sin(2 * math.pi * 440 * i / rate)) if tone else 0
            for i in range(round(rate * duration))
        )
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buffer.getvalue()


def mp3_fixture() -> bytes:
    """About one second of silence: 39 MPEG-1 Layer III frames, 128 kbit/s, 44.1 kHz, mono.

    Each frame is a header and zeros (no side info, no main data), which
    decoders read as silence.
    """
    header = bytes((0xFF, 0xFB, 0x90, 0xC0))
    frame = header + bytes(144 * 128_000 // 44_100 - len(header))
    return frame * 39


def pdf_fixture() -> bytes:
    """One valid PDF page with a single word, MAPLE, in Helvetica."""
    stream = b"BT /F1 36 Tf 40 100 Td (MAPLE) Tj ET\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"endstream",
    ]
    result = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(result))
        result += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    start = len(result)
    result += f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode()
    result += b"".join(f"{offset:010} 00000 n \n".encode() for offset in offsets[1:])
    return (
        result
        + f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    )


def video_fixture() -> bytes:
    """The bundled MP4: red for half a second, then blue."""
    return base64.b64decode(_VIDEO)


def _image(media_type: str) -> bytes:
    if media_type == "image/png":
        return png_fixture()
    stored = {"image/jpeg": _JPEG, "image/gif": _GIF, "image/webp": _WEBP}
    return base64.b64decode(stored[media_type])


def media_fixture(kind: str, media_type: str) -> Media:
    """The fixture of ``kind`` (``image``, ``pdf``, ``audio``, ``video``) as ``media_type``.

    Raises ValueError for a kind or type without a fixture.
    """
    if kind == "image" and media_type in IMAGE_TYPES:
        return Image.from_bytes(_image(media_type), media_type=media_type)
    if kind == "pdf" and media_type == "application/pdf":
        return File.from_bytes(pdf_fixture(), media_type=media_type)
    if kind == "audio" and media_type in AUDIO_TYPES:
        data = wav_fixture() if media_type == "audio/wav" else mp3_fixture()
        return Audio.from_bytes(data, media_type=media_type)
    if kind == "video" and media_type in VIDEO_TYPES:
        return Video.from_bytes(video_fixture(), media_type=media_type)
    raise ValueError(f"no {kind} fixture of type {media_type}")
