# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Media capture for CodeAct execution via show().

Uses a ContextVar-based collector (same pattern as stdout/stderr capture)
to accumulate multimodal content blocks during execute_python() calls.

All content blocks follow LiteLLM's format conventions:
- Images:  {"type": "image_url", "image_url": {"url": ..., "format": ...}}
- Audio:   {"type": "input_audio", "input_audio": {"data": ..., "format": ...}}
- Video:   {"type": "video_url", "video_url": {"url": ...}}
- Files:   {"type": "file", "file": {"file_data": "data:...;base64,...", "filename": ...}}

LiteLLM automatically converts these to provider-native formats.
See: https://docs.litellm.ai/docs/completion/vision
"""

import base64
import contextlib
import contextvars
import io
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from typing import Any


class _MediaBuffer:
    """Bounded collector of media content blocks captured by ``show()``.

    Same self-enforcing principle as the stdout capture stream (the cap
    lives with the buffer), but signals overflow via a ``bool`` return from
    :meth:`append` rather than by silently truncating the payload —
    media blocks are atomic and cannot be partially kept.

    ``ActorRuntime`` constructs one per ``execute_python`` cell from
    ``MediaCaptureConfig.max_attachments_per_execution``.
    """

    def __init__(
        self,
        max_attachments: int,
        *,
        accepts_write: Callable[[], bool] | None = None,
        write_lock: Any = None,
    ):
        self._accepts_write = accepts_write
        self._write_lock = write_lock
        self.blocks: list[dict[str, Any]] = []
        self.max_attachments = max_attachments

    def append(self, block: dict[str, Any]) -> bool:
        """Append ``block``; False means full or the optional owner lease closed."""
        with self._write_lock if self._write_lock is not None else nullcontext():
            if self._accepts_write is not None and not self._accepts_write():
                return False
            if len(self.blocks) >= self.max_attachments:
                return False
            self.blocks.append(block)
            return True


# Task-local media buffer for async-safe capture.
_media_buffer_var: contextvars.ContextVar[_MediaBuffer | None] = contextvars.ContextVar(
    "media_buffer", default=None
)


@contextlib.contextmanager
def capture_media(
    buffer: _MediaBuffer | None = None, *, max_attachments: int = 100
) -> Iterator[_MediaBuffer]:
    """Context manager to capture media blocks produced by show() calls.

    Sets the task-local media buffer for the duration of the block and resets
    it upon exit.
    """
    buf = buffer if buffer is not None else _MediaBuffer(max_attachments=max_attachments)
    token = _media_buffer_var.set(buf)
    try:
        yield buf
    finally:
        _media_buffer_var.reset(token)


def media_to_content_block(media: Any) -> dict[str, Any]:
    """Convert a Media object to a LiteLLM-compatible content block.

    Uses LiteLLM's universal formats. Provider-specific conversion
    (e.g. Anthropic image source format) is handled by LiteLLM.
    See: https://docs.litellm.ai/docs/completion/vision
    """
    from nooa.media import Audio, File, Image, Media, Video

    if not isinstance(media, Media):
        raise TypeError(f"Expected Media (Image/Audio/Video/File), got {type(media).__name__}")

    if isinstance(media, Image):
        image_url_dict: dict[str, Any] = {"url": media.data_url}
        # Add format hint — used by Anthropic/Bedrock/Vertex AI, ignored by OpenAI
        if media.media_type and media.media_type != "application/octet-stream":
            image_url_dict["format"] = media.media_type
        # Merge vendor metadata (e.g. detail="high" for OpenAI)
        if media.vendor_metadata:
            image_url_dict.update(media.vendor_metadata)
        return {"type": "image_url", "image_url": image_url_dict}

    if isinstance(media, Audio):
        # LiteLLM input_audio format: {"type": "input_audio", "input_audio": {"data": base64, "format": "wav"}}
        # OpenAI takes only "wav"/"mp3": audio/mpeg is "mp3", audio/x-wav "wav".
        # Other formats keep their subtype; the request filter replaces them
        # (and an Audio.from_url clip, whose data is a URL) with a note.
        from nooa.media_inputs import audio_format_name

        fmt = audio_format_name(media.media_type) if media.media_type else "wav"
        return {
            "type": "input_audio",
            "input_audio": {"data": media._base64_data(), "format": fmt},
        }

    if isinstance(media, Video):
        # LiteLLM video_url format: {"type": "video_url", "video_url": {"url": ...}}
        video_url_dict: dict[str, Any] = {"url": media.data_url}
        if media.vendor_metadata:
            video_url_dict.update(media.vendor_metadata)
        return {"type": "video_url", "video_url": video_url_dict}

    if isinstance(media, File):
        # LiteLLM file format
        return {
            "type": "file",
            "file": {
                "file_data": media.data_url,
                "filename": "attachment",
                **({"format": media.media_type} if media.media_type else {}),
            },
        }

    # Generic fallback for unknown Media subclasses
    return {"type": "image_url", "image_url": {"url": media.data_url}}


# Keys of an image_url/video_url node that the media constructor takes itself:
# never passed again as vendor metadata.
_OWN_KEYS = ("url", "format", "media_type")


def content_block_to_media(block: Any) -> Any:
    """Turn a stored LiteLLM content block back into a ``nooa.media`` object.

    The inverse of :func:`media_to_content_block`, used when stored events
    (which keep media as these blocks) are rendered for ``nooa.llm``:
    ``image_url`` -> ``Image``, ``input_audio`` -> ``Audio``, ``video_url`` ->
    ``Video`` and ``file`` -> ``File``. Keys other than the URL and the type
    hint (such as ``detail``) come back as ``vendor_metadata``. A ``text``
    block gives its text. Any other block gives a short note in its place,
    so a stored session always renders.
    """
    from nooa.media import Audio, File, Image, Media, Video, _url_media_type

    if isinstance(block, Media):
        return block
    if not isinstance(block, dict):
        return f"[attachment that can't be shown: {type(block).__name__}]"
    kind = block.get("type")
    if kind == "text" and isinstance(block.get("text"), str):
        return block["text"]
    if kind == "image_url":
        node = block.get("image_url")
        if isinstance(node, str):
            return Image.from_url(node)
        if isinstance(node, dict) and isinstance(node.get("url"), str):
            extra = {k: v for k, v in node.items() if k not in _OWN_KEYS}
            hint = node.get("format")
            return Image.from_url(
                node["url"], media_type=hint if isinstance(hint, str) else None, **extra
            )
    if kind == "input_audio":
        node = block.get("input_audio")
        if isinstance(node, dict) and isinstance(node.get("data"), str):
            data = node["data"]
            hint = node.get("format")
            fmt = hint if isinstance(hint, str) and hint else "wav"
            media_type = {"mp3": "audio/mpeg", "wav": "audio/wav"}.get(fmt, f"audio/{fmt}")
            if data[:5].lower() == "data:" or "://" in data[:16]:
                return Audio.from_url(data, media_type=media_type)
            return Audio(data_url=f"data:{media_type};base64,{data}", media_type=media_type)
    if kind == "video_url":
        node = block.get("video_url")
        if isinstance(node, str):
            node = {"url": node}
        if isinstance(node, dict) and isinstance(node.get("url"), str):
            url = node["url"]
            extra = {k: v for k, v in node.items() if k not in _OWN_KEYS}
            hint = node.get("format")
            # The stored hint, else the type the URL names (data: type or extension).
            declared = hint if isinstance(hint, str) and hint else _url_media_type(url, "video/")
            return Video.from_url(url, media_type=declared or "video/mp4", **extra)
    if kind == "file":
        node = block.get("file")
        if isinstance(node, dict) and isinstance(node.get("file_data"), str):
            url = node["file_data"]
            hint = node.get("format")
            media_type = hint if isinstance(hint, str) and hint else _data_url_type(url)
            return File.from_url(url, media_type=media_type or "application/pdf")
    return f"[attachment that can't be shown: {kind or 'unknown'} block]"


def _data_url_type(url: str) -> str:
    """The media type a ``data:`` URL declares, or ``""``."""
    if url[:5].lower() != "data:":
        return ""
    return url[5:].split(",", 1)[0].split(";", 1)[0].strip().lower()


# Backward-compatible alias
image_to_content_block = media_to_content_block


def show(obj: Any) -> None:
    """Display an image, audio clip, video, or file so you can see/hear it.

    Call show() on any Image, Audio, Video, or File object to perceive its contents.
    Also accepts PIL images and matplotlib figures (auto-converted to PNG).
    If the current model cannot take this kind of media, it is replaced by a
    short note when the next request is sent. Images should be PNG, JPEG, GIF or
    WebP (the formats the common model APIs accept); others (such as SVG) are
    replaced by a note asking for a conversion, and show() says so at once.
    """
    from nooa.media import Media

    block: dict[str, Any]
    if isinstance(obj, Media):
        block = media_to_content_block(obj)
    else:
        converted = _try_auto_convert(obj)
        if converted is None:
            raise TypeError(
                f"show() expects Image, Audio, Video, File, PIL.Image, or matplotlib Figure, "
                f"got {type(obj).__name__}"
            )
        block = converted

    buf = _media_buffer_var.get()
    if buf is not None:
        if not buf.append(block):
            print(f"[show() limit reached ({buf.max_attachments}), attachment not added]")
            return
        warning = _unsendable_warning(block)
        if warning:
            print(f"[attached: {obj}, but {warning}]")
        else:
            print(f"[shown: {obj}]")
    else:
        print(f"[show() called outside execution context, not captured: {obj}]")


def _unsendable_warning(block: dict[str, Any]) -> str:
    """Why an attached block cannot reach the model, or "" (it may still be refused later).

    Uses the same check as the request filter, which replaces such a block
    with a note on every request; ``show()`` still keeps the block in history.
    The audio format check is the strictest route's (OpenAI ``input_audio``);
    other routes, such as Gemini, may still receive the clip.
    """
    from nooa.media_inputs import attachment_kind
    from nooa.unifiedllm.media_inputs import unsendable_audio, unsendable_image_type

    kind = attachment_kind(block)
    if kind == "image":
        bad = unsendable_image_type(block)
        if bad:
            label = {"image/svg+xml": "SVG"}.get(bad, bad)
            return (
                f"{label} images cannot be sent to the model; convert it to PNG "
                "(for example render the SVG) and show that instead"
            )
    if kind == "file" and block.get("type") == "image_url":
        return "its image type is unknown, so it cannot be sent; save it as PNG and show that"
    if kind == "audio":
        reason = unsendable_audio(block)
        if reason == "url":
            return "audio given as a URL cannot be sent; use Audio.from_file or Audio.from_bytes"
        if reason:
            return (
                f"{reason} audio cannot be sent on OpenAI-style audio routes (WAV and MP3 "
                "only); convert it to WAV or MP3 unless the model takes it inline"
            )
    return ""


def _try_auto_convert(obj: Any) -> dict[str, Any] | None:
    """Try to convert a non-Media object to a content block.

    Supports PIL.Image.Image and matplotlib.figure.Figure via lazy imports.
    Returns None if the object is not a recognized type.
    """
    block = _try_pil_to_content_block(obj)
    if block is not None:
        return block
    return _try_matplotlib_to_content_block(obj)


# Alias used by tests covering line 113 (the try_auto_convert return path).
_to_content_block = _try_auto_convert


def _try_pil_to_content_block(obj: Any) -> dict[str, Any] | None:
    """Convert a PIL Image to an image_url content block, or None."""
    try:
        from PIL import Image as PILImage  # type: ignore[import-not-found]

        if isinstance(obj, PILImage.Image):
            buf = io.BytesIO()
            obj.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "format": "image/png"},
            }
    except ImportError:
        pass
    return None


def _try_matplotlib_to_content_block(obj: Any) -> dict[str, Any] | None:
    """Convert a matplotlib Figure to an image_url content block, or None."""
    try:
        from matplotlib.figure import Figure  # type: ignore[import-not-found]

        if isinstance(obj, Figure):
            buf = io.BytesIO()
            obj.savefig(buf, format="png", bbox_inches="tight")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "format": "image/png"},
            }
    except ImportError:
        pass
    return None
