# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Media types for multimodal agent interactions.

Provides media classes for passing rich content (images, audio, video, files)
to LLMs via the show() builtin in CodeAct or as parameters to generation methods.

Media classes are LLM-agnostic — they store raw data and metadata.
Conversion to LLM-specific content blocks happens in runtime/media_capture.py.
"""

import base64
import hashlib
import mimetypes
from pathlib import Path


def sniff_image_type(data: bytes) -> str:
    """The image type the first bytes of ``data`` show (PNG, JPEG, GIF, WebP, SVG), else ""."""
    head = data[:1024]
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    text = head.lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if text.startswith(b"<svg") or (
        (text.startswith(b"<?xml") or text.startswith(b"<!doctype svg")) and b"<svg" in text
    ):
        return "image/svg+xml"
    return ""


def _url_media_type(url: str, prefix: str) -> str:
    """The MIME type a URL names (``data:`` type or file extension) if it starts with ``prefix``, else ""."""
    from urllib.parse import urlsplit

    if url[:5].lower() == "data:":
        # Read only the header: slicing or splitting the whole URL copies the payload.
        end = url.find(",", 5)
        header = url[5:end] if end >= 0 else url[5:]
        declared = header.split(";", 1)[0].strip().lower()
        return declared if declared.startswith(prefix) else ""
    mime, _ = mimetypes.guess_type(urlsplit(url).path)
    return mime if mime and mime.startswith(prefix) else ""


class Media:
    """Base class for all media attachments.

    Stores raw data (as a data URL or regular URL) plus MIME type.
    Subclasses define the modality (image, audio, video, file) which determines
    how the content block is rendered for the LLM.

    Use the subclasses directly: Image, Audio, Video, File.
    """

    __slots__ = ("_data_url", "_media_type", "_vendor_metadata")

    # Subclasses override this
    _modality: str = "unknown"

    def __init__(
        self,
        data_url: str,
        media_type: str,
        vendor_metadata: dict[str, object] | None = None,
    ):
        self._data_url = data_url
        self._media_type = media_type
        self._vendor_metadata = vendor_metadata or {}

    @property
    def data_url(self) -> str:
        """The data URL or regular URL for this media."""
        return self._data_url

    @property
    def media_type(self) -> str:
        """MIME type (e.g. 'image/png', 'audio/wav', 'application/pdf')."""
        return self._media_type

    @property
    def modality(self) -> str:
        """Modality: 'image', 'audio', 'video', or 'file'."""
        return self._modality

    @property
    def vendor_metadata(self) -> dict[str, object]:
        """Provider-specific hints (e.g. ``{"detail": "high"}`` for OpenAI images)."""
        return self._vendor_metadata

    @classmethod
    def from_file(cls, path: str | Path, **vendor_metadata: object) -> "Media":
        """Load media from a file path."""
        p = Path(path)
        data = p.read_bytes()
        mime, _ = mimetypes.guess_type(str(p))
        media_type = mime or "application/octet-stream"
        return cls.from_bytes(data, media_type=media_type, **vendor_metadata)

    @classmethod
    def from_bytes(cls, data: bytes, *, media_type: str, **vendor_metadata: object) -> "Media":
        """Create media from raw bytes with explicit media type."""
        b64 = base64.b64encode(data).decode("ascii")
        data_url = f"data:{media_type};base64,{b64}"
        return cls(
            data_url=data_url, media_type=media_type, vendor_metadata=vendor_metadata or None
        )

    @classmethod
    def from_url(cls, url: str, *, media_type: str = "", **vendor_metadata: object) -> "Media":
        """Create media from a URL (no download — URL is passed directly to the LLM)."""
        return cls(data_url=url, media_type=media_type, vendor_metadata=vendor_metadata or None)

    def _base64_data(self) -> str:
        """Extract raw base64 data from a data URL."""
        if self._data_url.startswith("data:"):
            return self._data_url.split(",", 1)[1]
        return self._data_url

    def base64_data(self) -> str:
        """The base64 payload of inline content (a ``data:...;base64,`` URL).

        Raises ``ValueError`` for a link or a data URL that is not base64.
        """
        header, comma, data = self._data_url.partition(",")
        if not (comma and header[:5].lower() == "data:" and header.lower().endswith(";base64")):
            raise ValueError(f"{type(self).__name__} content is not an inline base64 data URL")
        return data

    @property
    def content_hash(self) -> str:
        """Short SHA-256 hash (8 hex chars) identifying this media's content."""
        return hashlib.sha256(self._data_url.encode()).hexdigest()[:8]

    @property
    def size_bytes(self) -> int | None:
        """Approximate size in bytes of the payload, or None for URL references."""
        if self._data_url.startswith("data:"):
            b64 = self._data_url.split(",", 1)[1]
            return len(b64) * 3 // 4  # base64 → bytes approximation
        return None

    def __repr__(self) -> str:
        size = self.size_bytes
        size_str = f", {size} bytes" if size is not None else ", url"
        return f"{type(self).__name__}({self._media_type}, {self.content_hash}{size_str})"

    def __str__(self) -> str:
        return self.__repr__()


class Image(Media):
    """An image that can be shown to a vision-capable LLM via show().

    Supports three creation patterns:
        Image.from_file("photo.png")           # Load from disk
        Image.from_bytes(data, media_type=...) # From raw bytes
        Image.from_url("https://...")          # From URL (no download)
    """

    _modality = "image"

    @classmethod
    def from_file(cls, path: str | Path, **vendor_metadata: object) -> "Image":
        """Load an image from a file path.

        The type comes from the file extension, checked against the first
        bytes (PNG, JPEG, GIF, WebP, SVG): a file with no known extension, or
        a ``.png`` file that holds a JPEG, gets the type its bytes show. Only
        the header is read for this; nothing is decoded.
        """
        p = Path(path)
        data = p.read_bytes()
        mime, _ = mimetypes.guess_type(str(p))
        sniffed = sniff_image_type(data)
        media_type = sniffed or mime or "application/octet-stream"
        return cls.from_bytes(data, media_type=media_type, **vendor_metadata)

    @classmethod
    def from_bytes(cls, data: bytes, *, media_type: str, **vendor_metadata: object) -> "Image":
        """Create an image from raw bytes with an explicit media type.

        When ``media_type`` is empty or ``application/octet-stream``, the type
        is read from the first bytes (PNG, JPEG, GIF, WebP, SVG) if they show
        one. An explicit image type is kept as given.
        """
        declared = (media_type or "").split(";", 1)[0].strip().lower()
        if declared in ("", "application/octet-stream"):
            media_type = sniff_image_type(data) or media_type
        return super().from_bytes(data, media_type=media_type, **vendor_metadata)  # type: ignore[return-value]

    @classmethod
    def from_url(
        cls, url: str, *, media_type: str | None = None, **vendor_metadata: object
    ) -> "Image":
        """Create an image from a URL (no download — URL is passed directly to the LLM).

        Without ``media_type`` the type comes from the URL: a ``data:`` URL's
        declared type, else a guess from the file extension (``.png`` ->
        ``image/png``). When neither says, no type is sent and the provider
        reads it from the server; no ``image/jpeg`` default is invented.
        ``media_type=""`` means "send no type" and is kept as given.
        """
        if media_type is None:
            media_type = _url_media_type(url, "image/")
        return cls(data_url=url, media_type=media_type, vendor_metadata=vendor_metadata or None)


class Audio(Media):
    """Audio that can be shown to an audio-capable LLM via show().

    Supports three creation patterns:
        Audio.from_file("clip.wav")            # Load from disk
        Audio.from_bytes(data, media_type=...) # From raw bytes
        Audio.from_url("https://...")          # From URL
    """

    _modality = "audio"

    @classmethod
    def from_url(cls, url: str, *, media_type: str = "", **vendor_metadata: object) -> "Audio":
        """Create audio from a URL.

        Model APIs take audio inline (``input_audio`` data is base64), not as a
        URL, so such a clip is replaced by a note before each request; load it
        with ``Audio.from_file`` or ``Audio.from_bytes`` instead. The type comes
        from a ``data:`` URL or the file extension, else ``audio/wav``.
        """
        guessed = _url_media_type(url, "audio/")
        media_type = media_type or {"audio/x-wav": "audio/wav"}.get(guessed, guessed) or "audio/wav"
        return cls(data_url=url, media_type=media_type, vendor_metadata=vendor_metadata or None)


class Video(Media):
    """Video that can be shown to a video-capable LLM via show().

    The model perceives both visual frames and (where the model supports it)
    the audio track. Tested with Qwen-VL family models served on
    OpenAI-compatible endpoints (vLLM, NVIDIA inference API), which accept
    ``video_url`` content blocks natively.

    Provider support varies. LiteLLM transforms ``video_url`` blocks for
    providers that support video; on providers that do not, the request
    will be rejected — same contract as Audio.

    Supports three creation patterns:
        Video.from_file("clip.mp4")              # Load from disk
        Video.from_bytes(data, media_type=...)   # From raw bytes
        Video.from_url("https://...")            # From URL (no download)

    Large videos consume significant context (base64 expansion ~4:3 plus
    per-frame token cost on the model side). Prefer URL references over
    inline base64 when the endpoint can fetch the URL.
    """

    _modality = "video"

    @classmethod
    def from_url(
        cls, url: str, *, media_type: str = "video/mp4", **vendor_metadata: object
    ) -> "Video":
        """Create a video reference from a URL (no download — URL is passed directly to the LLM)."""
        return cls(data_url=url, media_type=media_type, vendor_metadata=vendor_metadata or None)


class File(Media):
    """A file (PDF, etc.) that can be shown to an LLM via show().

    Supports three creation patterns:
        File.from_file("report.pdf")           # Load from disk
        File.from_bytes(data, media_type=...) # From raw bytes
        File.from_url("https://...")          # From URL
    """

    _modality = "file"

    @classmethod
    def from_url(
        cls, url: str, *, media_type: str = "application/pdf", **vendor_metadata: object
    ) -> "File":
        """Create a file reference from a URL."""
        return cls(data_url=url, media_type=media_type, vendor_metadata=vendor_metadata or None)


def _cell_names() -> dict[str, object]:
    from nooa.runtime.media_capture import show

    return {
        "show": show,  # media display for multimodal models
        "Media": Media,
        "Image": Image,
        "Audio": Audio,
        "Video": Video,
        "File": File,
    }


def _register_cell_names() -> None:
    """Register the media provider; :mod:`nooa.runtime.namespace_providers` calls this.

    Not called at import: ``nooa.llm.types`` imports this module, and the
    runtime package it would load here imports ``nooa.llm.types`` back.
    """
    from nooa.runtime.namespace_providers import _register_builtin_provider

    _register_builtin_provider(
        "media",
        _cell_names,
        prompt_note=(
            "show(obj) attaches a nooa.media.Image/Audio/Video/File so you can see or hear it;",
            "here `Image` is nooa.media.Image (e.g. Image.from_file(path)), not PIL.Image.",
        ),
    )
