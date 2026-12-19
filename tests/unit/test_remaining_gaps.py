# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests covering remaining gaps in nooa modules.

Targets:
- nemo_relay_middleware.py: async middleware handlers
- config/truncation_config.py: validators
- runtime/async_safety.py: concurrent.futures safety
- runtime/media_capture.py: media/image capture
"""

from __future__ import annotations

import concurrent.futures
import importlib
import sys
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ===========================================================================
# Helpers shared across NeMo Relay tests
# ===========================================================================


def _make_fake_nemo_relay():
    """Build a MagicMock that looks like nemo_relay."""
    fake = MagicMock()
    fake_handle = MagicMock()
    fake_handle.uuid = "test-uuid-1234"
    fake.scope.scope.return_value.__enter__ = MagicMock(return_value=fake_handle)
    fake.scope.scope.return_value.__exit__ = MagicMock(return_value=False)
    # llm.execute is called as: await nemo_relay.llm.execute(...)
    fake.llm.execute = AsyncMock(side_effect=_invoke_wrapper_for_llm)
    # tools.execute is called as: await nemo_relay.tools.execute(...)
    fake.tools.execute = AsyncMock(side_effect=_invoke_wrapper_for_tools)
    # scope.push / scope.pop
    fake.scope.push.return_value = MagicMock(name="scope_handle")
    fake.scope.pop.return_value = None
    return fake, fake_handle


# These callables are replaced per-test; the defaults just call through.
async def _invoke_wrapper_for_llm(*args, **kwargs):
    """Default: call the wrapper with the request to simulate NeMo Relay invoking it."""
    # Signature: (model_name, request, wrapper, model_name=model_name)
    # positional args: (model_name, request, wrapper)
    wrapper = args[2]
    request = args[1]
    await wrapper(request)


async def _invoke_wrapper_for_tools(tool_name, args, wrapper, **kwargs):
    """Default: call the wrapper with the args to simulate NeMo Relay invoking it."""
    await wrapper(args)


@contextmanager
def _nemo_relay_patched():
    """Patch sys.modules with a fake nemo_relay, reload nemo_relay_middleware, yield (module, fake)."""

    fake_nemo_relay, fake_handle = _make_fake_nemo_relay()

    # LLMRequest needs to be constructable
    fake_llm_request_cls = MagicMock(return_value=MagicMock(content={}))

    # Ensure the module is imported before patching (KeyError if not in sys.modules)
    import nooa.nemo_relay_middleware as _nm_ensure  # noqa: F811, F401

    with patch.dict(
        sys.modules,
        {
            "nemo_relay": fake_nemo_relay,
            "nemo_relay.LLMRequest": fake_llm_request_cls,
        },
    ):
        nm = sys.modules["nooa.nemo_relay_middleware"]
        importlib.reload(nm)
        try:
            with patch.object(nm, "version", return_value="0.11.2"):
                yield nm, fake_nemo_relay, fake_handle
        finally:
            pass  # Don't reload here — still inside patch.dict so nemo_relay is present

    # Reload AFTER patch.dict exits (nemo_relay removed from sys.modules)
    importlib.reload(nm)


# ===========================================================================
# nemo_relay_middleware.py — async handler tests
# ===========================================================================


# ===========================================================================
# config/truncation_config.py
# ===========================================================================


class TestTruncationConfigValidators:
    """Cover the model_validator _check_values (lines 60-101)."""

    def test_default_config_valid(self):
        from nooa.config.truncation_config import TruncationConfig

        cfg = TruncationConfig()
        assert cfg.capture.max_stdout == 50_000

    def test_max_stdout_negative_raises(self):
        from nooa.config.truncation_config import CaptureConfig

        with pytest.raises(Exception, match="max_stdout must be > 0"):
            CaptureConfig(max_stdout=-1)

    def test_max_stderr_zero_raises(self):
        from nooa.config.truncation_config import CaptureConfig

        with pytest.raises(Exception, match="max_stderr must be > 0"):
            CaptureConfig(max_stderr=0)

    def test_max_context_tokens_zero_raises(self):
        from nooa.config.truncation_config import TruncationConfig

        with pytest.raises(Exception, match="max_context_tokens must be > 0 or None"):
            TruncationConfig(max_context_tokens=0)

    def test_max_event_tokens_negative_raises(self):
        from nooa.config.truncation_config import TruncationConfig

        with pytest.raises(Exception, match="max_event_tokens must be > 0 or None"):
            TruncationConfig(max_event_tokens=-5)

    def test_max_context_tokens_none_valid(self):
        from nooa.config.truncation_config import TruncationConfig

        cfg = TruncationConfig(max_context_tokens=None)
        assert cfg.max_context_tokens is None

    def test_value_max_length_zero_raises(self):
        from nooa.config.truncation_config import FormatConfig

        with pytest.raises(Exception, match="max_length must be > 0 or None"):
            FormatConfig(max_length=0)

    def test_value_max_string_negative_raises(self):
        from nooa.config.truncation_config import FormatConfig

        with pytest.raises(Exception, match="max_string must be > 0 or None"):
            FormatConfig(max_string=-1)

    def test_value_max_depth_zero_raises(self):
        from nooa.config.truncation_config import FormatConfig

        with pytest.raises(Exception, match="max_depth must be > 0 or None"):
            FormatConfig(max_depth=0)

    def test_value_max_length_none_valid(self):
        from nooa.config.truncation_config import FormatConfig

        cfg = FormatConfig(max_length=None)
        assert cfg.max_length is None

    def test_capture_tail_negative_raises(self):
        from nooa.config.truncation_config import CaptureConfig

        with pytest.raises(Exception, match="tail must be >= 0"):
            CaptureConfig(tail=-1)

    def test_capture_tail_equal_to_max_stdout_raises(self):
        from nooa.config.truncation_config import CaptureConfig

        with pytest.raises(Exception, match="tail.*must be less than.*max_stdout"):
            CaptureConfig(max_stdout=1000, tail=1000)

    def test_capture_tail_greater_than_max_stdout_raises(self):
        from nooa.config.truncation_config import CaptureConfig

        with pytest.raises(Exception, match="tail.*must be less than.*max_stdout"):
            CaptureConfig(max_stdout=1000, tail=1500)

    def test_capture_tail_equal_to_max_stderr_raises(self):
        from nooa.config.truncation_config import CaptureConfig

        with pytest.raises(Exception, match="tail.*must be less than.*max_stderr"):
            CaptureConfig(max_stdout=50_000, max_stderr=1000, tail=1000)

    def test_capture_tail_valid(self):
        from nooa.config.truncation_config import CaptureConfig

        cfg = CaptureConfig(max_stdout=50_000, max_stderr=20_000, tail=5000)
        assert cfg.tail == 5000

    def test_multiple_errors_all_reported(self):
        from nooa.config.truncation_config import CaptureConfig, TruncationConfig

        # Top-level error
        with pytest.raises(Exception, match="max_context_tokens"):
            TruncationConfig(max_context_tokens=0)

        # Sub-config errors collect together
        with pytest.raises(Exception) as exc_info:
            CaptureConfig(max_stdout=0, max_stderr=-1)
        msg = str(exc_info.value)
        assert "max_stdout" in msg
        assert "max_stderr" in msg

    def test_merge_with_none_returns_self(self):
        from nooa.config.truncation_config import TruncationConfig

        cfg = TruncationConfig()
        result = cfg.merge_with(None)
        assert result is cfg

    def test_merge_with_overrides_set_fields(self):
        from nooa.config.truncation_config import TruncationConfig

        base = TruncationConfig()
        override = TruncationConfig(max_context_tokens=5000)
        result = base.merge_with(override)
        assert result.max_context_tokens == 5000

    def test_merge_with_no_fields_set_raises(self):
        from nooa.config.truncation_config import TruncationConfig

        base = TruncationConfig()
        # Construct a TruncationConfig with empty model_fields_set by using
        # model_construct (skips __init__, so model_fields_set stays empty)
        other = TruncationConfig.model_construct()
        with pytest.raises(ValueError, match="no model_fields_set"):
            base.merge_with(other)


# ===========================================================================
# runtime/async_safety.py
# ===========================================================================


class TestAsyncSafety:
    """Test async safety patches (lines 44-46, 64, 77-82, 89-94)."""

    def test_agent_context_sets_flag(self):
        from nooa.runtime.async_safety import (
            _in_agent_context,
            agent_async_safety_context,
        )

        assert _in_agent_context.get() is False
        with agent_async_safety_context():
            assert _in_agent_context.get() is True
        assert _in_agent_context.get() is False

    def test_agent_context_resets_on_exception(self):
        from nooa.runtime.async_safety import (
            _in_agent_context,
            agent_async_safety_context,
        )

        try:
            with agent_async_safety_context():
                raise RuntimeError("test")
        except RuntimeError:
            pass
        assert _in_agent_context.get() is False

    def test_is_event_loop_thread_no_loop(self):
        """Outside event loop, _is_event_loop_thread returns False."""
        from nooa.runtime.async_safety import _is_event_loop_thread

        # We're not in an event loop here (sync test)
        result = _is_event_loop_thread()
        assert result is False

    async def test_is_event_loop_thread_inside_loop(self):
        """Inside event loop, _is_event_loop_thread returns True."""
        from nooa.runtime.async_safety import _is_event_loop_thread

        result = _is_event_loop_thread()
        assert result is True

    async def test_future_result_blocks_in_agent_context(self):
        """Future.result() raises inside agent context on event loop thread."""
        from nooa.runtime.async_safety import agent_async_safety_context

        future: concurrent.futures.Future[int] = concurrent.futures.Future()

        with agent_async_safety_context():
            with pytest.raises(RuntimeError, match="Future.result\\(\\).*deadlock"):
                future.result()

    async def test_future_exception_blocks_in_agent_context(self):
        """Future.exception() raises inside agent context on event loop thread."""
        from nooa.runtime.async_safety import agent_async_safety_context

        future: concurrent.futures.Future[int] = concurrent.futures.Future()

        with agent_async_safety_context():
            with pytest.raises(RuntimeError, match="Future.exception\\(\\).*deadlock"):
                future.exception()

    async def test_future_result_allowed_when_done(self):
        """Future.result() does NOT raise for done futures (no deadlock risk)."""
        from nooa.runtime.async_safety import agent_async_safety_context

        future: concurrent.futures.Future[int] = concurrent.futures.Future()
        future.set_result(42)

        with agent_async_safety_context():
            # Done futures can be safely read without deadlock
            assert future.result() == 42

    async def test_future_exception_allowed_when_done(self):
        """Future.exception() does NOT raise for done futures (no deadlock risk)."""
        from nooa.runtime.async_safety import agent_async_safety_context

        future: concurrent.futures.Future[int] = concurrent.futures.Future()
        future.set_result(42)

        with agent_async_safety_context():
            # Done futures can be safely inspected without deadlock
            assert future.exception() is None

    async def test_wait_blocks_in_agent_context(self):
        """concurrent.futures.wait() raises inside agent context on event loop thread."""
        from nooa.runtime.async_safety import agent_async_safety_context

        future: concurrent.futures.Future[int] = concurrent.futures.Future()
        future.set_result(42)

        with agent_async_safety_context():
            with pytest.raises(RuntimeError, match="concurrent.futures.wait\\(\\).*deadlock"):
                concurrent.futures.wait([future])

    async def test_as_completed_blocks_in_agent_context(self):
        """concurrent.futures.as_completed() raises inside agent context on event loop thread."""
        from nooa.runtime.async_safety import agent_async_safety_context

        future: concurrent.futures.Future[int] = concurrent.futures.Future()
        future.set_result(42)

        with agent_async_safety_context():
            with pytest.raises(
                RuntimeError, match="concurrent.futures.as_completed\\(\\).*deadlock"
            ):
                concurrent.futures.as_completed([future])

    def test_future_result_works_outside_agent_context(self):
        """Future.result() works normally outside agent context."""
        future: concurrent.futures.Future[int] = concurrent.futures.Future()
        future.set_result(42)
        # Outside agent context — should not raise
        assert future.result() == 42

    def test_future_exception_works_outside_agent_context(self):
        """Future.exception() works normally outside agent context."""
        future: concurrent.futures.Future[int] = concurrent.futures.Future()
        future.set_exception(ValueError("test error"))
        exc = future.exception()
        assert isinstance(exc, ValueError)


# ===========================================================================
# runtime/media_capture.py
# ===========================================================================


class TestMediaCapture:
    """Cover media_capture.py (lines 48, 67, 111, 120-124, 138-142)."""

    def _make_image(self, media_type="image/png", vendor_metadata=None):
        from nooa.media import Image

        return Image(
            data_url="data:image/png;base64,abc123",
            media_type=media_type,
            vendor_metadata=vendor_metadata,
        )

    def _make_audio(self, media_type="audio/wav"):
        from nooa.media import Audio

        return Audio(data_url="data:audio/wav;base64,abc123", media_type=media_type)

    def _make_file(self):
        from nooa.media import File

        return File(data_url="data:application/pdf;base64,abc123", media_type="application/pdf")

    def test_image_content_block_basic(self):
        from nooa.runtime.media_capture import media_to_content_block

        img = self._make_image()
        block = media_to_content_block(img)
        assert block["type"] == "image_url"
        assert "image_url" in block
        assert block["image_url"]["url"] == "data:image/png;base64,abc123"

    def test_image_content_block_includes_format(self):
        from nooa.runtime.media_capture import media_to_content_block

        img = self._make_image(media_type="image/jpeg")
        block = media_to_content_block(img)
        assert block["image_url"]["format"] == "image/jpeg"

    def test_image_content_block_skips_octet_stream_format(self):
        """media_type=application/octet-stream should not add 'format' key."""
        from nooa.runtime.media_capture import media_to_content_block

        img = self._make_image(media_type="application/octet-stream")
        block = media_to_content_block(img)
        assert "format" not in block["image_url"]

    def test_image_content_block_vendor_metadata_merged(self):
        """vendor_metadata is merged into image_url dict."""
        from nooa.runtime.media_capture import media_to_content_block

        img = self._make_image(vendor_metadata={"detail": "high"})
        block = media_to_content_block(img)
        assert block["image_url"]["detail"] == "high"

    def test_audio_content_block(self):
        from nooa.runtime.media_capture import media_to_content_block

        audio = self._make_audio()
        block = media_to_content_block(audio)
        assert block["type"] == "input_audio"
        assert "input_audio" in block
        assert block["input_audio"]["format"] == "wav"

    def test_audio_content_block_format_extracted(self):
        """Format is the last part of the media type."""
        from nooa.runtime.media_capture import media_to_content_block

        audio = self._make_audio(media_type="audio/mp3")
        block = media_to_content_block(audio)
        assert block["input_audio"]["format"] == "mp3"

    def test_file_content_block(self):
        from nooa.runtime.media_capture import media_to_content_block

        file_obj = self._make_file()
        block = media_to_content_block(file_obj)
        assert block["type"] == "file"
        assert "file" in block

    def test_unknown_media_subclass_fallback(self):
        """Unknown Media subclass falls back to image_url type."""
        from nooa.media import Media
        from nooa.runtime.media_capture import media_to_content_block

        # Custom subclass not Image/Audio/File
        class UnknownMedia(Media):
            _modality = "unknown"

        obj = UnknownMedia(data_url="https://example.com/foo", media_type="")
        block = media_to_content_block(obj)
        assert block["type"] == "image_url"
        assert block["image_url"]["url"] == "https://example.com/foo"

    def test_non_media_raises_type_error(self):
        from nooa.runtime.media_capture import media_to_content_block

        with pytest.raises(TypeError, match="Expected Media"):
            media_to_content_block("not a media object")

    def test_show_outside_context_prints_message(self, capsys):
        from nooa.runtime.media_capture import show

        img = self._make_image()
        show(img)
        captured = capsys.readouterr()
        assert "outside execution context" in captured.out

    def test_show_inside_context_appends_block(self, capsys):
        from nooa.runtime.media_capture import (
            _media_buffer_var,
            _MediaBuffer,
            show,
        )

        img = self._make_image()
        buf = _MediaBuffer(max_attachments=10)
        token = _media_buffer_var.set(buf)
        try:
            show(img)
        finally:
            _media_buffer_var.reset(token)
        assert len(buf.blocks) == 1
        assert buf.blocks[0]["type"] == "image_url"

    def test_show_unsupported_type_raises(self):
        from nooa.runtime.media_capture import (
            _media_buffer_var,
            _MediaBuffer,
            show,
        )

        buf = _MediaBuffer(max_attachments=10)
        token = _media_buffer_var.set(buf)
        try:
            with pytest.raises(TypeError, match="show\\(\\) expects"):
                show({"not": "media"})
        finally:
            _media_buffer_var.reset(token)

    def test_try_pil_to_content_block_import_error(self):
        """When PIL is not available, returns None gracefully."""
        from nooa.runtime.media_capture import _try_pil_to_content_block

        with patch.dict(sys.modules, {"PIL": None, "PIL.Image": None}):
            result = _try_pil_to_content_block("not a pil image")
        assert result is None

    def test_try_matplotlib_to_content_block_import_error(self):
        """When matplotlib is not available, returns None gracefully."""
        from nooa.runtime.media_capture import _try_matplotlib_to_content_block

        with patch.dict(sys.modules, {"matplotlib": None, "matplotlib.figure": None}):
            result = _try_matplotlib_to_content_block("not a figure")
        assert result is None

    def test_image_alias(self):
        """image_to_content_block is an alias for media_to_content_block."""
        from nooa.runtime.media_capture import (
            image_to_content_block,
            media_to_content_block,
        )

        assert image_to_content_block is media_to_content_block


# ===========================================================================


# media_capture.py — PIL and matplotlib auto-convert paths
# ===========================================================================


class TestMediaCapturePILAndMatplotlib:
    """Test PIL and matplotlib auto-convert (lines 120-124, 138-142)."""

    def test_try_pil_to_content_block_with_pil_image(self):
        """When PIL is available and obj is a PIL Image, returns image_url block."""
        import nooa.runtime.media_capture as mc

        # Create a mock PIL Image class and instance
        pil_cls = type("Image", (), {})
        obj = pil_cls()

        buf_content = b"PNG_DATA"

        def save_side_effect(buf, format):
            buf.write(buf_content)

        obj.save = save_side_effect

        mock_pil_module = MagicMock()
        mock_pil_module.Image.Image = pil_cls

        # The function imports PIL when called, so patching sys.modules is
        # enough. Do not importlib.reload(mc): that makes a new
        # _media_buffer_var and show(), while capture_scope and the actor keep
        # the old ContextVar, so later show() calls in the same process print
        # "called outside execution context" and capture nothing.
        with patch.dict(sys.modules, {"PIL": mock_pil_module, "PIL.Image": mock_pil_module.Image}):
            result = mc._try_pil_to_content_block(obj)

        assert result is not None
        assert result["type"] == "image_url"

    def test_try_matplotlib_returns_none_for_non_figure(self):
        """When matplotlib is available but obj is not a Figure, returns None."""
        from nooa.runtime.media_capture import _try_matplotlib_to_content_block

        mock_matplotlib = MagicMock()
        mock_figure_cls = type("Figure", (), {})
        mock_matplotlib.figure.Figure = mock_figure_cls

        with patch.dict(
            sys.modules,
            {
                "matplotlib": mock_matplotlib,
                "matplotlib.figure": mock_matplotlib.figure,
            },
        ):
            result = _try_matplotlib_to_content_block("not a figure")

        assert result is None

    def test_try_pil_returns_none_for_non_pil_image(self):
        """When PIL is available but obj is not a PIL Image, returns None."""
        from nooa.runtime.media_capture import _try_pil_to_content_block

        mock_pil = MagicMock()
        mock_pil.Image.Image = type("Image", (), {})

        with patch.dict(sys.modules, {"PIL": mock_pil, "PIL.Image": mock_pil.Image}):
            result = _try_pil_to_content_block("not a PIL image")

        assert result is None

    def test_show_with_auto_convert_failure_raises(self):
        """show() with unsupported type inside buffer context raises TypeError."""
        from nooa.runtime.media_capture import (
            _media_buffer_var,
            _MediaBuffer,
            show,
        )

        buf = _MediaBuffer(max_attachments=10)
        token = _media_buffer_var.set(buf)
        try:
            with pytest.raises(TypeError):
                show(42)
        finally:
            _media_buffer_var.reset(token)
