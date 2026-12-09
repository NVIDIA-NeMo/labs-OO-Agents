# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for exporter factory functions."""

import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from nooa.tracing import exporters
from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter


class TestJsonlFactory:
    def test_creates_otlp_file_exporter(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            exp = exporters.jsonl(tmpdir)
            assert isinstance(exp, OtlpJsonFileExporter)
            assert exp.trace_dir == Path(tmpdir)

    def test_creates_dir_if_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sub = Path(tmpdir) / "sub" / "traces"
            exp = exporters.jsonl(sub)
            assert sub.exists()
            assert isinstance(exp, OtlpJsonFileExporter)

    def test_auto_detect_with_env_var(self, monkeypatch):
        with tempfile.TemporaryDirectory() as tmpdir:
            monkeypatch.setenv("TRACE_DIR", tmpdir)
            exp = exporters.jsonl()
            assert isinstance(exp, OtlpJsonFileExporter)
            assert exp.trace_dir == Path(tmpdir)


def test_jsonl_shutdown_timeout_is_visible_and_retryable(tmp_path, monkeypatch):
    """A stuck in-flight append blocks handoff only until the configured bound."""
    import importlib

    from opentelemetry.sdk.trace.export import SpanExportResult

    module = importlib.import_module("nooa.tracing._otlp_file_exporter")
    exporter = OtlpJsonFileExporter(tmp_path)
    entered, release = threading.Event(), threading.Event()

    def stalled_build(_spans):
        entered.set()
        assert release.wait(timeout=5)
        return []

    monkeypatch.setattr(module, "build_resource_spans", stalled_build)
    monkeypatch.setattr(module, "_SHUTDOWN_TIMEOUT_SECONDS", 0.01)
    with ThreadPoolExecutor(max_workers=1) as pool:
        export = pool.submit(
            exporter.export, [SimpleNamespace(attributes={"session.id": "handoff"})]
        )
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
                exporter.shutdown()
            assert exporter.export([]) is SpanExportResult.SUCCESS
        finally:
            release.set()
        assert export.result(timeout=5) is SpanExportResult.SUCCESS

    exporter.shutdown()


def test_overlapping_jsonl_shutdowns_do_not_reopen_after_success(tmp_path, monkeypatch):
    from opentelemetry.sdk.trace.export import SpanExportResult

    import nooa.tracing._otlp_file_exporter as module

    exporter = OtlpJsonFileExporter(tmp_path)
    entered, release, first_waiting, fail_first, second_at_lock = (
        threading.Event() for _ in range(5)
    )
    original_wait = exporter._idle.wait_for
    lifecycle_lock = exporter._lifecycle_lock

    class ObservedLifecycleLock:
        def __enter__(self):
            if threading.current_thread().name.startswith("second-shutdown"):
                # Observe the real contention boundary, not a signal sent
                # before shutdown begins. The first caller still owns it.
                assert not lifecycle_lock.acquire(blocking=False)
                second_at_lock.set()
            lifecycle_lock.acquire()

        def __exit__(self, *args):
            lifecycle_lock.release()

    monkeypatch.setattr(exporter, "_lifecycle_lock", ObservedLifecycleLock())

    def stalled_build(_spans):
        entered.set()
        assert release.wait(timeout=10)
        return []

    def controlled_wait(predicate, timeout=None):
        if threading.current_thread().name.startswith("first-shutdown"):
            first_waiting.set()
            # Release the admission lock as a real Condition.wait does, so
            # another shutdown can overlap this wait without a lifecycle lock.
            assert original_wait(fail_first.is_set, timeout=10)
            return False
        return original_wait(predicate, timeout=10)

    def expire_first_wait():
        with exporter._idle:
            fail_first.set()
            exporter._idle.notify_all()

    monkeypatch.setattr(module, "build_resource_spans", stalled_build)
    try:
        with ThreadPoolExecutor(max_workers=1) as writer:
            exporting = writer.submit(
                exporter.export, [SimpleNamespace(attributes={"session.id": "overlap"})]
            )
            try:
                assert entered.wait(timeout=5)
                monkeypatch.setattr(exporter._idle, "wait_for", controlled_wait)
                with ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="first-shutdown"
                ) as first:
                    with ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="second-shutdown"
                    ) as second:
                        timeout = first.submit(exporter.shutdown)
                        try:
                            assert first_waiting.wait(timeout=5)
                            closed = second.submit(exporter.shutdown)
                            assert second_at_lock.wait(timeout=5)
                        finally:
                            expire_first_wait()
                            if not second_at_lock.is_set():
                                release.set()
                        with pytest.raises(TimeoutError):
                            timeout.result(timeout=5)
                        release.set()
                        closed.result(timeout=5)
            finally:
                release.set()
            assert exporting.result(timeout=5) is SpanExportResult.SUCCESS
        assert exporter.is_shutdown
        assert exporter.export([]) is SpanExportResult.FAILURE
    finally:
        release.set()
        expire_first_wait()


class TestJournalFileFactory:
    def test_creates_opt_in_journal_file_exporter(self):
        from nooa.tracing._journal_file_exporter import JournalFileExporter

        with tempfile.TemporaryDirectory() as tmpdir:
            exp = exporters.journal_file(tmpdir)
            try:
                assert isinstance(exp, JournalFileExporter)
                assert exp.trace_dir == Path(tmpdir)
            finally:
                exp.shutdown()


class TestOtlpFactory:
    def test_raises_import_error_for_http(self):
        # This test assumes the OTLP HTTP exporter may or may not be installed
        try:
            exp = exporters.otlp("http://localhost:4318/v1/traces")
            # If installed, it should be a SpanExporter
            from opentelemetry.sdk.trace.export import SpanExporter

            assert isinstance(exp, SpanExporter)
        except ImportError as e:
            assert "OTLP HTTP exporter" in str(e)


class TestLangfuseFactory:
    def test_requires_credentials(self, monkeypatch):
        monkeypatch.delenv("LANGFUSE_HOST", raising=False)
        monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

        with pytest.raises(ValueError, match="Langfuse requires"):
            exporters.langfuse()


class TestLocalOtlpFactory:
    def test_creates_otlp_json_http_exporter(self, monkeypatch):
        from nooa.tracing._otlp_http_exporter import OtlpJsonHttpExporter

        monkeypatch.delenv("OTLP_ENDPOINT", raising=False)
        exp = exporters.local_otlp()
        assert isinstance(exp, OtlpJsonHttpExporter)
        assert exp._endpoint == "http://localhost:5001/v1/traces"

    def test_custom_endpoint(self):
        from nooa.tracing._otlp_http_exporter import OtlpJsonHttpExporter

        exp = exporters.local_otlp(endpoint="http://custom:9999/v1/traces")
        assert isinstance(exp, OtlpJsonHttpExporter)
        assert exp._endpoint == "http://custom:9999/v1/traces"

    def test_env_var_override(self, monkeypatch):
        from nooa.tracing._otlp_http_exporter import OtlpJsonHttpExporter

        monkeypatch.setenv("OTLP_ENDPOINT", "http://env-host:8080/v1/traces")
        exp = exporters.local_otlp()
        assert isinstance(exp, OtlpJsonHttpExporter)
        assert exp._endpoint == "http://env-host:8080/v1/traces"


class TestConsoleFactory:
    def test_creates_console_exporter(self):
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter

        exp = exporters.console()
        assert isinstance(exp, ConsoleSpanExporter)
