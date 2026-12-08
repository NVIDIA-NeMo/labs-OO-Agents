# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Isolated reentrant logging regression; the parent kills this on deadlock."""

import importlib
import logging
import sys
from pathlib import Path

from opentelemetry.sdk.trace import TracerProvider

import nooa.tracing as tracing
from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter


def main(directory: Path) -> None:
    """Reconfigure synchronously from a real file-export failure's log handler."""
    provider = TracerProvider(shutdown_on_exit=False)
    old = OtlpJsonFileExporter(directory / "old")
    new = OtlpJsonFileExporter(directory / "new")
    tracing._provider = provider
    tracing._enabled = True
    tracing.enable_tracing(exporters=[old])
    module = importlib.import_module("nooa.tracing._otlp_file_exporter")
    changed = []

    def fail(*args, **kwargs):
        """Trigger the exporter's ordinary error-reporting path."""
        raise OSError("synthetic file failure")

    class Reconfigure(logging.Handler):
        def emit(self, record):
            """Retire the failing exporter while its warning is being handled."""
            tracing.enable_tracing(exporters=[new])
            changed.append(True)

    handler = Reconfigure()
    module.open = fail
    module.log.addHandler(handler)
    try:
        with provider.get_tracer("failure").start_as_current_span("failure"):
            pass
        assert changed == [True]
        print("reconfigured")
    finally:
        module.log.removeHandler(handler)
        provider.shutdown()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
