# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A killable two-selection cycle through user shutdown callbacks."""

import threading

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

import nooa.tracing as tracing


def main():
    """Independent cutovers must not join each other's reentrant callbacks."""
    provider = TracerProvider(shutdown_on_exit=False)
    tracing._provider, tracing._enabled = provider, True
    barrier = threading.Barrier(2)
    entered = threading.Event()
    errors, stopped = [], []

    class Exporter(SpanExporter):
        def export(self, spans):
            """No external inference or telemetry traffic is needed."""
            return SpanExportResult.SUCCESS

        def shutdown(self):
            """Hold both finish locks before either callback reenters shutdown."""
            entered.set()
            barrier.wait(timeout=5)
            provider.shutdown()
            stopped.append(self)

    first, second = Exporter(), Exporter()
    tracing.enable_tracing(exporters=[first])

    def change(exporters):
        """Keep thread failures visible after a bounded join."""
        try:
            tracing.enable_tracing(exporters=exporters)
        except BaseException as error:
            errors.append(error)

    a = threading.Thread(target=change, args=([second],), daemon=True)
    a.start()
    assert entered.wait(timeout=5)
    b = threading.Thread(target=change, args=([],), daemon=True)
    b.start()
    a.join(timeout=4)
    b.join(timeout=4)
    assert not a.is_alive() and not b.is_alive(), "cross-retirement shutdown deadlock"
    assert not errors, errors
    provider.shutdown()
    assert len(stopped) == 2
    print("retirements completed")


if __name__ == "__main__":
    main()
