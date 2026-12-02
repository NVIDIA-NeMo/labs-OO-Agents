# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cell restore lookup must not inspect live values through their hooks."""

import weakref

import pytest

from nooa.errors.storage import DeserializationError
from nooa.runtime import cells
from nooa.storage.serialization import _import_class


@pytest.mark.parametrize("kind", ["object", "class", "descriptor"])
def test_cell_lookup_does_not_run_value_hooks(monkeypatch, kind):
    calls = []

    class Hook:
        def __getattribute__(self, name):
            calls.append(name)
            return object.__getattribute__(self, name)

    class Meta(type):
        def __getattribute__(cls, name):
            calls.append(name)
            return type.__getattribute__(cls, name)

    class DescriptorMeta(Meta):
        @property
        def __dict__(cls):
            calls.append("__dict__ descriptor")
            return {"__module__": "nooa.runtime.cells"}

    class CellClass(metaclass=DescriptorMeta if kind == "descriptor" else Meta):
        __module__ = "nooa.runtime.cells"

    class Namespace:
        pass

    namespace = Namespace()
    namespace.globals = {"Probe": Hook() if kind == "object" else CellClass}
    monkeypatch.setattr(cells, "_namespaces", [weakref.ref(namespace)])
    if kind != "object":
        assert _import_class("nooa.runtime.cells.Probe") is CellClass
    else:
        with pytest.raises(DeserializationError):
            _import_class("nooa.runtime.cells.Probe")
    assert calls == []
