# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deprecation is a general discovery rule, independent of the Context API."""

import sys
import types

import pytest
from typing_extensions import deprecated

from nooa import Agent, Skill
from nooa.agentdoc import doc, hidden, spec
from nooa.agentdoc.core import methods
from nooa.agentdoc.visibility import (
    filter_module_globals,
    filter_mro_module_globals,
    is_hidden_method,
)
from nooa.unifiedllm import FakeLLMClient


class _LegacyTools:
    def old_sync(self) -> str:
        """Old entry point.

        .. deprecated:: 1.0
            Use current instead.
        """
        return "old"

    async def old_async(self) -> str:
        """.. deprecated:: 1.0"""
        return "async old"

    @classmethod
    def old_class(cls) -> str:
        """.. deprecated:: 1.0"""
        return "class old"

    @staticmethod
    def old_static() -> str:
        """.. deprecated:: 1.0"""
        return "static old"

    @deprecated("Use current instead")
    def old_marked(self) -> str:
        return "marked old"

    def current(self) -> str:
        """Handle deprecated input formats using the current API."""
        return "current"


@pytest.mark.parametrize("base", [object, Skill, Agent])
def test_deprecated_methods_hidden_for_any_class(base):
    if base is Agent:

        class Tools(_LegacyTools, Agent, llm=FakeLLMClient()):
            pass
    else:

        class Tools(_LegacyTools, base):
            pass

    for obj in (Tools, Tools()):
        for text in (doc(obj), methods(obj)):
            for name in ("old_sync", "old_async", "old_class", "old_static", "old_marked"):
                assert f"{name}(" not in text
            assert "current(" in text


@pytest.mark.parametrize("name", ["old_sync", "old_async", "old_class", "old_static", "old_marked"])
def test_shared_visibility_recognizes_deprecation(name):
    assert is_hidden_method(getattr(_LegacyTools, name))
    assert is_hidden_method(vars(_LegacyTools)[name])


async def test_deprecated_methods_remain_callable():
    tools = _LegacyTools()
    assert tools.old_sync() == "old"
    assert await tools.old_async() == "async old"
    assert tools.old_class() == "class old"
    assert tools.old_static() == "static old"
    with pytest.warns(DeprecationWarning, match="Use current instead"):
        assert tools.old_marked() == "marked old"


def test_deprecated_override_does_not_expose_parent_method():
    class Parent:
        def action(self) -> str:
            return "parent"

    class Child(Parent):
        def action(self) -> str:
            """.. deprecated:: 1.0"""
            return "child"

    assert "action(" not in doc(Child)
    assert "action(" not in doc(Child())
    spec(Child, "action", hidden=False)
    assert "action(" not in doc(Child)


def test_current_override_of_deprecated_method_is_visible():
    class CurrentTools(_LegacyTools):
        def old_sync(self) -> str:
            """Current implementation."""
            return "current"

    assert "old_sync(" in doc(CurrentTools)


@pytest.mark.parametrize("hidden_first", [False, True])
def test_hidden_override_respects_python_mro(hidden_first):
    class Visible:
        def action(self) -> str:
            return "visible"

    class Hidden:
        @hidden
        def action(self) -> str:
            return "hidden"

    bases = (Hidden, Visible) if hidden_first else (Visible, Hidden)
    tools = type("Tools", bases, {})
    assert tools().action() == ("hidden" if hidden_first else "visible")
    for obj in (tools, tools()):
        assert ("action(" in doc(obj)) is not hidden_first


def test_hidden_override_can_be_explicitly_shown_again():
    class Parent:
        def action(self) -> str:
            return "parent"

        def inherited(self) -> str:
            return "inherited"

    class Child(Parent):
        @hidden
        def action(self) -> str:
            return "child"

    assert "action(" not in doc(Child)
    assert "inherited(" in doc(Child)
    spec(Child.action, hidden=False)
    for obj in (Child, Child()):
        assert "action(" in doc(obj)
        assert "inherited(" in doc(obj)
    assert Child().action() == "child"


@pytest.mark.parametrize("inherited", [False, True])
def test_class_metadata_can_show_hidden_method(inherited):
    class Parent:
        @hidden
        def action(self) -> str:
            return "parent"

    class Child(Parent):
        pass

    tools = Child if inherited else Parent
    spec(tools, "action", hidden=False)
    for obj in (tools, tools()):
        assert "action(" in doc(obj)
    assert tools().action() == "parent"


def test_deprecated_module_functions_filtered_without_changing_module():
    module = types.ModuleType("legacy_tools")
    exec(
        '''
def old():
    """.. deprecated:: 1.0"""
    return "old"

def current():
    """Supports deprecated inputs."""
    return "current"
''',
        module.__dict__,
    )
    module.marked = deprecated("Use current", category=None)(lambda: "marked")
    visible = filter_module_globals(module)
    assert "old" not in visible
    assert "marked" not in visible
    assert "current" in visible
    assert module.old() == "old"
    assert module.marked() == "marked"


@pytest.mark.parametrize("marker", ["metadata", "directive", "hidden", "descriptor"])
def test_module_override_visibility(monkeypatch, marker):
    base = types.ModuleType("deprecated_visibility_base")
    leaf = types.ModuleType("deprecated_visibility_leaf")
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setitem(sys.modules, leaf.__name__, leaf)
    base.Tools = type("Tools", (), {"__module__": base.__name__})
    leaf.Tools = type("Tools", (base.Tools,), {"__module__": leaf.__name__})
    base.action = lambda: "ancestor"
    base.unrelated = "kept"

    def action():
        return "leaf"

    if marker == "metadata":
        action = deprecated("Use current", category=None)(action)
    elif marker == "directive":
        action.__doc__ = ".. deprecated:: 1.0"
    elif marker == "descriptor":
        action = staticmethod(hidden(action))
    else:
        action = hidden(action)
    leaf.action = action

    visible = filter_mro_module_globals(leaf.Tools)
    if marker == "hidden":
        assert visible["action"] is base.action
    elif marker == "descriptor":
        assert visible["action"] is leaf.action
    else:
        assert "action" not in visible
    assert visible["unrelated"] == "kept"
    assert base.action() == "ancestor"
    assert leaf.action() == "leaf"


@pytest.mark.parametrize("marker", ["metadata", "directive"])
def test_deprecated_data_type_keeps_sandbox_registration(monkeypatch, marker):
    from dataclasses import dataclass

    from nooa.runtime.sandbox import wire

    @dataclass
    class Ancestor:
        value: int

    @dataclass
    class Result:
        value: int

    if marker == "metadata":
        deprecated("Use a newer result type", category=None)(Result)
    else:
        Result.__doc__ = ".. deprecated:: 1.0"

    base = types.ModuleType("deprecated_type_base")
    leaf = types.ModuleType("deprecated_type_leaf")
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setitem(sys.modules, leaf.__name__, leaf)
    base.Tools = type("Tools", (), {"__module__": base.__name__})
    leaf.Tools = type("Tools", (base.Tools,), {"__module__": leaf.__name__})
    base.Result = Ancestor
    leaf.Result = Result

    assert filter_module_globals(leaf)["Result"] is Result
    assert filter_mro_module_globals(leaf.Tools)["Result"] is Result
    agent = leaf.Tools()
    codec = wire.Codec(wire.agent_types(agent))
    value = Result(3)
    assert codec.loads(codec.dumps(value)) == value

    hidden(Result)
    assert "Result" not in filter_module_globals(leaf)
    assert wire.type_key(Result) not in wire.agent_types(agent)


@pytest.mark.parametrize("descriptor", [classmethod, staticmethod])
@pytest.mark.parametrize("outer", [False, True])
def test_pep702_metadata_on_either_side_of_descriptor(descriptor, outer):
    def old(*args) -> str:
        return "old"

    marker = deprecated("", category=None)
    wrapped = marker(descriptor(old)) if outer else descriptor(marker(old))
    tools = type("Tools", (), {"old": wrapped})
    assert is_hidden_method(wrapped)
    assert "old(" not in doc(tools)
    assert "old(" not in doc(tools())
    assert "old(" not in methods(tools)
    assert "old(" not in methods(tools())
    spec(tools, "old", hidden=False)
    assert "old(" not in doc(tools)
    assert "old(" not in doc(tools())
    assert tools.old() == "old"


def test_intermediate_deprecation_preserves_codec_type_priority(monkeypatch):
    from dataclasses import make_dataclass

    from nooa.runtime.sandbox import wire

    first = make_dataclass("Result", [("value", int)], namespace={"__module__": "result_types"})
    second = make_dataclass("Result", [("value", int)], namespace={"__module__": "result_types"})
    assert wire.type_key(first) == wire.type_key(second)
    modules = [types.ModuleType(f"codec_order_{i}") for i in range(3)]
    parent = object
    for module in modules:
        monkeypatch.setitem(sys.modules, module.__name__, module)
        module.Tools = type("Tools", (parent,), {"__module__": module.__name__})
        parent = module.Tools
    base, middle, leaf = modules
    base.Result = first
    base.Rival = second
    middle.Result = lambda: None
    leaf.Result = first
    agent = leaf.Tools()
    before = filter_mro_module_globals(type(agent))
    registry = wire.agent_types(agent)
    assert registry[wire.type_key(first)] is second

    deprecated("Use the leaf binding", category=None)(middle.Result)
    after = filter_mro_module_globals(type(agent))
    assert list(after.items()) == list(before.items())
    assert wire.agent_types(agent)[wire.type_key(first)] is second
    codec = wire.Codec(wire.agent_types(agent))
    value = second(3)
    decoded = codec.loads(codec.dumps(value))
    assert type(decoded) is second
    assert decoded == value
