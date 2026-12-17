# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deprecation is a general discovery rule, independent of the Context API."""

import sys
import types
from dataclasses import dataclass
from functools import cached_property

import pytest
from pydantic import BaseModel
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
    @deprecated("Use current instead", category=None)
    def old_sync(self) -> str:
        """Old entry point."""
        return "old"

    @deprecated("Use current instead", category=None)
    async def old_async(self) -> str:
        return "async old"

    @classmethod
    @deprecated("Use current instead", category=None)
    def old_class(cls) -> str:
        return "class old"

    @staticmethod
    @deprecated("Use current instead", category=None)
    def old_static() -> str:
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
        @deprecated("Use current instead", category=None)
        def action(self) -> str:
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


@pytest.mark.parametrize("explicit_exports", [False, True])
def test_deprecated_module_functions_filtered_without_changing_module(explicit_exports):
    from nooa.agentdoc._structured import extract_module_info

    module = types.ModuleType("legacy_tools")
    exec(
        '''
def old():
    return "old"

def current():
    """Supports deprecated inputs."""
    return "current"
''',
        module.__dict__,
    )
    deprecated("Use current", category=None)(module.old)
    module.marked = deprecated("Use current", category=None)(lambda: "marked")
    if explicit_exports:
        module.__all__ = ["old", "current", "marked"]
    rendered = doc(module)
    assert "def old(" not in rendered
    assert "def current(" in rendered
    info = extract_module_info(module)
    assert [function.name for function in info.functions] == ["current"]
    assert info.ordered_names == ["current"]
    visible = filter_module_globals(module)
    assert "old" not in visible
    assert "marked" not in visible
    assert "current" in visible
    assert module.old() == "old"
    assert module.marked() == "marked"


@pytest.mark.parametrize("marker", ["metadata", "hidden", "descriptor"])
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


def test_deprecated_data_type_remains_available_in_module_globals(monkeypatch):
    @dataclass
    class Ancestor:
        value: int

    @dataclass
    class Result:
        value: int

    deprecated("Use a newer result type", category=None)(Result)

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
    hidden(Result)
    assert "Result" not in filter_module_globals(leaf)
    assert filter_mro_module_globals(leaf.Tools)["Result"] is Ancestor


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


def test_intermediate_deprecation_preserves_module_binding_order(monkeypatch):
    from dataclasses import make_dataclass

    first = make_dataclass("Result", [("value", int)], namespace={"__module__": "result_types"})
    second = make_dataclass("Result", [("value", int)], namespace={"__module__": "result_types"})
    assert first.__module__ == second.__module__
    assert first.__qualname__ == second.__qualname__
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
    assert before["Result"] is first
    assert before["Rival"] is second
    assert list(before).index("Result") < list(before).index("Rival")

    deprecated("Use the leaf binding", category=None)(middle.Result)
    after = filter_mro_module_globals(type(agent))
    assert list(after.items()) == list(before.items())


@pytest.mark.parametrize(
    "docstring",
    [
        ".. deprecated:: 1.0",
        "Summary.\n\n.. deprecated:: 1.0\n    Use current.",
        "Summary.\n\nParameters\n----------\nb : int\n    .. deprecated:: 1.0",
    ],
)
def test_docstring_directives_do_not_control_visibility(docstring):
    def action(b: int = 0) -> int:
        return b

    action.__doc__ = docstring
    module = types.ModuleType("docstring_only_deprecation")
    module.action = action
    tools = type("Tools", (), {"action": staticmethod(action)})
    assert not is_hidden_method(action)
    assert filter_module_globals(module)["action"] is action
    for target in (tools, tools()):
        assert "action(" in doc(target)
        assert "action(" in methods(target)


@pytest.mark.parametrize("kind", ["plain", "dataclass", "pydantic"])
@pytest.mark.parametrize("descriptor", [property, cached_property])
def test_deprecated_properties_stay_hidden_with_explicit_opt_in(kind, descriptor):
    def old(self) -> str:
        raise AssertionError("deprecated getters must not run during discovery")

    def current(self) -> str:
        return "ready"

    tools = type(
        "Tools",
        (BaseModel if kind == "pydantic" else object,),
        {
            "old_status": descriptor(deprecated("Use current_status", category=None)(old)),
            "current_status": descriptor(current),
        },
    )
    if kind == "dataclass":
        tools = dataclass(tools)
    instance = tools()
    assert is_hidden_method(tools.__dict__["old_status"])
    for target in (tools, instance):
        assert "old_status:" not in doc(target)
        assert "current_status: str" in doc(target)
    spec(tools, "old_status", hidden=False)
    spec(instance, "old_status", hidden=False)
    for target in (tools, instance):
        assert "old_status:" not in doc(target)
        assert "current_status: str" in doc(target)


@pytest.mark.parametrize("kind", ["plain", "dataclass", "pydantic"])
@pytest.mark.parametrize("descriptor", [property, cached_property])
@pytest.mark.parametrize("deprecated_child", [False, True])
def test_deprecated_property_overrides_follow_python_lookup(kind, descriptor, deprecated_child):
    def parent_status(self) -> str:
        """Retired base status."""
        return "parent"

    def child_status(self) -> int:
        """Live derived status."""
        return 42

    deprecated("Use current_status", category=None)(
        child_status if deprecated_child else parent_status
    )
    parent = type(
        "Parent",
        (BaseModel if kind == "pydantic" else object,),
        {
            "status": descriptor(parent_status),
        },
    )
    child = type("Child", (parent,), {"status": descriptor(child_status)})
    if kind == "dataclass":
        child = dataclass(child)
    instance = child()
    for target in (child, instance):
        spec(target, "status", hidden=False)
        rendered = doc(target)
        assert ("status: int" in rendered) is not deprecated_child
        assert ("Live derived status." in rendered) is not deprecated_child
        assert "status: str" not in rendered
        assert "Retired base status." not in rendered
    assert instance.status == 42


def test_context_api_deprecated_methods_use_metadata():
    from nooa.runtime.context import ContextApi

    for name in ("set_dynamic", "set_static", "disable", "enable"):
        assert isinstance(getattr(getattr(ContextApi, name), "__deprecated__", None), str)
        assert f"def {name}(" not in doc(ContextApi)
        assert f"{name}(" not in methods(ContextApi)


@pytest.mark.parametrize("kind", ["plain", "dataclass", "pydantic"])
def test_deprecated_cached_property_does_not_reappear_after_access(kind):
    class Tools(BaseModel if kind == "pydantic" else object):
        @cached_property
        @deprecated("Use current_status", category=None)
        def old_status(self) -> str:
            return "ready"

    if kind == "dataclass":
        Tools = dataclass(Tools)
    instance = Tools()
    assert instance.old_status == "ready"
    spec(Tools, "old_status", hidden=False)
    spec(instance, "old_status", hidden=False)
    assert "old_status" not in doc(instance)


@pytest.mark.parametrize("mark_instance", [False, True])
def test_deprecated_class_metadata_does_not_hide_callable_objects(mark_instance):
    @deprecated("Use NewHelper", category=None)
    class OldHelper:
        def __call__(self) -> str:
            return "live"

    class NewHelper(OldHelper):
        pass

    helper = NewHelper()
    if mark_instance:
        deprecated("Use another helper", category=None)(helper)
    module = types.ModuleType("callable_helpers")
    module.OldHelper = OldHelper
    module.NewHelper = NewHelper
    module.helper = helper
    visible = filter_module_globals(module)
    assert visible["OldHelper"] is OldHelper
    assert visible["NewHelper"] is NewHelper
    assert visible["helper"]() == "live"
    assert not is_hidden_method(NewHelper)
    assert not is_hidden_method(helper)


@pytest.mark.parametrize("kind", ["plain", "dataclass"])
@pytest.mark.parametrize("descriptor", [property, cached_property])
def test_live_method_masks_deprecated_base_property(kind, descriptor):
    class Parent:
        @descriptor
        @deprecated("Use a method instead", category=None)
        def status(self) -> str:
            return "old"

    class Child(Parent):
        def status(self) -> int:
            return 42

    if kind == "dataclass":
        Child = dataclass(Child)
    for target in (Child, Child()):
        rendered = doc(target)
        assert "status(" in rendered
        assert "status:" not in rendered
