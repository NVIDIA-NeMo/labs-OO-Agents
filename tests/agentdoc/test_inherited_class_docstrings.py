# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Class documentation inherits user context without framework boilerplate (#247)."""

from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

import pytest
from pydantic import BaseModel

from nooa import Agent
from nooa.agentdoc import doc
from nooa.agentdoc._structured import extract_type_info
from nooa.unifiedllm import FakeLLMClient


@pytest.mark.parametrize("base", [object, Agent, BaseModel])
@pytest.mark.parametrize("as_instance", [False, True])
def test_inherits_user_class_and_method_docs(base, as_instance):
    class Parent(base):
        """Domain instructions for this tool."""

        def search(self, query: str) -> str:
            """Search the domain index."""
            return query

    class Child(Parent):
        pass

    instance = Child(llm=FakeLLMClient()) if base is Agent else Child()
    result = doc(instance if as_instance else Child)
    assert "Domain instructions for this tool." in result
    assert "Search the domain index." in result


@pytest.mark.parametrize("child_doc", [None, "", "  \n  "])
def test_skips_empty_docstrings_and_undocumented_intermediate_classes(child_doc):
    class Parent:
        """Parent instructions."""

    class Intermediate(Parent):
        pass

    class Child(Intermediate):
        pass

    Child.__doc__ = child_doc
    assert extract_type_info(Child).docstring == "Parent instructions."


def test_nearest_meaningful_docstring_wins():
    class Grandparent:
        """Grandparent instructions."""

    class Parent(Grandparent):
        """Parent instructions."""

    class Child(Parent):
        pass

    assert extract_type_info(Child).docstring == "Parent instructions."
    Child.__doc__ = "Child instructions."
    assert extract_type_info(Child).docstring == "Child instructions."


def test_multiple_inheritance_follows_python_mro():
    class Root:
        """Root instructions."""

    class Left(Root):
        pass

    class Right(Root):
        """Right instructions."""

    class Child(Left, Right):
        pass

    assert extract_type_info(Child).docstring == "Right instructions."


T = TypeVar("T")


@pytest.mark.parametrize("base", [object, Agent, BaseModel, dict, Enum, Generic[T]])
def test_does_not_inherit_framework_or_builtin_docs(base):
    class Child(base):
        pass

    assert extract_type_info(Child).docstring is None


@pytest.mark.parametrize("base", [Agent, BaseModel, dict, Enum])
def test_direct_framework_documentation_still_available(base):
    assert extract_type_info(base).docstring


def test_skips_framework_base_without_hiding_user_mixin_docs():
    class Mixin:
        """Mixin instructions."""

    class Child(BaseModel, Mixin):
        pass

    assert extract_type_info(Child).docstring == "Mixin instructions."


def test_generated_dataclass_docstring_falls_back_to_user_docs():
    class Parent:
        """Parent instructions."""

    @dataclass
    class Child(Parent):
        value: int = 0

    assert extract_type_info(Child).docstring == "Parent instructions."


def test_generated_parent_dataclass_docstring_is_skipped():
    @dataclass
    class Parent:
        value: int = 0

    class Child(Parent):
        pass

    assert extract_type_info(Child).docstring is None
