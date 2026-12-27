# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task parameter diagnostics preserve Python scoping and the existing guard."""

from types import SimpleNamespace

import pytest

from nooa.runtime.execution_namespace import RUNTIME_NAMES, ExecutionNamespace


@pytest.mark.parametrize(
    "source, name",
    [
        ("a = 35", "a"),
        ("a += 1", "a"),
        ("text = text.strip()", "text"),
        ("a, z = 1, 2", "a"),
        ("(a := 5)", "a"),
        ("for a in range(3): pass", "a"),
        ("with open('unused') as data: pass", "data"),
        ("import json as data", "data"),
        ("del a", "a"),
        ("def f():\n global a\n a = 1", "a"),
    ],
)
async def test_parameter_rebinding_is_rejected_before_execution(source, name):
    parameters = {"a": 34, "text": " text ", "data": []}
    names = frozenset(parameters)
    seen = []
    ns = ExecutionNamespace(reserved=RUNTIME_NAMES | names, initial={"seen": seen})
    with ns.enter(parameters) as binding:
        binding.parameter_names = names
        with pytest.raises(SyntaxError) as error:
            await ns.cell("seen.append('ran')\n" + source)
        assert str(error.value) == (
            f"{name!r} is a task parameter and cannot be reassigned or deleted. "
            "It already holds its value: use it directly, or store the result under a new name."
        )
        assert await ns.cell("return a, text, data") == (34, " text ", [])
    assert seen == []


@pytest.mark.parametrize(
    "source, parameters, expected",
    [
        ("data.append(1)\nreturn data", {"data": []}, [1]),
        ('data["k"] = 1\nreturn data', {"data": {}}, {"k": 1}),
        ("data[:] = []\nreturn data", {"data": [1]}, []),
        ("data.x = 1\nreturn data.x", {"data": SimpleNamespace(x=0)}, 1),
        ("b2 = a + 1\nreturn b2, a", {"a": 34}, (35, 34)),
        (
            "def f(a):\n a = a + 1\n return a\nreturn f(a), a",
            {"a": 34},
            (35, 34),
        ),
        ("def f():\n a = 1\n return a\nreturn f(), a", {"a": 34}, (1, 34)),
        ("return [a for a in range(3)], a", {"a": 34}, ([0, 1, 2], 34)),
        ("f = lambda a: a\nreturn f(1), a", {"a": 34}, (1, 34)),
    ],
)
async def test_parameter_objects_and_local_shadowing_are_unchanged(source, parameters, expected):
    names = frozenset(parameters)
    ns = ExecutionNamespace(reserved=RUNTIME_NAMES | names)
    with ns.enter(parameters) as binding:
        binding.parameter_names = names
        assert await ns.cell(source) == expected


@pytest.mark.parametrize("name", [*sorted(RUNTIME_NAMES), "custom_reserved"])
async def test_non_parameter_runtime_diagnostics_are_unchanged(name):
    ns = ExecutionNamespace(reserved=RUNTIME_NAMES | {"custom_reserved", "a"})
    with ns.enter({"a": 34}) as binding:
        binding.parameter_names = frozenset({"a"})
        with pytest.raises(SyntaxError) as error:
            await ns.cell(f"{name} = None")
    assert str(error.value) == f"Cannot write or delete reserved runtime global {name!r}"


async def test_parameter_diagnostics_belong_to_the_current_call_not_the_shared_namespace():
    ns = ExecutionNamespace(reserved=RUNTIME_NAMES | {"a", "b"})
    with ns.enter({"a": 1}) as binding:
        binding.parameter_names = frozenset({"a"})
        with pytest.raises(SyntaxError, match="'a' is a task parameter"):
            await ns.cell("a = 2")
    with ns.enter({"b": 2}) as binding:
        binding.parameter_names = frozenset({"b"})
        with pytest.raises(SyntaxError, match="reserved runtime global 'a'"):
            await ns.cell("a = 3")
        with pytest.raises(SyntaxError, match="'b' is a task parameter"):
            await ns.cell("def f():\n global b\n b = 3")
