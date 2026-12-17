# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Skill search must respect the same override visibility as agent documentation."""

import pytest
from nooa_atom.skills.manager import _public_methods
from typing_extensions import deprecated

from nooa.agentdoc import hidden, spec
from nooa.skill import Skill


@pytest.mark.parametrize("marker", ["current", "deprecated", "directive", "hidden"])
def test_skill_method_override_masks_parent(marker):
    class Parent(Skill):
        def action(self) -> str:
            return "parent"

        def unrelated(self) -> str:
            return "kept"

    class Child(Parent):
        def action(self) -> str:
            return "child"

    if marker == "deprecated":
        deprecated("Use current", category=None)(Child.action)
    elif marker == "directive":
        Child.action.__doc__ = ".. deprecated:: 1.0"
    elif marker == "hidden":
        hidden(Child.action)

    expected = ["action", "unrelated"] if marker in ("current", "directive") else ["unrelated"]
    assert _public_methods(Child()) == expected
    assert Child().action() == "child"


@pytest.mark.parametrize("marker", ["hidden", "deprecated", "directive"])
@pytest.mark.parametrize("inherited", [False, True])
def test_class_opt_in_only_restores_nondeprecated_skill_method(marker, inherited):
    class Parent(Skill):
        def action(self) -> str:
            return "parent"

    class Child(Parent):
        def action(self) -> str:
            return "child"

    class Leaf(Child):
        pass

    if marker == "hidden":
        hidden(Child.action)
    elif marker == "deprecated":
        deprecated("Use current", category=None)(Child.action)
    else:
        Child.action.__doc__ = ".. deprecated:: 1.0"
    tools = Leaf if inherited else Child
    spec(tools, "action", hidden=False)

    assert _public_methods(tools()) == ([] if marker == "deprecated" else ["action"])
    assert tools().action() == "child"


def test_class_opt_out_hides_skill_method():
    class Tools(Skill):
        def action(self) -> str:
            return "value"

    spec(Tools, "action", hidden=True)
    assert _public_methods(Tools()) == []
