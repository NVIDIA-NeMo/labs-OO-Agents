# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Layout and depth of doc()'s shared Referenced Types section.

No ``from __future__ import annotations`` here: field references are found
from evaluated annotations.
"""

from dataclasses import dataclass

from nooa.agentdoc import doc


@dataclass
class RefLeaf:
    x: int


@dataclass
class RefMid:
    leaf: RefLeaf


@dataclass
class RefTop:
    mid: RefMid
    leaf: RefLeaf


def use_top(top: RefTop) -> RefLeaf:
    """Second primary for the multi-object layout."""
    return top.leaf


def test_doc_separates_referenced_definitions_with_a_blank_line():
    # Single- and multi-object doc() share one layout: a blank line before the
    # heading and between referenced definitions, so classes never run together.
    expected = "\n\n## Referenced Types\n@dataclass\nclass RefLeaf:\n    x: int\n\n@dataclass\nclass RefMid:"
    assert expected in doc(RefTop)
    assert expected in doc(use_top, RefTop)


def test_last_reference_level_is_rendered_but_not_followed(monkeypatch):
    import nooa.agentdoc._document as document

    followed: list[object] = []
    original = document.reference_seeds

    def spy(subject):
        followed.append(subject.obj)
        return original(subject)

    monkeypatch.setattr(document, "reference_seeds", spy)
    result = doc(RefTop, inline_depth=1)
    assert "class RefMid:" in result
    # Only the primary is followed; RefMid and RefLeaf sit on the last level.
    assert followed == [RefTop]

    followed.clear()
    doc(RefTop, inline_depth=2)
    assert RefTop in followed and RefMid in followed and RefLeaf in followed
