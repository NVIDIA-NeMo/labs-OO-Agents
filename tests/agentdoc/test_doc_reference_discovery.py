# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference discovery follows what the document shows (repr=False, instance visibility, labels)."""

from __future__ import annotations

from nooa.agentdoc import doc, spec
from nooa.agentdoc._info import FieldInfo, TypeInfo
from nooa.agentdoc._pformat import _pformat_to_str
from nooa.agentdoc._visibility import _type_hints
from nooa.agentdoc.registry import register_type_info_extractor, unregister_type_info_extractor


class Secret:
    """Secret type that must not leak into Referenced Types."""

    token: str


class Public:
    """Public type that is referenced."""

    name: str


def resolve_detail_type():
    raise RuntimeError("type labels must not run as code")


class Holder:
    """Holder whose extractor adds repr=False and instance-only fields."""

    def __init__(self) -> None:
        self.public = Public()
        self.secret = Secret()


def _holder_extractor(obj):
    if isinstance(obj, type):
        return TypeInfo("Holder", None, [FieldInfo("public", "Public")], [], obj.__doc__)
    info = TypeInfo(
        "Holder",
        None,
        [
            FieldInfo("public", "Public"),
            FieldInfo("secret", "Secret", repr=False),
            FieldInfo("detail", "resolve_detail_type()"),
        ],
        [],
        type(obj).__doc__,
    )
    return info, {"public": obj.public, "secret": obj.secret, "detail": 1}


def test_repr_false_and_instance_only_labels_do_not_seed_references():
    register_type_info_extractor(Holder)(_holder_extractor)
    try:
        out = doc(Holder())
    finally:
        unregister_type_info_extractor(Holder)
    assert "class Public" in out
    assert "secret" not in out
    assert "Secret" not in out


class HiddenPerInstance:
    """Visible field that one instance hides."""

    secret: Secret
    public: Public

    def __init__(self) -> None:
        self.secret = Secret()
        self.public = Public()
        spec(self, "secret", hidden=True)


def test_direct_pformat_type_mode_respects_instance_visibility():
    out = _pformat_to_str(HiddenPerInstance(), instance_mode="type", inline_depth=1)
    assert "class Public" in out
    assert "Secret" not in out
    assert "Secret" not in doc(HiddenPerInstance())


def test_doc_runs_inside_type_hint_scope(monkeypatch):
    import sys

    pformat_module = sys.modules["nooa.agentdoc._pformat"]

    seen = []
    original = pformat_module.normalize_subjects

    def spy(objs):
        cache = _type_hints.get()
        seen.append(cache is not None and cache.is_current())
        return original(objs)

    monkeypatch.setattr(pformat_module, "normalize_subjects", spy)
    doc(Public)
    assert seen == [True]


def test_compiled_callable_renders_as_function_in_shared_pipeline():
    """#621's compiled-callable entry survives the shared single/multi pipeline."""
    import math

    single = doc(math.hypot)
    multi = doc(math.hypot, Public)
    for result in (single, multi):
        assert result.splitlines()[0] == "def hypot(...):"
        assert "builtin_function_or_method" not in result
    assert "class Public:" in multi


class CuratedHolder:
    """A class whose registered extractor is its whole document."""

    detail: resolve_detail_type()


def test_a_registered_extractor_is_the_label_contract_for_instances():
    # The extractor's class must not be re-extracted automatically to find
    # which labels are its own: that resolves the annotation string, and the
    # resolver raises.
    def extract(obj):
        info = TypeInfo("CuratedHolder", None, [], [], "Curated.")
        return (info, {}) if not isinstance(obj, type) else info

    register_type_info_extractor(CuratedHolder)(extract)
    try:
        text = doc(CuratedHolder())
    finally:
        unregister_type_info_extractor(CuratedHolder)
    assert "CuratedHolder" in text
