# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""capture(): shared budget, no user code, visibility, cycles, dataclasses and the registry."""

from __future__ import annotations

import dataclasses
import importlib
import json
import sys
import types
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, ClassVar

import pytest
from pydantic import BaseModel

from nooa import hidden, spec
from nooa.snapshot import (
    Limits,
    Mapping,
    Object,
    Ref,
    Scalar,
    Sequence,
    Text,
    Unavailable,
    array_like,
    capture,
    mapping_like,
    object_like,
    render_json,
    render_python,
    text_like,
)
from tests.snapshot import _annotation_aliases
from tests.snapshot._trace import _attributes


class Recorder:
    """An object that records (and refuses) every hook a careless walker would call."""

    calls: ClassVar[list[str]] = []

    def __repr__(self) -> str:
        Recorder.calls.append("repr")
        raise AssertionError("repr called")

    def __str__(self) -> str:
        Recorder.calls.append("str")
        raise AssertionError("str called")

    def __getattr__(self, name: str) -> Any:
        Recorder.calls.append(f"getattr:{name}")
        raise AssertionError("getattr called")

    def __getattribute__(self, name: str) -> Any:
        Recorder.calls.append(f"getattribute:{name}")
        return object.__getattribute__(self, name)

    def __iter__(self):
        Recorder.calls.append("iter")
        raise AssertionError("iter called")

    def __len__(self) -> int:
        Recorder.calls.append("len")
        raise AssertionError("len called")

    def __bool__(self) -> bool:
        Recorder.calls.append("bool")
        raise AssertionError("bool called")

    def __eq__(self, other: object) -> bool:
        Recorder.calls.append("eq")
        raise AssertionError("eq called")

    def __hash__(self) -> int:
        Recorder.calls.append("hash")
        raise AssertionError("hash called")

    @property
    def value(self) -> int:
        Recorder.calls.append("property")
        raise AssertionError("property called")


@pytest.fixture(autouse=True)
def _clear_recorder() -> None:
    Recorder.calls.clear()


# --- shared budget --------------------------------------------------------------


def _opaque(node: object) -> bool:
    """Whether ``node`` is the node of an uninspected value."""
    return isinstance(node, Unavailable) and node.reason == "opaque"


def test_complete_values_are_plain_nodes() -> None:
    snapshot = capture({"a": [1, 2.5, None, True], "b": ("x",), "c": b"raw"})

    assert snapshot == Mapping(
        "dict",
        3,
        (
            (
                "a",
                Sequence("list", 4, (Scalar(1), Scalar(2.5), Scalar(None), Scalar(True))),
            ),
            (
                "b",
                Sequence(
                    "tuple",
                    1,
                    (Text(head="x", tail="", length=1, unit="chars", reason=None),),
                ),
            ),
            ("c", Scalar(b"raw")),
        ),
    )


def test_max_nodes_is_shared_by_the_whole_tree() -> None:
    value = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]

    snapshot = capture(value, Limits(max_nodes=6))

    # root + first list + 3 items + second list = 6 inspections; then nothing more.
    assert isinstance(snapshot, Sequence)
    first, second = snapshot.head
    assert first == Sequence("list", 3, (Scalar(1), Scalar(2), Scalar(3)))
    assert second == Sequence("list", 3, (), "max_nodes")
    assert snapshot.length == 3 and snapshot.reason == "max_nodes"
    assert render_python(snapshot) == "list(len=3, [:2]=[[1, 2, 3], list(len=3, [:0]=[])])"


def test_max_chars_is_shared_across_siblings() -> None:
    snapshot = capture(["a" * 30, "b" * 30, "c" * 30], Limits(max_chars=50))
    text = render_json(snapshot, max_chars=50)

    parsed = json.loads(text)
    assert parsed[0] == "a" * 30
    assert parsed[1] == "b" * 12  # 50 - 2 brackets - 32 first - 2 separator - 2 quotes
    assert len(text) <= 50
    assert isinstance(snapshot, Sequence) and snapshot.reason == "max_length"


def test_max_depth_cuts_nested_containers() -> None:
    snapshot = capture({"a": {"b": {"c": [1]}}}, Limits(max_depth=2))

    assert render_python(snapshot) == "{'a': {'b': {dict: 1 items}}}"
    attributes = _attributes("output", snapshot)
    assert attributes["nooa.output.preview.paths"] == ("/a/b",)
    assert attributes["nooa.output.preview.reasons"] == ("max_depth",)


def test_max_items_keeps_head_and_tail() -> None:
    limits = Limits(max_items=4, tail_share=0.5)

    snapshot = capture(list(range(10)), limits)

    assert isinstance(snapshot, Sequence)
    assert [item.value for item in snapshot.head] == [0, 1]  # type: ignore[union-attr]
    assert [item.value for item in snapshot.tail] == [8, 9]  # type: ignore[union-attr]
    assert snapshot.length == 10 and snapshot.reason == "max_items"
    dict_snapshot = capture({str(i): i for i in range(10)}, limits)
    assert isinstance(dict_snapshot, Mapping)
    assert [key for key, _ in dict_snapshot.head] == ["0", "1"]
    assert [key for key, _ in dict_snapshot.tail] == ["8", "9"]


def test_max_string_splits_head_and_tail() -> None:
    snapshot = capture("abcdefghij" * 10, Limits(max_string=7, tail_share=0.5))

    assert snapshot == Text(
        head="abcd",
        tail="hij",
        length=100,
        unit="chars",
        reason="max_length",
    )


def test_tail_items_are_charged_to_the_budget() -> None:
    limits = Limits(max_chars=40, max_items=4, tail_share=0.5)
    snapshot = capture(["x" * 10] * 10, limits)

    assert isinstance(snapshot, Sequence)
    assert len(render_json(snapshot, max_chars=40)) <= 40
    assert snapshot.tail == () or len(snapshot.head) == 2


def test_bytes_are_cut_on_code_points() -> None:
    value = "é".encode() * 100  # 2-byte code points

    snapshot = capture(value, Limits(max_string=5))

    assert isinstance(snapshot, Text)
    assert snapshot.unit == "bytes"
    assert snapshot.head == "éé".encode()  # 4 bytes: the fifth would split a code point
    assert snapshot.length == 200 and snapshot.omitted == 196
    assert render_python(snapshot) == "bytes(len=200, [:4]=b'\\xc3\\xa9\\xc3\\xa9')"


def test_invalid_bytes_are_kept_raw() -> None:
    snapshot = capture(b"ok\xff\xfe" + b"x" * 100, Limits(max_string=6))

    assert isinstance(snapshot, Text)
    assert snapshot.head == b"ok\xff\xfexx"  # the original bytes


def test_invalid_limits_are_rejected() -> None:
    for bad in (
        Limits(max_items=-1),
        Limits(max_string=-1),
        Limits(tail_share=1.5),
        Limits(max_depth=-1),
    ):
        with pytest.raises(ValueError):
            capture(1, bad)


# --- no user code -------------------------------------------------------------------


def test_unknown_types_run_no_user_code() -> None:
    value = Recorder()

    snapshot = capture({"x": value, "y": [value]})

    assert isinstance(snapshot, Mapping)
    assert snapshot.head[0][1] == Unavailable("opaque", "tests.snapshot.test_capture.Recorder")
    assert Recorder.calls == []
    assert render_python(snapshot) == (
        "{'x': <opaque: tests.snapshot.test_capture.Recorder>, 'y': [<opaque: tests.snapshot.test_capture.Recorder>]}"
    )
    assert json.loads(render_json(snapshot, max_chars=1000)) == {
        "x": "<opaque: tests.snapshot.test_capture.Recorder>",
        "y": ["<opaque: tests.snapshot.test_capture.Recorder>"],
    }


def test_container_and_scalar_subclasses_are_opaque() -> None:
    class MyStr(str):
        pass

    class MyDict(dict):
        def items(self):
            raise AssertionError("items called")

    class MyInt(int):
        pass

    class PlainDict(dict):
        pass

    # A container subclass that overrides iteration, and a scalar subclass, stay opaque.
    for value in (MyDict(a=1), MyInt(3)):
        assert _opaque(capture(value))
    # A str or container subclass that overrides nothing is read through its built-in base.
    assert capture(MyStr("x")) == Text(head="x", length=1, unit="chars")
    assert render_python(capture(PlainDict(a=1))) == "PlainDict({'a': 1})"


def test_dataclass_properties_and_hooks_are_not_called() -> None:
    @dataclass
    class Point:
        x: int
        y: int

        @property
        def norm(self) -> int:
            raise AssertionError("property called")

        def __getattribute__(self, name: str) -> Any:
            if name in ("x", "y", "norm"):
                raise AssertionError(f"attribute hook for {name}")
            return object.__getattribute__(self, name)

    snapshot = capture(Point(1, 2))

    assert snapshot == Object("Point", (("x", Scalar(1)), ("y", Scalar(2))))


def test_custom_dict_descriptor_fails_closed() -> None:
    @dataclass
    class Sneaky:
        secret: str

    class Hooked(Sneaky):
        @property
        def __dict__(self) -> dict[str, Any]:  # type: ignore[override]
            raise AssertionError("dict descriptor called")

    value = Hooked("s3cret")

    snapshot = capture(value)
    assert isinstance(snapshot, Object)
    assert "s3cret" not in render_python(snapshot)


# --- hidden fields --------------------------------------------------------------------


def test_pydantic_hidden_fields_are_omitted() -> None:
    class Model(BaseModel):
        public: str = "shown"
        secret: Annotated[str, hidden] = "s3cret"
        imperative: str = "also-secret"

    value = Model()
    spec(value, "imperative", hidden=True)

    snapshot = capture(value)

    assert render_python(snapshot) == "Model(public='shown')"
    assert snapshot.complete  # intentional omission is not a cut


def test_dataclass_hidden_fields_are_omitted() -> None:
    # Real annotation objects (this module's own annotations are strings).
    Config = dataclasses.make_dataclass(
        "Config",
        [
            ("name", str),
            ("token", Annotated[str, hidden]),
            ("password", Annotated[str, spec(hidden=True)]),
            ("_private", str, field(default="p")),
            ("shown_later", str, field(default="later")),
            ("no_repr", str, field(default="nr", repr=False)),
            ("CONSTANT", ClassVar[int], 5),
        ],
    )

    value = Config("n", "t0ken", "pw")
    spec(value, "shown_later", hidden=True)

    assert render_python(capture(value)) == "Config(name='n')"


def test_dataclass_class_level_spec_and_instance_override() -> None:
    @dataclass
    class Box:
        value: str = "v"

    spec(Box, "value", hidden=True)
    assert render_python(capture(Box())) == "Box()"
    shown = Box()
    spec(shown, "value", hidden=False)
    assert render_python(capture(shown)) == "Box(value='v')"


def test_dataclass_string_annotation_with_hidden_is_resolved() -> None:
    @dataclass
    class Later:  # PEP 563: the annotation is the string "Annotated[str, hidden]"
        token: Annotated[str, hidden]
        name: str = "n"

    snapshot = capture(Later("t0ken"))

    assert isinstance(snapshot, Object)
    assert [name for name, _ in snapshot.fields] == ["name"] and snapshot.complete


@pytest.mark.parametrize(
    "name",
    [
        "Literal",
        "AliasAnnotated",
        "AliasHidden",
        "Dotted",
        "SpecLiteral",
        "SpecInstance",
        "WholeAlias",
        "NestedWholeAlias",
        "SpecUnreadable",  # ``spec(hidden=FLAG)``: evaluated, FLAG is True
        "CalledMarker",  # ``make_secret()`` returns ``spec(hidden=True)`` (CodeRabbit)
        "PartialMarker",  # ``functools.partial(spec, hidden=True)()``
    ],
)
def test_dataclass_string_annotation_aliases_are_hidden(name: str) -> None:
    value = getattr(_annotation_aliases, name)()

    rendered = render_json(capture(value), max_chars=2000)

    assert "S-" not in rendered
    assert json.loads(rendered)["ok"] == 1


def test_dataclass_spec_hidden_false_literal_stays_visible() -> None:
    snapshot = capture(_annotation_aliases.SpecLiteral())

    assert isinstance(snapshot, Object) and snapshot.complete
    assert [name for name, _ in snapshot.fields] == ["shown", "ok"]


def test_dataclass_unreadable_resolved_marker_fails_closed_per_field() -> None:
    snapshot = capture(_annotation_aliases.SpecInstanceUnreadable())  # ``hidden="yes"``

    assert isinstance(snapshot, Object)
    assert [field_name for field_name, _ in snapshot.fields] == ["ok"]
    assert not snapshot.complete and snapshot.reason == "unreadable"


def test_an_unreadable_field_reason_yields_to_the_objects_own_limit() -> None:
    Partly = dataclasses.make_dataclass(  # noqa: N806
        "Partly", [("secret", "NoSuchName", 1), ("text", str, "x" * 50), ("count", int, 3)]
    )

    whole = capture(Partly())
    assert [name for name, _ in whole.fields] == ["text", "count"]  # type: ignore[union-attr]
    assert whole.reason == "unreadable"
    # max_nodes=20: room for the class namespaces, charged to max_nodes.
    assert capture(Partly(), Limits(max_nodes=20)).reason == "unreadable"
    cut = capture(Partly(), Limits(max_chars=20))
    assert isinstance(cut, Object) and [name for name, _ in cut.fields] == ["text"]
    assert cut.reason == "max_length"  # the builder's own limit wins over the omission


@pytest.mark.parametrize("name", ["UnknownMarker", "TypeCheckingOnly", "Unresolvable"])
def test_dataclass_hints_that_cannot_be_evaluated_fail_closed_field_by_field(name: str) -> None:
    # ``get_type_hints`` raises (NameError): each annotation is resolved on its
    # own, and only the field whose annotation can't be resolved is left out.
    snapshot = capture(getattr(_annotation_aliases, name)())

    assert "S-" not in render_json(snapshot, max_chars=2000)
    assert isinstance(snapshot, Object)
    assert snapshot.fields == (("ok", Scalar(1)),)
    assert not snapshot.complete and snapshot.reason == "unreadable"


def test_one_type_checking_only_annotation_keeps_the_other_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One unresolvable annotation costs only its own field, not every field.
    (tmp_path / "snapshot_type_checking_only.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from decimal import Decimal\n"
        "@dataclass\n"
        "class A:\n"
        "    x: int\n"
        "    y: Decimal\n"
        "@dataclass\n"
        "class B:\n"
        "    x: int\n"
        "    y: int\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("snapshot_type_checking_only")
    monkeypatch.setitem(sys.modules, module.__name__, module)

    partial = capture(module.A(1, 2))

    assert render_python(partial) == "A(x=1, ...)"
    assert isinstance(partial, Object) and partial.fields == (("x", Scalar(1)),)
    assert partial.reason == "unreadable"
    assert render_python(capture(module.B(1, 2))) == "B(x=1, y=2)"


def test_field_by_field_hints_follow_the_mro_and_hidden_markers() -> None:
    module = types.ModuleType("snapshot_partial_hints")
    sys.modules[module.__name__] = module
    try:
        exec(  # noqa: S102 - a module with one name that exists only for type checkers
            "from __future__ import annotations\n"
            "from dataclasses import dataclass\n"
            "from typing import Annotated\n"
            "from nooa import hidden\n"
            "@dataclass\n"
            "class Base:\n"
            "    shadowed: Missing = 'base'\n"
            "    token: Annotated[str, hidden] = 's3cret'\n"
            "@dataclass\n"
            "class Child(Base):\n"
            "    shadowed: int = 2\n"
            "    missing: Missing = 'gone'\n"
            "    shown: Annotated[str, 'doc'] = 'ok'\n",
            module.__dict__,
        )
        snapshot = capture(module.Child())
    finally:
        del sys.modules[module.__name__]

    assert isinstance(snapshot, Object)
    assert snapshot.fields == (
        ("shadowed", Scalar(2)),
        ("shown", Text(head="ok", length=2, unit="chars")),
    )
    assert snapshot.reason == "unreadable"
    assert "s3cret" not in render_json(snapshot, max_chars=2000)


def test_dataclass_real_annotations_beside_unevaluable_strings_stay_readable() -> None:
    Mixed = dataclasses.make_dataclass(  # noqa: N806
        "Mixed",
        [("shown", int, field(default=1)), ("token", Annotated[str, hidden], field(default="s"))],
    )
    Mixed.__annotations__["later"] = "NotDefinedAnywhere"  # makes get_type_hints raise
    Mixed.__dataclass_fields__["later"] = later = field(default="x")
    later.name, later.type, later._field_type = "later", "NotDefinedAnywhere", dataclasses._FIELD  # type: ignore[attr-defined]

    snapshot = capture(Mixed())

    assert isinstance(snapshot, Object)
    assert [name for name, _ in snapshot.fields] == ["shown"]
    assert not snapshot.complete and snapshot.reason == "unreadable"


def test_dataclass_foreign_constraint_metadata_stays_visible() -> None:
    snapshot = capture(_annotation_aliases.Visible())

    assert snapshot.field("constrained") == Scalar(3)  # ``Annotated[int, Field(gt=0), "doc"]``


def test_dataclass_hints_are_evaluated_once_per_class(monkeypatch) -> None:
    import typing

    from nooa.snapshot import _fields

    calls: list[object] = []
    real = typing.get_type_hints

    def counting(obj: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(obj)
        return real(obj, *args, **kwargs)

    monkeypatch.setattr(typing, "get_type_hints", counting)

    @dataclass
    class Counted:
        token: Annotated[str, hidden] = "s3cret"
        name: str = "n"

    for _ in range(3):
        assert render_python(capture(Counted())) == "Counted(name='n')"

    assert calls == [Counted]
    calls.clear()
    key = id(Counted)
    assert key in _fields._HINTS
    del Counted
    import gc

    gc.collect()
    assert key not in _fields._HINTS  # dropped with the class (weakref.finalize)


def test_dataclass_hints_that_fail_are_retried_by_the_next_capture(monkeypatch) -> None:
    import types
    import typing

    from nooa.snapshot import _fields

    calls: list[object] = []
    real = typing.get_type_hints

    def counting(obj: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(obj)
        return real(obj, *args, **kwargs)

    monkeypatch.setattr(typing, "get_type_hints", counting)
    module = types.ModuleType("snapshot_forward_reference")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(  # a forward reference to a name the module defines later
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from typing import Annotated\n"
        "from nooa import hidden\n"
        "@dataclass\n"
        "class Later:\n"
        "    token: Annotated[Missing, hidden] = 's3cret'\n"
        "    name: str = 'n'\n",
        module.__dict__,
    )
    later = module.Later

    first = capture([later(), later(), later()])
    # The failure is evaluated once per capture, not once per instance; then
    # each annotation once on its own (a probe class per annotation).
    assert [call for call in calls if call is later] == [later]
    assert len(calls) == 3
    assert id(later) not in _fields._HINTS  # and not cached for the process
    assert all(item.reason == "unreadable" for item in first.head)
    assert "s3cret" not in render_python(first)

    module.Missing = str
    calls.clear()
    assert render_python(capture(later())) == "Later(name='n')"  # the next capture tries again
    assert calls == [later]
    calls.clear()
    assert render_python(capture(later())) == "Later(name='n')"
    assert calls == []  # and the success is cached


class _Unhashable(type):
    """A class that fails when hashed or compared, once ``armed`` is set.

    Not armed while the class is being defined: ``@dataclass`` itself compares
    the class on some Python versions (3.12.3: ``inspect.signature`` runs
    ``cls in (type, object)``), and that is not the code under test.
    """

    armed = False

    def __hash__(cls) -> int:
        if _Unhashable.armed:
            raise RuntimeError("class hashed")
        return id(cls)

    def __eq__(cls, other: object) -> bool:
        if _Unhashable.armed:
            raise RuntimeError("class compared")
        return cls is other


def test_dataclass_hint_cache_never_hashes_or_compares_the_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass
    class Guarded(metaclass=_Unhashable):
        token: Annotated[str, hidden] = "s3cret"
        name: str = "n"

    instance = Guarded()
    monkeypatch.setattr(_Unhashable, "armed", True)
    with pytest.raises(RuntimeError, match="class hashed"):
        hash(Guarded)  # the guard is live for the captures below
    for _ in range(2):
        snapshot = capture(instance)
        assert isinstance(snapshot, Object) and snapshot.complete
        assert [name for name, _ in snapshot.fields] == ["name"]


def test_dataclass_string_annotations_without_markers_capture() -> None:
    snapshot = capture(_annotation_aliases.Visible(nested=[4]))

    assert isinstance(snapshot, Object) and snapshot.complete
    assert json.loads(render_json(snapshot, max_chars=2000)) == {
        "xs": [1, 2],
        "forward": None,
        "constrained": 3,
        "nested": [4],
        "shown": "shown",
        "documented": "doc",
        "inner": [],
    }


def test_dataclass_inherited_string_annotation_resolves_in_its_own_module() -> None:
    @dataclass
    class Child(_annotation_aliases.AliasAnnotated):  # A is not a name in this module
        extra: str = "e"

    rendered = render_json(capture(Child()), max_chars=2000)

    assert json.loads(rendered) == {"ok": 1, "extra": "e"}


def _load_aliases_copy(name: str) -> Any:
    """A fresh copy of ``_annotation_aliases`` under ``name`` (kept out of ``sys.modules``)."""
    import importlib.util

    loader_spec = importlib.util.spec_from_file_location(name, _annotation_aliases.__file__)
    assert loader_spec is not None and loader_spec.loader is not None
    module = importlib.util.module_from_spec(loader_spec)
    sys.modules[name] = module
    try:
        loader_spec.loader.exec_module(module)
    finally:
        del sys.modules[name]  # e.g. a plugin loader that drops the module afterwards
    return module


def _assert_alias_fields_fail_closed(value: Any) -> None:
    snapshot = capture(value)

    # Without the declaring module, get_type_hints can't resolve ``Annotated``:
    # every field that uses it is left out; ``ok: int`` still resolves.
    assert "S-" not in render_json(snapshot, max_chars=2000)
    assert isinstance(snapshot, Object)
    assert snapshot.fields == (("ok", Scalar(1)),)
    assert not snapshot.complete and snapshot.reason == "unreadable"


def test_dataclass_alias_marker_in_a_module_not_in_sys_modules_fails_closed() -> None:
    module = _load_aliases_copy("_snapshot_unloaded_aliases")
    assert "_snapshot_unloaded_aliases" not in sys.modules

    _assert_alias_fields_fail_closed(module.AliasBoth())
    _assert_alias_fields_fail_closed(module.WholeAlias())


def test_dataclass_alias_marker_with_a_reassigned_module_fails_closed() -> None:
    module = _load_aliases_copy("_snapshot_renamed_aliases")
    module.AliasBoth.__module__ = "_snapshot_no_such_module_anywhere"

    _assert_alias_fields_fail_closed(module.AliasBoth())


def test_dataclass_plain_annotations_without_a_module_fail_closed() -> None:
    module = _load_aliases_copy("_snapshot_unloaded_visible")

    snapshot = capture(module.Visible(nested=[4]))

    # Only builtins resolve without the module: ``xs: list[int]`` is kept.
    assert isinstance(snapshot, Object)
    assert [name for name, _ in snapshot.fields] == ["xs"]
    assert not snapshot.complete and snapshot.reason == "unreadable"


# --- cycles and repeated references -----------------------------------------------------


def test_cycles_become_refs_to_the_ancestor() -> None:
    inner: dict[str, Any] = {}
    outer = {"inner": inner}
    inner["back"] = outer

    snapshot = capture(outer)

    assert isinstance(snapshot, Mapping)
    inner_node = snapshot.head[0][1]
    assert isinstance(inner_node, Mapping)
    assert inner_node.head[0][1] == Ref("", "mapping")
    assert render_python(snapshot) == "{'inner': {'back': <cycle>}}"
    assert _attributes("output", snapshot)["nooa.output.preview.paths"] == ("/inner/back",)


def test_model_cycle_is_a_ref() -> None:
    @dataclass
    class Node:
        child: Any = None

    node = Node()
    node.child = node

    snapshot = capture(node)
    assert isinstance(snapshot, Object)
    assert snapshot.fields == (("child", Ref("", "object")),)


def test_repeated_references_are_expanded_each_time() -> None:
    shared = [1, 2]

    snapshot = capture({"a": shared, "b": shared, "c": (shared,)})

    assert render_python(snapshot) == "{'a': [1, 2], 'b': [1, 2], 'c': ([1, 2],)}"
    assert _attributes("output", snapshot)["nooa.output.preview.incomplete"] is False


# --- dataclasses ------------------------------------------------------------------------


def test_dataclass_declared_fields_in_order() -> None:
    @dataclass
    class Base:
        a: int = 1

    @dataclass
    class Child(Base):
        b: list[int] = field(default_factory=lambda: [2, 3])

    value = Child()
    object.__setattr__(value, "undeclared", "not shown")

    assert render_python(capture(value)) == "Child(a=1, b=[2, 3])"


def test_slotted_and_frozen_dataclasses() -> None:
    @dataclass(frozen=True, slots=True)
    class Frozen:
        a: int
        b: str

    assert render_python(capture(Frozen(1, "x"))) == "Frozen(a=1, b='x')"


def test_dataclass_class_object_is_a_class() -> None:
    @dataclass
    class Thing:
        a: int = 1

    snapshot = capture(Thing)  # the class, not an instance
    assert isinstance(snapshot, Object) and snapshot.kind == "python.class"
    assert render_python(snapshot).endswith(
        ".test_dataclass_class_object_is_a_class.<locals>.Thing'>"
    )


def test_dataclass_fields_obey_the_budget() -> None:
    @dataclass
    class Wide:
        a: str = "a" * 100
        b: str = "b" * 100

    snapshot = capture(Wide(), Limits(max_chars=60))
    text = render_json(snapshot, max_chars=60)

    assert len(text) <= 60
    assert isinstance(snapshot, Object) and not snapshot.complete


# --- registry ---------------------------------------------------------------------------


class Animal:
    def __init__(self, name: str) -> None:
        self.name = name


class Dog(Animal):
    pass


class Puppy(Dog):
    pass


@pytest.fixture
def registry():
    registered: list[type[Any]] = []

    def register(cls: type[Any], shape: Any) -> None:
        capture.register(cls, shape)
        registered.append(cls)

    yield register
    for cls in registered:
        capture.unregister(cls)


def _constant(value: Any) -> Any:
    """A shape that captures every instance as ``value`` (a text_like or array_like)."""
    if type(value) is str:
        return text_like(lambda v: len(value), lambda v, start, stop: value[start:stop])
    return array_like(lambda v: len(value), lambda v: iter(value))


def test_registered_shape_builds_through_capture(registry) -> None:
    registry(Animal, object_like({"name": lambda value: value.name}))

    assert render_python(capture([Animal("rex")])) == "[Animal(name='rex')]"


def test_nearest_registration_in_the_mro_wins(registry) -> None:
    registry(Animal, _constant("animal"))
    registry(Dog, _constant("dog"))

    assert render_python(capture(Animal("a"))) == "'animal'"
    assert render_python(capture(Dog("d"))) == "'dog'"
    assert render_python(capture(Puppy("p"))) == "'dog'"


def test_registering_again_replaces(registry) -> None:
    registry(Dog, _constant([1]))
    registry(Dog, _constant([2]))

    assert capture(Dog("d")) == Sequence("Dog", 1, (Scalar(2),))


def test_registration_overrides_pydantic_view_for_subclass(registry) -> None:
    class Model(BaseModel):
        secret: str = "x"

    registry(Model, object_like({}))

    assert render_python(capture(Model())) == "Model()"


def test_exception_in_an_accessor_is_unavailable(registry) -> None:
    def broken(value: Any) -> int:
        raise RuntimeError("boom")

    registry(Animal, array_like(broken, lambda value: []))

    snapshot = capture({"a": Animal("x")})
    assert isinstance(snapshot, Mapping)
    assert snapshot.head[0][1] == Unavailable("error", "Animal")
    attributes = _attributes("output", snapshot)
    assert attributes["nooa.output.preview.reasons"] == ("error",)


def test_budget_is_enforced_on_shape_items(registry) -> None:
    pulled: list[int] = []

    def endless(value: Any):
        index = 0
        while True:
            pulled.append(index)
            yield "x" * 20
            index += 1

    registry(Animal, array_like(lambda value: 10**12, endless))

    snapshot = capture(Animal("a"), Limits(max_chars=100, max_nodes=50))
    text = render_json(snapshot, max_chars=100)

    assert len(text) <= 100
    assert isinstance(snapshot, Sequence) and not snapshot.complete
    assert snapshot.length == 10**12 and snapshot.reason == "max_length"
    assert len(pulled) == len(snapshot.head) + 1  # stopped at the budget


def test_array_like_obeys_max_items_and_nodes(registry) -> None:
    registry(Animal, array_like(lambda value: 1_000_000, lambda value: range(1_000_000)))

    snapshot = capture(Animal("a"), Limits(max_items=3))
    assert isinstance(snapshot, Sequence)
    assert render_python(snapshot) == "Animal(len=1000000, [:3]=[0, 1, 2])"

    # Starved after the class namespaces (charged to max_nodes) are read.
    starved = capture(Animal("a"), Limits(max_nodes=20))
    assert isinstance(starved, Sequence) and starved.reason == "max_nodes"


def test_mapping_like_and_nested_values(registry) -> None:
    registry(
        Animal,
        mapping_like(lambda value: 2, lambda value: [("name", value.name), ("tags", ["a"])]),
    )

    assert render_python(capture(Animal("rex"))) == "Animal({'name': 'rex', 'tags': ['a']})"


def test_registered_self_reference_is_a_cycle(registry) -> None:
    registry(Animal, object_like({"me": lambda value: value}))

    snapshot = capture(Animal("a"))
    assert isinstance(snapshot, Object)
    assert snapshot.fields == (("me", Ref("", "object")),)


class _Node:
    def __init__(self, left: Any = None) -> None:
        self.left = left


def _node_depth(node: Any) -> int:
    """Nesting below ``node``: through an ``Object``'s fields and a ``Sequence``'s or ``Mapping``'s head and tail."""
    children = [child for _, child in getattr(node, "fields", ())]
    for part in ("head", "tail"):
        kept = getattr(node, part, ())
        if isinstance(kept, tuple):  # a Text's head and tail are str / bytes
            children += [child[1] if isinstance(child, tuple) else child for child in kept]
    return max([0] + [1 + _node_depth(child) for child in children])


def test_registered_recursive_type_respects_max_depth(registry) -> None:
    registry(_Node, object_like({"left": lambda n: n.left}))
    chain = None
    for _ in range(30):
        chain = _Node(chain)

    snapshot = capture(chain, Limits(max_depth=3))

    assert _node_depth(snapshot) == 3
    deepest = snapshot
    for _ in range(3):
        assert isinstance(deepest, Object)
        deepest = deepest.fields[0][1]
    assert isinstance(deepest, Object)
    assert deepest.fields == () and deepest.reason == "max_depth"


def test_registered_items_in_sequences_and_mappings_get_their_slot(registry) -> None:
    registry(
        _Node,
        array_like(
            lambda n: 1,
            lambda n: [n.left],
            fields={"by_key": lambda n: {"k": n.left}},
        ),
    )
    chain = None
    for _ in range(10):
        chain = _Node(chain)

    snapshot = capture(chain, Limits(max_depth=4))

    assert _node_depth(snapshot) <= 4
    assert isinstance(snapshot, Object)
    assert [name for name, _node in snapshot.fields] == ["by_key", "items"]
    items = snapshot.fields[1][1]
    assert isinstance(items, Sequence) and isinstance(items.head[0], Object)


def test_registered_cycle_ref_ids_use_field_paths(registry) -> None:
    registry(_Node, object_like({"left": lambda n: n.left}))
    a = _Node()
    b = _Node(a)
    a.left = b
    holder = _Node(a)

    snapshot = capture(holder)

    node = snapshot
    for _ in range(3):
        assert isinstance(node, Object)
        node = node.fields[0][1]
    assert node == Ref("/left", "object")


def test_register_needs_a_type() -> None:
    with pytest.raises(TypeError):
        capture.register("Animal", object_like({}))  # type: ignore[arg-type]


# --- untrusted equality ------------------------------------------------------


def test_unknown_field_type_metaclass_eq_never_runs() -> None:
    calls: list[str] = []

    class Meta(type):
        def __eq__(cls, other: object) -> bool:
            calls.append("metaclass __eq__")
            raise RuntimeError("untrusted metaclass equality executed")

        __hash__ = type.__hash__

    class Unknown(metaclass=Meta):
        pass

    @dataclass
    class Holder:
        value: object

    snapshot = capture(Holder(Unknown()))

    assert calls == []
    assert isinstance(snapshot, Object)
    assert snapshot.field("value") == Object("Unknown", ())  # a plain object with no attributes


class _CollidingKey:
    """A namespace key whose hash collides with a name capture looks up."""

    calls: ClassVar[list[object]] = []
    armed: ClassVar[bool] = True

    def __init__(self, name: str) -> None:
        self.name = name

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        if not _CollidingKey.armed:
            return False  # setting the test up
        _CollidingKey.calls.append(other)
        raise RuntimeError("untrusted __eq__ executed")


@pytest.mark.parametrize(
    "value",
    [{1: "a", "1": "b"}, {"1": "a", 1: "b"}, {True: "a", "true": "b"}, {None: 1, "null": 2}],
)
def test_mapping_keys_that_collide_in_json_stop_the_mapping_at_capture(value: dict) -> None:
    # Capture stops at the colliding key, so it and render_json agree on what is kept.
    limits = Limits()
    snapshot = capture(value, limits)

    assert isinstance(snapshot, Mapping)
    assert snapshot.reason == "key" and snapshot.length == 2
    assert len(snapshot.head) == 1 and snapshot.head[0][0] == next(iter(value))
    rendered = render_json(snapshot, max_chars=limits.max_chars)
    first = dict([next(iter(value.items()))])
    assert json.loads(rendered) == json.loads(json.dumps(first))
    assert render_json(snapshot, max_chars=limits.max_chars) == render_json(
        capture(value, limits), max_chars=limits.max_chars
    )
    attributes = _attributes("output", snapshot)
    assert attributes["nooa.output.preview.paths"] == ("",)
    assert attributes["nooa.output.preview.reasons"] == ("key",)


def test_mapping_key_collision_between_head_and_tail_stops_the_tail() -> None:
    value = {"1": "a", **{f"k{i}": i for i in range(5)}, 1: "b"}

    snapshot = capture(value, Limits(max_items=4, tail_share=0.5))

    assert isinstance(snapshot, Mapping)
    assert snapshot.reason == "key"
    assert [key for key, _ in snapshot.head] == ["1", "k0"]
    assert snapshot.tail == ()  # the tail is read from the end: 1 collides with "1" at once


def test_tail_share_keeps_both_ends_when_the_budget_cuts_a_list() -> None:
    # A 400-char string keeps 99 + 99 under this budget; a 200-item list keeps both ends too.
    limits = Limits(max_chars=200, tail_share=0.5)
    text = capture("x" * 400, limits)
    assert isinstance(text, Text) and (len(text.head), len(text.tail)) == (99, 99)

    snapshot = capture(list(range(200)), limits)

    assert isinstance(snapshot, Sequence) and snapshot.reason == "max_length"
    assert snapshot.head and snapshot.tail
    assert [item.value for item in snapshot.head] == list(range(len(snapshot.head)))  # type: ignore[union-attr]
    assert [item.value for item in snapshot.tail] == list(range(200 - len(snapshot.tail), 200))  # type: ignore[union-attr]
    head_chars = len(json.dumps([item.value for item in snapshot.head]))  # type: ignore[union-attr]
    tail_chars = len(json.dumps([item.value for item in snapshot.tail]))  # type: ignore[union-attr]
    assert abs(head_chars - tail_chars) <= 10  # about the 0.5 share of the budget
    assert head_chars + tail_chars <= 200
    assert render_python(snapshot).startswith(f"list(len=200, [:{len(snapshot.head)}]=[0, 1, ")


def test_tail_share_keeps_both_ends_when_the_budget_cuts_a_dict() -> None:
    value = {f"key{index}": index for index in range(100)}

    snapshot = capture(value, Limits(max_chars=200, tail_share=0.25))

    assert isinstance(snapshot, Mapping) and snapshot.reason == "max_length"
    assert snapshot.head[0][0] == "key0" and snapshot.tail[-1] == ("key99", Scalar(99))
    assert len(snapshot.head) > len(snapshot.tail) > 0  # about 3 to 1


def test_tail_share_joins_the_ends_when_everything_fits() -> None:
    for value in ([1, 2, 3], ["a" * 60, "b" * 60, "c" * 60], {"a": 1, "b": 2}):
        limits = Limits(max_chars=200, tail_share=0.5)
        snapshot = capture(value, limits)
        assert snapshot == capture(value, Limits(max_chars=200))  # whole: as without tail_share
        assert snapshot.complete


def test_tail_share_gives_a_single_last_item_the_whole_budget() -> None:
    snapshot = capture(["x" * 400], Limits(max_chars=200, tail_share=0.5))

    assert isinstance(snapshot, Sequence) and snapshot.tail == ()
    assert snapshot.head == (capture("x" * 400, Limits(max_chars=198, tail_share=0.5)),)


def test_default_limits_keep_a_head_only_when_the_budget_cuts() -> None:
    snapshot = capture(list(range(200)), Limits(max_chars=200))

    assert isinstance(snapshot, Sequence) and snapshot.tail == ()
    assert [item.value for item in snapshot.head] == list(range(52))  # type: ignore[union-attr]


def test_class_namespace_foreign_key_is_never_compared() -> None:
    _CollidingKey.calls.clear()
    # Python 3.13 warns about the non-str namespace key and 3.12 does not;
    # the warning is incidental to what this test checks.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        unknown = type("Unknown", (), {_CollidingKey("__dataclass_fields__"): 1})

    snapshot = capture(unknown())

    assert _CollidingKey.calls == []
    assert _opaque(snapshot)  # an unreadable namespace fails closed


def test_safe_dict_survives_a_namespace_changing_during_the_key_check() -> None:
    from nooa.snapshot import _limits, _raw

    namespace = {f"k{index}": index for index in range(8)}
    code = _raw._safe_dict.__code__
    mutations: list[int] = []

    def local(frame: Any, event: str, arg: Any) -> Any:
        # Like an import in another thread: the dict grows while the key loop
        # runs (``key`` is bound once the loop has started).
        if event == "line" and "key" in frame.f_locals and len(mutations) < 4:
            namespace[f"added{len(mutations)}"] = 0
            mutations.append(1)
        return local

    def tracer(frame: Any, event: str, arg: Any) -> Any:
        return local if event == "call" and frame.f_code is code else None

    previous = sys.gettrace()
    sys.settrace(tracer)
    try:
        checked = _raw._safe_dict(namespace, namespace, _limits._State(_limits.DEFAULT_LIMITS))
    finally:
        sys.settrace(previous)

    assert len(mutations) == 4  # the dict did change while ``_safe_dict`` ran
    assert checked is not None
    assert {f"k{index}" for index in range(8)} <= set(checked)


def test_module_namespace_hostile_key_fails_closed(monkeypatch) -> None:
    import types

    module = types.ModuleType("_snapshot_hostile_module")
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class Secret:
        __module__ = module.__name__
        ok: int = 1
        token: Annotated[str, hidden] = "s3cret"  # a string annotation (PEP 563)

    Secret = dataclass(Secret)  # noqa: N806
    _CollidingKey.armed = False
    try:
        # First, so that a lookup of "Annotated" meets it before the real entry.
        module.__dict__[_CollidingKey("Annotated")] = 1  # type: ignore[index]
        module.__dict__["Annotated"] = Annotated
    finally:
        _CollidingKey.armed = True
    module.__dict__["hidden"] = hidden
    _CollidingKey.calls.clear()

    snapshot = capture(Secret())

    # Evaluating the annotations looks names up the way Python does; the
    # module's key raises during the lookup, so the class's hints are unreadable;
    # field by field, only the annotation that looks up the hostile name is.
    assert _CollidingKey.calls != []
    assert isinstance(snapshot, Object)
    if sys.version_info >= (3, 14):
        # Python 3.14's ForwardRef.evaluate copies the module namespace for every
        # annotation, so the hostile key raises for each field: all fail closed.
        assert snapshot.fields == ()
    else:
        assert snapshot.fields == (("ok", Scalar(1)),)
    assert not snapshot.complete and snapshot.reason == "unreadable"
    assert "s3cret" not in render_json(snapshot, max_chars=1000)


# --- caps


def test_bytes_capture_omits_a_code_point_beyond_max_string() -> None:
    value = "\U0001f600x".encode()

    snapshot = capture(value, Limits(max_string=1))

    assert isinstance(snapshot, Text)
    assert len(snapshot.head) + len(snapshot.tail) <= 1
    assert snapshot.omitted == len(value) and not snapshot.complete
    two_byte = capture("\u00e9\u00e9".encode(), Limits(max_string=3))
    assert (
        isinstance(two_byte, Text) and two_byte.head == "\u00e9".encode() and two_byte.omitted == 2
    )


def test_object_fields_obey_max_items() -> None:
    @dataclass
    class Data:
        a: int = 1
        b: int = 2
        c: int = 3

    class Model(BaseModel):
        a: int = 1
        b: int = 2

    cut = capture(Data(), Limits(max_items=1))
    assert isinstance(cut, Object)
    assert cut.fields == (("a", Scalar(1)),)
    assert not cut.complete and cut.reason == "max_items"
    model = capture(Model(), Limits(max_items=1))
    assert isinstance(model, Object) and [name for name, _ in model.fields] == ["a"]
    assert model.reason == "max_items"
    exact = capture(Data(), Limits(max_items=3))
    assert isinstance(exact, Object) and exact.complete and len(exact.fields) == 3
