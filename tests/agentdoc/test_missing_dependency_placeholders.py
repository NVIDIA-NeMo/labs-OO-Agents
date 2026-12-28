# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""doc() keeps working when a module member is a missing-dependency placeholder (issue #704)."""

from __future__ import annotations

import types

from nooa.agentdoc import doc


class _MissingDependency:
    """Stand-in for libraries that bind optional imports to a raising placeholder.

    trimesh does this with ``trimesh.exceptions.ExceptionWrapper``: any attribute
    access raises the stored ImportError.
    """

    def __init__(self, exc: BaseException) -> None:
        object.__setattr__(self, "_exc", exc)

    def __getattribute__(self, name: str):
        if name in {"_exc", "__class__"}:
            return object.__getattribute__(self, name)
        raise object.__getattribute__(self, "_exc")

    def __call__(self, *args, **kwargs):
        raise object.__getattribute__(self, "_exc")


def _module_with_placeholder() -> types.ModuleType:
    module = types.ModuleType("fake_textures", "Textures that need Pillow for some features.")

    def load_texture(path: str) -> bytes:
        """Load a texture file."""
        return b""

    load_texture.__module__ = module.__name__
    module.load_texture = load_texture
    module.Image = _MissingDependency(ModuleNotFoundError("No module named 'PIL'"))
    return module


def test_module_page_renders_and_names_the_missing_dependency():
    out = doc(_module_with_placeholder())

    assert "load_texture" in out
    assert "Image = <unavailable: ModuleNotFoundError: No module named 'PIL'>" in out


def test_member_whose_getattr_raises_is_reported_not_raised():
    class _RaisingModule(types.ModuleType):
        def __getattr__(self, name: str):
            if name == "broken":
                raise ImportError("No module named 'shapely'")
            raise AttributeError(name)

    module = _RaisingModule("fake_creation", "Shape creation.")
    module.__all__ = ["box", "broken"]

    def box() -> None:
        """Make a box."""

    module.box = box

    out = doc(module)

    assert "box" in out
    assert "broken = <unavailable: ImportError: No module named 'shapely'>" in out


def test_multi_object_doc_with_a_placeholder_module():
    out = doc(_module_with_placeholder(), types)

    assert "<unavailable: ModuleNotFoundError" in out


def test_unprintable_error_still_gives_a_marker():
    class _BadError(ImportError):
        def __str__(self) -> str:
            raise RuntimeError("cannot format")

    module = _module_with_placeholder()
    module.Image = _MissingDependency(_BadError())

    out = doc(module)

    assert "Image = <unavailable: _BadError>" in out
    assert "load_texture" in out


def test_module_typed_member_that_fails_shows_its_marker():
    class _BrokenModule(types.ModuleType):
        @property
        def __name__(self):  # type: ignore[override]
            raise ImportError("No module named 'networkx'")

    module = _module_with_placeholder()
    module.nx = _BrokenModule("networkx_stub")

    out = doc(module)

    assert "nx = <unavailable: ImportError: No module named 'networkx'>" in out


def test_multiline_error_keeps_its_install_hint():
    module = _module_with_placeholder()
    module.Image = _MissingDependency(
        ModuleNotFoundError("No module named 'PIL'\nInstall it with: pip install pillow")
    )

    out = doc(module)

    assert (
        "Image = <unavailable: ModuleNotFoundError: No module named 'PIL' "
        "Install it with: pip install pillow>" in out
    )


class _NonCallableMissing:
    """Placeholder without __call__ that raises on any attribute access."""

    def __init__(self, exc: BaseException) -> None:
        object.__setattr__(self, "_exc", exc)

    def __getattribute__(self, name: str):
        if name in {"_exc", "__class__"}:
            return object.__getattribute__(self, name)
        raise object.__getattribute__(self, "_exc")


def test_class_page_shows_callable_placeholder_attribute():
    class Renderer:
        """Draws meshes."""

        Image = _MissingDependency(ModuleNotFoundError("No module named 'PIL'"))

        def draw(self) -> None:
            """Draw the mesh."""

    out = doc(Renderer)

    assert "draw" in out
    assert "Image" in out
    assert "<unavailable: ModuleNotFoundError: No module named 'PIL'>" in out


def test_class_page_shows_non_callable_placeholder_attribute():
    class Exporter:
        """Writes files."""

        backend = _NonCallableMissing(ImportError("No module named 'shapely'"))

    out = doc(Exporter)

    assert "backend" in out
    assert "<unavailable: ImportError: No module named 'shapely'>" in out


class _MissingEverything(_MissingDependency):
    """A placeholder that also raises on ``__class__``, so isinstance() fails too."""

    def __getattribute__(self, name: str):
        if name == "_exc":
            return object.__getattribute__(self, name)
        raise object.__getattribute__(self, "_exc")


def test_class_page_shows_annotated_placeholder_default():
    class Mesh:
        """A mesh."""

        backend: object = _MissingDependency(ImportError("No module named 'shapely'"))

    out = doc(Mesh)

    assert "backend" in out
    assert "<unavailable: ImportError: No module named 'shapely'>" in out


def test_class_page_renders_when_placeholder_also_hides_its_class():
    class Mesh:
        """A mesh."""

        plain = _MissingEverything(ImportError("No module named 'networkx'"))
        annotated: object = _MissingEverything(ImportError("No module named 'shapely'"))

        def area(self) -> float:
            """Surface area."""
            return 0.0

    out = doc(Mesh)

    assert "area" in out
    assert "<unavailable: ImportError: No module named 'networkx'>" in out
    assert "<unavailable: ImportError: No module named 'shapely'>" in out


def test_placeholder_shadowing_a_base_method_keeps_the_page_working():
    class Base:
        """A base class."""

        def Image(self) -> None:
            """Open an image."""

    class Child(Base):
        """Hides Base.Image behind a missing dependency."""

        Image = _MissingEverything(ModuleNotFoundError("No module named 'PIL'"))

        def size(self) -> int:
            """Size."""
            return 0

    out = doc(Child)

    assert "size" in out
    assert "Open an image." not in out
    assert "<unavailable: ModuleNotFoundError: No module named 'PIL'>" in out


async def test_error_preview_limits_come_from_the_config_in_force():
    from nooa import Agent
    from nooa.config import TruncationConfig
    from nooa.unifiedllm import FakeLLMClient

    message = "start-" + "x" * 500 + "-the-end"
    module = types.ModuleType("fake_long", "A module.")
    module.Image = _MissingDependency(ModuleNotFoundError(message))

    class Probe(
        Agent,
        llm=FakeLLMClient.with_tool_call("execute_python", {"code": "return_result(1)"}),
        truncation=TruncationConfig(doc_unavailable_head_chars=6, doc_unavailable_tail_chars=8),
    ):
        async def page(self) -> str:
            return doc(module)

    agent = Probe()
    try:
        out = await agent.page()
    finally:
        await agent.aclose()

    assert "start-" in out
    assert "-the-end" in out
    assert "x" * 50 not in out


def test_class_with_only_placeholder_members_renders():
    """The compiled-type check must not probe a placeholder unguarded."""

    class OnlyMissing:
        """Nothing but a placeholder."""

        plain = _MissingEverything(ImportError("No module named 'networkx'"))

    out = doc(OnlyMissing)

    assert "OnlyMissing" in out


def test_placeholder_passed_directly_to_doc_is_reported():
    out = doc(_MissingEverything(ImportError("No module named 'shapely'")))

    assert "<unavailable: ImportError: No module named 'shapely'>" in out


def test_instance_page_keeps_the_unavailable_class_default():
    class Mesh:
        """A mesh."""

        annotated: object = _MissingEverything(ImportError("No module named 'shapely'"))

        def area(self) -> float:
            """Surface area."""
            return 0.0

    out = doc(Mesh())

    assert "area" in out
    assert "<unavailable: ImportError: No module named 'shapely'>" in out


def test_instance_page_keeps_the_unavailable_default_of_a_class_field():
    class Mesh:
        """A mesh."""

        backend: object = _MissingDependency(ImportError("No module named 'shapely'"))

    out = doc(Mesh())

    assert "backend" in out
    assert "<unavailable: ImportError: No module named 'shapely'>" in out


def test_a_list_with_a_placeholder_keeps_its_other_members():
    class Healthy:
        """A healthy class."""

        def run(self) -> None:
            """Run it."""

    out = doc([Healthy, _MissingEverything(ImportError("No module named 'missing'"))])

    assert "class Healthy" in out
    assert "Run it." in out
    assert "<unavailable: ImportError: No module named 'missing'>" in out


def test_a_list_that_fails_to_iterate_becomes_one_marker():
    class Broken(list):
        def __iter__(self):
            raise ImportError("No module named 'missing'")

    out = doc(Broken([1]))

    assert "<unavailable: ImportError: No module named 'missing'>" in out


def test_instance_page_reports_a_placeholder_stored_on_the_instance():
    class Mesh:
        """A mesh."""

        backend: object

        def __init__(self) -> None:
            self.backend = _MissingEverything(ImportError("No module named 'shapely'"))

    out = doc(Mesh())

    assert "backend" in out
    assert "<unavailable: ImportError: No module named 'shapely'>" in out


def test_field_annotation_naming_a_placeholder_keeps_the_class_page(monkeypatch):
    import sys

    module = types.ModuleType("fake_mesh_types")
    module.Foo = _MissingEverything(ImportError("No module named 'shapely'"))
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class Mesh:
        """A mesh."""

        bad: Missing  # noqa: F821 - cannot resolve, so the raw string annotations stay
        item: Foo  # noqa: F821

    Mesh.__module__ = module.__name__

    out = doc(Mesh)

    assert "item" in out
    assert "bad" in out
