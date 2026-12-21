# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A model switch checks the agent's requirements first; a load never crashes on them.

Also the session's notices and the level a child takes from the model it shares.
"""

import asyncio
import base64
import json

import pytest
from atom_test_agents import LeveledModelFactory, plain_agent_factory
from nooa_atom.session.items import ModelChangedUpdate, ReasoningChangedUpdate
from nooa_atom.session.registry import SessionRegistry
from nooa_atom.session.store import SessionStore
from nooa_atom.workspace.models import ModelConfigurationError

import nooa.llm as llm_types
from nooa.events import Task
from nooa.llm import ConfigError
from nooa.llm.testing import FAKE_CAPABILITIES, fake_llm
from nooa.llm_types import LLMResponse
from nooa.media import Image
from nooa.runtime.media_capture import media_to_content_block

LEVELS = ("low", "high")
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)


class CapsFactory:
    """An ``llm_factory``: aliases in ``text`` (as ``(alias, level)`` or alias) take no images.

    Aliases in ``no_tools`` take no tools.
    """

    def __init__(self, text=(), no_tools=()):
        self.text = set(text)
        self.no_tools = set(no_tools)
        self.loads = []

    def __call__(self, alias, workspace, **settings):
        level = settings.get("reasoning_level")
        self.loads.append((alias, dict(settings)))
        caps = FAKE_CAPABILITIES.model_copy(update={"reasoning_levels": LEVELS})
        if alias in self.text or (alias, level) in self.text:
            caps = caps.model_copy(update={"media_input": {}})
        if alias in self.no_tools:
            caps = caps.model_copy(update={"tools": False})
        return fake_llm(capabilities=caps, model=alias, strict=False)


def vision_options(root_options, model="vision"):
    return root_options.model_copy(
        update={"agent_spec": "atom_test_agents:VisionAgent", "model": model}
    )


def registry_with(sessions_dir, factory):
    return SessionRegistry(
        SessionStore(sessions_dir), agent_factory=plain_agent_factory, llm_factory=factory
    )


async def test_set_model_refuses_a_model_the_agent_cannot_use(root_options, sessions_dir):
    registry = registry_with(sessions_dir, CapsFactory(text={"text"}))
    try:
        session = await registry.create(vision_options(root_options))
        seen = []
        session.subscribe(seen.append)
        with pytest.raises(ConfigError, match="images"):
            await session.set_model("text")
        assert session.info.model == "vision"
        assert session._pending_model is None
        assert registry.store.get(session.id).model == "vision"
        assert not [u for u in seen if isinstance(u, ModelChangedUpdate)]
        assert session._agent.llm.model == "vision"
    finally:
        await registry.close_all()


async def test_set_model_refuses_a_model_without_tools_before_anything_changes(
    root_options, sessions_dir
):
    # The agent's turns run CodeAct, which passes tools on every call.
    registry = registry_with(sessions_dir, CapsFactory(no_tools={"plain"}))
    try:
        session = await registry.create(vision_options(root_options))
        before = session._agent.llm
        seen = []
        session.subscribe(seen.append)
        with pytest.raises(ConfigError, match="tools"):
            await session.set_model("plain")
        assert session.info.model == "vision"
        assert session._pending_model is None
        assert registry.store.get(session.id).model == "vision"
        assert not [u for u in seen if isinstance(u, ModelChangedUpdate)]
        assert session._agent.llm is before
        assert before.requests == [], "no model call was made"
    finally:
        await registry.close_all()


async def test_set_reasoning_refuses_a_level_whose_model_the_agent_cannot_use(
    root_options, sessions_dir
):
    registry = registry_with(sessions_dir, CapsFactory(text={("vision", "high")}))
    try:
        session = await registry.create(vision_options(root_options))
        seen = []
        session.subscribe(seen.append)
        with pytest.raises(ConfigError, match="images"):
            await session.set_reasoning("high")
        assert session.info.reasoning is None
        assert session._pending_model is None
        assert registry.store.get(session.id).reasoning is None
        assert not [u for u in seen if isinstance(u, ReasoningChangedUpdate)]
        await session.set_reasoning("low")  # a level the agent can use still works
        assert session.info.reasoning == "low"
    finally:
        await registry.close_all()


async def test_a_saved_model_the_agent_cannot_use_opens_the_session_without_it(
    root_options, sessions_dir
):
    registry = registry_with(sessions_dir, CapsFactory())
    try:
        root = await registry.create(vision_options(root_options))
    finally:
        await registry.close_all()
    # The alias still loads, but its entry no longer takes images.
    fresh = registry_with(sessions_dir, CapsFactory(text={"vision"}))
    try:
        loaded = await fresh.load(root.id)  # opens instead of failing
        assert loaded.info.model == "vision"
        notice = loaded.model_notice()
        assert notice is not None and "'vision'" in notice and "images" in notice
        assert loaded._loaded_llm is None
        await loaded.set_model("other")
        assert loaded.model_notice() is None
    finally:
        await fresh.close_all()


async def test_a_saved_model_the_agent_cannot_use_fails_to_open_when_the_class_model_fails_too(
    root_options, sessions_dir
):
    options = root_options.model_copy(
        update={"agent_spec": "atom_test_agents:ClassAliasVisionAgent", "model": "vision"}
    )
    registry = registry_with(sessions_dir, CapsFactory())
    try:
        root = await registry.create(options)
    finally:
        await registry.close_all()
    fresh = registry_with(sessions_dir, CapsFactory(text={"vision"}))
    try:
        # Its class's alias does not load either: an error naming the class and its alias.
        with pytest.raises(ConfigError, match=r"'vision'.*'class-alias-not-configured'") as caught:
            await fresh.load(root.id)
        assert "ClassAliasVisionAgent" in str(caught.value)
        assert root.id not in fresh.sessions
    finally:
        await fresh.close_all()


async def test_an_unreadable_model_config_while_building_the_agent_fails_the_load(
    root_options, sessions_dir
):
    # The saved model loads, but building the agent finds the model configuration unreadable:
    # the file must be repaired, so the load fails instead of opening without a model.
    registry = registry_with(sessions_dir, CapsFactory())
    try:
        root = await registry.create(vision_options(root_options))
    finally:
        await registry.close_all()
    builds = []

    def unreadable(options, storage):
        builds.append(options.llm)
        raise ModelConfigurationError("models.yaml can't be read; repair the file and try again")

    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=unreadable, llm_factory=CapsFactory()
    )
    try:
        with pytest.raises(ModelConfigurationError, match="repair the file"):
            await fresh.load(root.id)
        assert len(builds) == 1 and builds[0] is not None, "no rebuild without the model"
        assert root.id not in fresh.sessions
    finally:
        await fresh.close_all()


async def test_a_failed_reasoning_save_leaves_no_reload_pending(root_options, sessions_dir):
    registry = registry_with(sessions_dir, LeveledModelFactory())
    try:
        session = await registry.create(root_options.model_copy(update={"model": "alias-a"}))

        def broken(level):
            raise OSError("disk full")

        session.handle.set_reasoning = broken
        with pytest.raises(OSError, match="disk full"):
            await session.set_reasoning("high")
        assert session._pending_model is None
        assert session.info.reasoning is None
    finally:
        await registry.close_all()


async def test_a_saved_level_the_model_no_longer_offers_is_noticed(root_options, sessions_dir):
    registry = registry_with(sessions_dir, LeveledModelFactory())
    try:
        root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
        await root.set_reasoning("high")
    finally:
        await registry.close_all()

    class NoHigh(LeveledModelFactory):
        def __call__(self, alias, workspace, **settings):
            if settings.get("reasoning_level") == "high":
                raise ConfigError("model 'alias-a': reasoning level 'high' is not offered")
            return super().__call__(alias, workspace, **settings)

    fresh = registry_with(sessions_dir, NoHigh())
    try:
        loaded = await fresh.load(root.id)
        assert loaded.info.reasoning is None
        assert loaded._loaded_llm is not None
        notice = loaded.model_notice()
        assert notice is not None and "'high'" in notice and "model's default" in notice
        await loaded.set_reasoning("low")
        assert loaded.model_notice() is None
    finally:
        await fresh.close_all()


async def test_a_child_sharing_the_model_takes_its_reasoning_level(root_options, sessions_dir):
    registry = registry_with(sessions_dir, LeveledModelFactory())
    try:
        root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
        await root.set_reasoning("high")
        await root._apply_pending_model()
        child = await registry.create(root.options.inherit(name="kid"), parent_id=root.id)
        assert child.options.llm is root._loaded_llm
        assert child.info.reasoning == "high"
        assert child._loaded_level == "high"
        assert registry.store.get(child.id).reasoning == "high"
    finally:
        await registry.close_all()


class SwitchFactory:
    """An ``llm_factory``: ``a`` sees everything, ``b`` takes no media; other replay scopes.

    Every model ends each turn at once; ``made`` holds the loaded LLMs by alias.
    """

    def __init__(self):
        self.made = {}
        self.calls = 0

    def _done(self, request):
        self.calls += 1
        code = "return_result(Done(explanation='ok'))"
        return llm_types.Output(
            parts=(
                llm_types.ToolCall(
                    id=f"switch_{self.calls}",
                    name="execute_python",
                    arguments=json.dumps({"code": code}),
                ),
            )
        )

    def __call__(self, alias, workspace, **settings):
        caps = FAKE_CAPABILITIES
        if alias == "b":
            caps = caps.model_copy(update={"media_input": {}})
        model = fake_llm(*[self._done] * 10, capabilities=caps, model=alias)
        self.made.setdefault(alias, []).append(model)
        return model


def _parts(request):
    return [part for turn in request.turns if hasattr(turn, "parts") for part in turn.parts]


async def test_set_model_applies_the_history_rule_and_switching_back_restores_it(
    root_options, sessions_dir
):
    factory = SwitchFactory()
    registry = registry_with(sessions_dir, factory)
    try:
        session = await registry.create(root_options.model_copy(update={"model": "a"}))
        events = session._agent.event_manager
        image = Image.from_bytes(PNG, media_type="image/png")
        events.add(Task(prompt="Look at this", images=[media_to_content_block(image)]))
        stored = LLMResponse(
            parts=(
                llm_types.Reasoning(text="thinking", native={"sig": "a"}),
                llm_types.Text(text="A cat."),
            ),
            # The replay scope an LLM gives a FakeAdapter for model "a".
            replay_scope="nooa.llm.testing.FakeAdapter|default|a",
        )
        events.add(stored)

        await asyncio.wait_for(session.prompt("one"), 20)
        [model_a] = factory.made["a"]
        first = _parts(model_a.requests[-1])
        assert any(isinstance(p, Image) for p in first)
        assert llm_types.Reasoning(text="thinking", native={"sig": "a"}) in first

        await session.set_model("b")
        await asyncio.wait_for(session.prompt("two"), 20)
        [model_b] = factory.made["b"]
        seen_by_b = _parts(model_b.requests[-1])
        assert "[image/png not shown: this model doesn't take this media type]" in seen_by_b
        assert not any(isinstance(p, Image) for p in seen_by_b)
        assert not any(isinstance(p, llm_types.Reasoning) for p in seen_by_b), "A's reasoning"
        assert llm_types.Text(text="A cat.") in seen_by_b
        assert stored.output.parts[0].text == "thinking", "the stored turn is unchanged"

        await session.set_model("a")
        await asyncio.wait_for(session.prompt("three"), 20)
        model_a = factory.made["a"][-1]
        again = _parts(model_a.requests[-1])
        assert any(isinstance(p, Image) for p in again)
        assert llm_types.Reasoning(text="thinking", native={"sig": "a"}) in again
    finally:
        await registry.close_all()
