# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How agents, methods and standalone functions take their ``nooa.llm.LLM``.

A model alias is loaded with ``nooa.llm.load_llm`` from the model config (here a
temporary ``model_config.yaml`` with a scripted adapter), and requirements
(``require=``) are checked when the model is taken.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from nooa import Agent, strategy
from nooa.interactive import InteractiveAgent
from nooa.llm import AuthError, Capabilities, ConfigError, Need, Requirements
from nooa.llm.registry import register_adapter
from nooa.llm.testing import FakeAdapter, fake_llm
from nooa.strategies.codeact import CodeActStrategy
from nooa.strategies.predict import PredictStrategy
from tests.llm.loader_fakes import unregister

TEXT_ONLY = Capabilities()


def _answer(text: str) -> str:
    """A PredictStrategy reply for a ``-> str`` method."""
    return json.dumps({"value": text})


class ScriptedSettings(BaseModel):
    """Config schema of the scripted test adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    answers: list[str] = []


class ScriptedAdapter(FakeAdapter):
    """Plays the entry's ``answers`` as PredictStrategy replies."""

    def __init__(self, settings: ScriptedSettings, capabilities: Capabilities, **_: Any) -> None:
        super().__init__(
            *[_answer(text) for text in settings.answers],
            capabilities=capabilities,
            model=settings.model,
        )


class LockedAdapter(FakeAdapter):
    """Fails to build, as an adapter whose credentials are rejected does."""

    def __init__(self, settings: ScriptedSettings, capabilities: Capabilities, **_: Any) -> None:
        raise AuthError("the API key was rejected")


CONFIG = """
models:
  locked:
    adapter: locked
    model: locked-1
  scripted:
    adapter: scripted
    model: scripted-1
    answers: [first, second]
    capabilities:
      tools: true
  vision:
    adapter: scripted
    model: vision-1
    answers: [seen]
    capabilities:
      media_input:
        image/*: {inline: true}
"""


@pytest.fixture(autouse=True)
def model_config(tmp_path, monkeypatch):
    """Only a temporary model_config.yaml, with the scripted adapter registered."""
    register_adapter("scripted", adapter=ScriptedAdapter, settings=ScriptedSettings)
    register_adapter("locked", adapter=LockedAdapter, settings=ScriptedSettings)
    path = tmp_path / "model_config.yaml"
    path.write_text(CONFIG)
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(path))
    yield path
    unregister("scripted")
    unregister("locked")


class TestAgentLLM:
    @pytest.mark.asyncio
    async def test_alias_is_loaded_for_the_instance(self) -> None:
        class Writer(Agent, llm="scripted"):
            """Writes."""

            @strategy(PredictStrategy())
            async def word(self) -> str:
                """Return a word."""
                ...

        first, second = Writer(), Writer()
        assert first.llm.model == "scripted-1"
        assert first.llm is not second.llm, "each instance loads the alias"
        assert await first.word() == "first"

    def test_instance_alias(self) -> None:
        assert Agent(llm="vision").llm.model == "vision-1"

    def test_unknown_alias_names_the_agent(self) -> None:
        with pytest.raises(ConfigError, match=r"alias 'nope' for agent Agent: no model config"):
            Agent(llm="nope")

    def test_class_require_checked_when_the_alias_loads(self) -> None:
        class Viewer(Agent, llm="scripted", require=Need.IMAGES):
            """Looks at images."""

        with pytest.raises(ConfigError, match="lacks what is required: images"):
            Viewer()
        assert Viewer(llm="vision").llm.model == "vision-1"

    def test_given_llm_checked_against_require(self) -> None:
        with pytest.raises(ConfigError, match=r"for agent Agent lacks what is required: tools"):
            Agent(llm=fake_llm(capabilities=TEXT_ONLY), require=Need.TOOLS)

    def test_min_context_is_checked(self) -> None:
        with pytest.raises(ConfigError, match="context window of at least"):
            Agent(llm=fake_llm(capabilities=TEXT_ONLY), require=Requirements(min_context=1000))

    def test_other_load_failures_name_the_agent_and_keep_their_class(self) -> None:
        with pytest.raises(
            AuthError, match=r"llm= alias 'locked' for agent Agent: .*rejected"
        ) as info:
            Agent(llm="locked")
        assert isinstance(info.value.__cause__, AuthError)

    def test_require_must_be_flags_or_requirements(self) -> None:
        with pytest.raises(TypeError, match="require= must be Need flags or Requirements"):
            Agent(llm=fake_llm(), require="images")  # type: ignore[arg-type]

    def test_non_llm_value_rejected(self) -> None:
        with pytest.raises(TypeError, match="must be an LLM .* or a model alias, got int"):
            Agent(llm=42)  # type: ignore[arg-type]

    def test_set_llm_checks_require_and_keeps_the_old_model(self) -> None:
        agent = Agent(llm="vision", require=Need.IMAGES)
        before = agent.llm
        with pytest.raises(ConfigError, match="images"):
            agent.set_llm(fake_llm(capabilities=TEXT_ONLY))
        assert agent.llm is before
        assert agent.llm_requirements == Need.IMAGES

    def test_child_checks_the_parent_llm_against_its_own_require(self) -> None:
        from nooa.runtime.context_vars import _parent_agent_var

        parent = Agent(llm=fake_llm(capabilities=TEXT_ONLY))
        token = _parent_agent_var.set(parent)
        try:
            assert Agent().llm is parent.llm
            with pytest.raises(ConfigError, match="tools"):
                Agent(require=Need.TOOLS)
        finally:
            _parent_agent_var.reset(token)


class TestMethodLLM:
    @pytest.mark.asyncio
    async def test_strategy_alias_loaded_once_per_instance(self) -> None:
        class Mixed(Agent):
            """Uses another model for one method."""

            @strategy(PredictStrategy(), llm="scripted")
            async def word(self) -> str:
                """Return a word."""
                ...

        agent = Mixed(llm=fake_llm())
        assert await agent.word() == "first"
        assert await agent.word() == "second", "the loaded LLM is reused"

    @pytest.mark.asyncio
    async def test_strategy_require_checked_at_load(self) -> None:
        class Mixed(Agent):
            """Needs a vision model for one method."""

            @strategy(PredictStrategy(), llm="scripted", require=Need.IMAGES)
            async def look(self) -> str:
                """Return what you see."""
                ...

            @strategy(PredictStrategy(), llm="vision", require=Need.IMAGES)
            async def see(self) -> str:
                """Return what you see."""
                ...

        agent = Mixed(llm=fake_llm())
        with pytest.raises(ConfigError, match=r"alias 'scripted' for 'look'.*images"):
            await agent.look()
        assert await agent.see() == "seen"

    @pytest.mark.asyncio
    async def test_method_without_require_uses_the_agents(self) -> None:
        text_only = fake_llm(_answer("x"), capabilities=TEXT_ONLY)

        class Picky(Agent, require=Need.TOOLS):
            """Needs tools."""

            @strategy(PredictStrategy(), llm=lambda self: text_only)
            async def run(self) -> str:
                """Return a word."""
                ...

            @strategy(PredictStrategy(), llm=lambda self: text_only, require=Need(0))
            async def relaxed(self) -> str:
                """Return a word."""
                ...

        agent = Picky(llm=fake_llm())
        with pytest.raises(ConfigError, match=r"model 'fake-model' for 'run'.*tools"):
            await agent.run()
        assert await agent.relaxed() == "x", "a method's own require= wins"

    @pytest.mark.asyncio
    async def test_a_codeact_method_refuses_its_own_model_without_tools(self) -> None:
        text_only = fake_llm(capabilities=TEXT_ONLY)

        class Coder(Agent):
            """Writes code."""

            @strategy(CodeActStrategy(), llm=lambda self: text_only)
            async def code(self) -> str:
                """Return a word."""
                ...

            @strategy(PredictStrategy())
            async def word(self) -> str:
                """Return a word."""
                ...

        # The method has its own model, so the agent's may lack tools.
        agent = Coder(llm=fake_llm(_answer("x"), capabilities=TEXT_ONLY))
        assert await agent.word() == "x"
        with pytest.raises(ConfigError, match=r"model 'fake-model' for 'code'.*tools"):
            await agent.code()
        assert text_only.requests == [], "refused before anything is sent"

    @pytest.mark.asyncio
    async def test_call_site_llm_checked_against_the_method_require(self) -> None:
        class Viewer(Agent):
            """Looks at images."""

            @strategy(PredictStrategy(), require=Need.IMAGES)
            async def look(self) -> str:
                """Return what you see."""
                ...

        agent = Viewer(llm=fake_llm())
        with pytest.raises(ConfigError, match="images"):
            await agent.look(llm=fake_llm(capabilities=TEXT_ONLY))
        assert await agent.look(llm="vision") == "seen"

    @pytest.mark.asyncio
    async def test_method_require_checked_against_the_agents_llm(self) -> None:
        class Viewer(Agent):
            """Looks at images."""

            @strategy(PredictStrategy(), require=Need.IMAGES)
            async def look(self) -> str:
                """Return what you see."""
                ...

        # Refused when the model is taken, not first when the method runs.
        with pytest.raises(ConfigError, match="images"):
            Viewer(llm=fake_llm(_answer("x"), capabilities=TEXT_ONLY))
        agent = Viewer(llm=fake_llm())
        assert agent.llm_requirements == Need.IMAGES
        with pytest.raises(ConfigError, match="images"):
            agent.set_llm(fake_llm(capabilities=TEXT_ONLY))

    def test_decorator_rejects_a_bad_require(self) -> None:
        with pytest.raises(TypeError, match=r"@strategy\(require=\.\.\.\) on 'run'"):

            @strategy(PredictStrategy(), require=["images"])  # type: ignore[arg-type]
            async def run(self) -> str: ...


class TestStandaloneLLM:
    @pytest.mark.asyncio
    async def test_alias_and_require(self) -> None:
        @strategy(PredictStrategy(), llm="scripted")
        async def word() -> str:
            """Return a word."""
            ...

        @strategy(PredictStrategy(), llm="scripted", require=Need.IMAGES)
        async def look() -> str:
            """Return what you see."""
            ...

        assert await word() == "first"
        assert await word() == "second", "the wrapper reuses the loaded LLM"
        with pytest.raises(ConfigError, match=r"standalone function 'look'.*images"):
            await look()

    @pytest.mark.asyncio
    async def test_call_site_llm_checked_against_the_require(self) -> None:
        @strategy(PredictStrategy(), llm="vision", require=Need.IMAGES)
        async def look() -> str:
            """Return what you see."""
            ...

        with pytest.raises(ConfigError, match=r"model 'fake-model' for 'look'.*images"):
            await look(llm=fake_llm(_answer("x"), capabilities=TEXT_ONLY))
        assert await look() == "seen"

    @pytest.mark.asyncio
    async def test_given_llm_checked(self) -> None:
        @strategy(PredictStrategy(), llm=fake_llm(capabilities=TEXT_ONLY), require=Need.TOOLS)
        async def run() -> str:
            """Return a word."""
            ...

        with pytest.raises(ConfigError, match=r"for standalone function 'run'.*tools"):
            await run()


class TestInteractiveAgentModel:
    def test_no_default_model_at_import(self) -> None:
        import nooa.interactive as interactive

        assert not hasattr(interactive, "_DEFAULT_LLM")
        assert "_agent_llm" not in InteractiveAgent.__dict__

    @pytest.mark.asyncio
    async def test_built_without_llm_until_the_host_sets_one(self) -> None:
        agent = InteractiveAgent()
        try:
            with pytest.raises(RuntimeError, match="has no LLM yet"):
                agent.llm  # noqa: B018
            agent.set_llm(fake_llm())
            assert agent.llm.model == "fake-model"
        finally:
            await agent.aclose()

    @pytest.mark.asyncio
    async def test_alias(self) -> None:
        agent = InteractiveAgent(llm="scripted")
        try:
            assert agent.llm.model == "scripted-1"
        finally:
            await agent.aclose()

    @pytest.mark.asyncio
    async def test_codeact_needs_tools_so_a_model_without_them_is_refused(self) -> None:
        # InteractiveAgent's handle runs CodeAct, which passes tools on every call.
        assert InteractiveAgent().llm_requirements == Need.TOOLS
        with pytest.raises(ConfigError, match="lacks what is required: tools"):
            InteractiveAgent(llm=fake_llm(capabilities=TEXT_ONLY))
        with pytest.raises(ConfigError, match="lacks what is required: tools"):
            InteractiveAgent(llm="vision")  # an alias without tools fails at load
        agent = InteractiveAgent(llm=fake_llm())
        try:
            before = agent.llm
            with pytest.raises(ConfigError, match="tools"):
                agent.set_llm(fake_llm(capabilities=TEXT_ONLY))
            assert agent.llm is before
        finally:
            await agent.aclose()

    def test_plain_agent_still_needs_one(self) -> None:
        with pytest.raises(ValueError, match="No LLM available for Agent"):
            Agent()

    @pytest.mark.asyncio
    async def test_a_class_model_that_fails_is_an_error_for_an_optional_model_too(
        self,
    ) -> None:
        llm = fake_llm()

        class Loaded(InteractiveAgent, llm=llm):
            pass

        class Unloadable(InteractiveAgent, llm="not-configured"):
            pass

        class TextOnly(InteractiveAgent, llm=fake_llm(capabilities=TEXT_ONLY)):
            pass  # CodeAct needs tools

        class PlainUnloadable(Agent, llm="not-configured"):
            pass

        agent = Loaded()
        try:
            assert agent.llm is llm
        finally:
            await agent.aclose()
        # A model the class names must work: the agent does not start without it.
        with pytest.raises(ConfigError, match=r"class llm= alias 'not-configured'.*Unloadable"):
            Unloadable()
        with pytest.raises(ConfigError, match="TextOnly"):
            TextOnly()
        with pytest.raises(ConfigError, match="not-configured"):
            PlainUnloadable()


class TestSummarizerModel:
    @pytest.mark.asyncio
    async def test_follower_may_wait_for_the_parents_model(self) -> None:
        from nooa.agents.summarization import MethodSummarizer

        agent = InteractiveAgent()
        try:
            summarizer = MethodSummarizer.install(agent)
            assert summarizer._llm is None
            agent.set_llm(fake_llm())
            assert summarizer._summary_llm() is agent.llm
        finally:
            await agent.aclose()

    def test_no_llm_anywhere_fails_at_construction(self) -> None:
        from nooa.agents.summarization import MethodSummarizer

        class Decider:
            model = "decision-model"

            async def adecide(self, request: Any) -> Any: ...

        # A decision-only parent has no chat LLM and is not waiting for one.
        agent = Agent(decision_model=Decider())
        assert agent._llm is None
        with pytest.raises(ValueError, match="No LLM available for MethodSummarizer"):
            MethodSummarizer.install(agent)
