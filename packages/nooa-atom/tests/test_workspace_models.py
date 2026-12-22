# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A session reads the model configuration of its own workspace."""

import os
import time
from pathlib import Path

import pytest
from atom_test_agents import EchoAgent
from nooa_atom.agent.factory import default_llm_factory
from nooa_atom.session.options import SessionOptions
from nooa_atom.session.registry import SessionRegistry
from nooa_atom.session.store import SessionStore
from nooa_atom.workspace.models import (
    load_workspace_llm,
    model_config_files,
    workspace_models,
)

from nooa.llm import LLM, ConfigError


def write_models(path: Path, **aliases: str) -> Path:
    """Write an ``model_config.yaml`` mapping each alias to an ``openai-chat`` model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["models:"]
    for alias, model in aliases.items():
        lines += [f"  {alias}:", "    adapter: openai-chat", f"    model: {model}"]
        # Atom's turns run CodeAct, which needs tools.
        lines += ["    capabilities:", "      tools: true"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # A same-size rewrite within one clock tick must still be seen.
    stamp = time.time_ns() + 2_000_000_000
    os.utime(path, ns=(stamp, stamp))
    return path


def workspace_file(workspace: Path) -> Path:
    return workspace / ".nooa" / "model_config.yaml"


@pytest.fixture(autouse=True)
def _no_outside_config(tmp_path, monkeypatch):
    """No env file and an empty package-project directory unless a test adds one.

    The ``openai-chat`` models these tests build read ``OPENAI_API_KEY``; CI has none.
    """
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path / "package-project"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


@pytest.fixture
def workspace(tmp_path):
    path = tmp_path / "workspace"
    path.mkdir()
    return path


def test_a_workspace_only_alias_is_offered_and_resolves(workspace):
    write_models(workspace_file(workspace), mine="openai/mine-model")
    assert workspace_models(workspace)["mine"]["model"] == "openai/mine-model"
    llm = load_workspace_llm("mine", workspace)
    assert isinstance(llm, LLM) and llm.model == "openai/mine-model"


def test_a_workspace_model_loads_with_the_settings_and_no_limiter(workspace):
    write_models(workspace_file(workspace), mine="mine-model")
    llm = load_workspace_llm("mine", workspace, max_output_tokens=2048)
    assert llm.max_output_tokens == 2048
    assert llm._limiter is None  # unlimited admission, as before nooa.llm


def test_a_workspace_model_carries_its_reasoning_level_for_traces(workspace):
    path = workspace_file(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "models:\n  mine:\n    adapter: openai-chat\n    model: mine-model\n"
        "    capabilities:\n      reasoning_levels: [low, high]\n",
        encoding="utf-8",
    )
    assert load_workspace_llm("mine", workspace, reasoning_level="high").reasoning_level == "high"
    assert load_workspace_llm("mine", workspace).reasoning_level is None


def test_an_alias_added_later_is_seen_without_a_restart(workspace):
    write_models(workspace_file(workspace), first="openai/first")
    assert "second" not in workspace_models(workspace)
    write_models(workspace_file(workspace), first="openai/first", second="openai/second")
    assert workspace_models(workspace)["second"]["model"] == "openai/second"


def test_a_workspace_file_created_later_is_seen(workspace):
    assert "mine" not in workspace_models(workspace)
    write_models(workspace_file(workspace), mine="openai/mine-model")
    assert "mine" in workspace_models(workspace)


def test_unchanged_files_are_not_read_again(workspace, monkeypatch):
    from nooa.llm import loader

    write_models(workspace_file(workspace), mine="openai/mine-model")
    workspace_models(workspace)
    reads: list[Path] = []
    real = loader.read_llm_config
    monkeypatch.setattr(loader, "read_llm_config", lambda files: reads.extend(files) or real(files))
    workspace_models(workspace)
    assert reads == []


def test_the_env_file_wins_then_the_workspace_then_the_user(
    workspace, tmp_path, _user_dir, monkeypatch
):
    user = write_models(_user_dir / "model_config.yaml", shared="openai/user", only_user="u")
    project = write_models(tmp_path / "package-project" / "model_config.yaml", shared="openai/pkg")
    own = write_models(workspace_file(workspace), shared="openai/workspace")
    assert workspace_models(workspace)["shared"]["model"] == "openai/workspace"
    assert workspace_models(workspace)["only_user"]["model"] == "u"
    assert model_config_files(workspace) == [user.resolve(), project.resolve(), own.resolve()]

    env = write_models(tmp_path / "env.yaml", shared="openai/env")
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(env))
    assert workspace_models(workspace)["shared"]["model"] == "openai/env"
    assert model_config_files(workspace)[-2:] == [own.resolve(), env.resolve()]


def test_an_alias_of_workspace_a_does_not_resolve_in_workspace_b(tmp_path):
    one, two = tmp_path / "a", tmp_path / "b"
    write_models(workspace_file(one), a_only="openai/a-model")
    two.mkdir()
    assert "a_only" in workspace_models(one)
    assert "a_only" not in workspace_models(two)
    assert load_workspace_llm("a_only", one).model == "openai/a-model"
    # Not an alias in B: a config error naming it (no fallback to a provider model name).
    with pytest.raises(ConfigError, match="a_only"):
        load_workspace_llm("a_only", two)


def test_the_default_llm_factory_resolves_workspace_aliases(tmp_path):
    one, two = tmp_path / "a", tmp_path / "b"
    write_models(workspace_file(one), a_only="openai/a-model")
    two.mkdir()
    make = default_llm_factory()
    assert make("a_only", one).model == "openai/a-model"
    with pytest.raises(ConfigError, match="a_only"):
        make("a_only", two)


def test_the_default_llm_factory_resolves_the_default_alias(tmp_path, monkeypatch):
    write_models(workspace_file(tmp_path), fallback="openai/f")
    monkeypatch.setenv("NOOA_MODEL", "fallback")
    make = default_llm_factory()
    assert make.resolve(None, tmp_path) == "fallback"
    assert make.resolve("other", tmp_path) == "other"
    assert make(None, tmp_path).model == "openai/f"


async def test_a_headless_registry_builds_a_workspace_only_alias(workspace, tmp_path):
    """The registry a headless host builds with default_llm_factory() (run_task does).

    The model's capabilities list its reasoning levels, which the ACP reasoning option shows.
    """
    own = workspace_file(workspace)
    own.parent.mkdir()
    own.write_text(
        "models:\n  mine:\n    adapter: openai-chat\n    model: openai/mine-model\n"
        "    capabilities:\n      tools: true\n      reasoning_levels: [low, high]\n"
    )
    registry = SessionRegistry(
        SessionStore(tmp_path / "sessions"),
        agent_factory=lambda options, storage: EchoAgent(storage=storage, llm=options.llm),
        llm_factory=default_llm_factory(),
    )
    try:
        root = await registry.create(
            SessionOptions(workspace=workspace, agent_spec="echo", model="mine")
        )
        assert root.info.model == "mine"
        assert root._agent.llm.model == "openai/mine-model"
        assert root.model_info().reasoning_levels == ["low", "high"]
    finally:
        await registry.close_all()


def test_an_old_llm_config_file_is_not_read_and_the_error_says_to_reconnect(workspace):
    old = write_models(workspace / ".nooa" / "llm_config.yaml", mine="openai/mine-model")
    assert workspace_models(workspace) == {}
    with pytest.raises(ConfigError, match=r"set them up again with `nooa connect`") as info:
        load_workspace_llm("mine", workspace)
    assert str(old) in str(info.value)


@pytest.mark.parametrize("content", ["models: [", "models: []", "[not, a, mapping]"])
def test_a_model_config_that_cannot_be_read_is_its_own_error_and_recovers(workspace, content):
    from nooa_atom.workspace.models import ModelConfigurationError

    path = write_models(workspace_file(workspace), healthy="openai/gpt-4o")
    assert "healthy" in workspace_models(workspace)
    path.write_text(content, encoding="utf-8")
    for _ in range(2):  # not cached as an empty configuration
        with pytest.raises(ModelConfigurationError, match="repair the file and try again"):
            workspace_models(workspace)
    # Still a ConfigError for callers that catch any model configuration error.
    assert issubclass(ModelConfigurationError, ConfigError)
    write_models(path, healthy="openai/gpt-4o")
    assert "healthy" in workspace_models(workspace)


@pytest.mark.parametrize("warm", [False, True])
def test_an_unreadable_model_config_is_not_cached_as_empty(workspace, monkeypatch, warm):
    from nooa_atom.workspace.models import ModelConfigurationError

    path = write_models(workspace_file(workspace), healthy="openai/gpt-4o")
    if warm:
        assert "healthy" in workspace_models(workspace)
    # A changed file, so a warm cache is read again.
    write_models(path, healthy="openai/gpt-4o", added="openai/gpt-4o")
    read_text = Path.read_text

    def unreadable(self, *args, **kwargs):
        if self.resolve() == path.resolve():
            raise PermissionError("temporarily unreadable")
        return read_text(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", unreadable)
        with pytest.raises(ModelConfigurationError, match="temporarily unreadable"):
            workspace_models(workspace)
    assert set(workspace_models(workspace)) == {"healthy", "added"}


def test_an_unknown_alias_is_not_a_configuration_read_error(workspace):
    from nooa_atom.workspace.models import ModelConfigurationError

    write_models(workspace_file(workspace), healthy="openai/gpt-4o")
    with pytest.raises(ConfigError) as caught:
        load_workspace_llm("removed", workspace)
    assert not isinstance(caught.value, ModelConfigurationError)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can open any folder")
def test_an_override_file_that_cannot_be_checked_is_an_error_not_skipped(
    workspace, tmp_path, _user_dir, monkeypatch
):
    from nooa_atom.workspace.models import ModelConfigurationError

    write_models(_user_dir / "model_config.yaml", pick="from-user")
    locked = tmp_path / "locked"
    override = write_models(locked / "models.yaml", pick="from-override")
    missing = tmp_path / "missing.yaml"
    monkeypatch.setenv("NOOA_MODEL_CONFIG", f"{missing},{override}")
    assert workspace_models(workspace)["pick"]["model"] == "from-override"
    locked.chmod(0)
    try:
        # Not the user's entry in its place: the override can't be checked.
        with pytest.raises(ModelConfigurationError, match="models.yaml"):
            workspace_models(workspace)
    finally:
        locked.chmod(0o700)
    # A file that does not exist is still skipped.
    assert workspace_models(workspace)["pick"]["model"] == "from-override"


_SECRET_CASES = [
    # A flow mapping that is never closed.
    "models:\n  a: {api_key: sk-SECRET-123, adapter: fake\n",
    # An alias, a plain tag and a tag with escaped quotes the parser quotes back.
    "models:\n  a:\n    api_key: *sk-SECRET-123\n",
    "models:\n  a:\n    api_key: !sk-SECRET-123 x\n",
    "models:\n  a:\n    api_key: !a%27sk-SECRET-123%22 x\n",
    # A quoted value that is never closed.
    "models:\n  a:\n    api_key: 'sk-SECRET-123\n",
]


def _chain_text(exc: BaseException) -> str:
    import traceback

    return "".join(traceback.format_exception(exc))


@pytest.mark.parametrize("content", _SECRET_CASES)
def test_a_config_value_is_not_quoted_in_the_error_or_the_log(workspace, content, caplog):
    from nooa_atom.workspace.models import ModelConfigurationError

    path = workspace_file(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    with caplog.at_level("DEBUG"), pytest.raises(ModelConfigurationError) as caught:
        workspace_models(workspace)
    message = str(caught.value)
    assert "SECRET" not in message
    assert "SECRET" not in caplog.text
    # Nothing chained keeps the parser's text, which quotes the source.
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert "SECRET" not in _chain_text(caught.value)
    assert f"invalid YAML at {path.resolve()} line " in message and " column " in message


async def test_the_reflection_log_does_not_quote_a_broken_config(workspace, caplog):
    from nooa_atom.agent.agent import AtomAgent

    from nooa.llm.testing import fake_llm

    path = workspace_file(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_SECRET_CASES[3], encoding="utf-8")
    agent = AtomAgent(cwd=workspace, llm=fake_llm(strict=False))
    try:
        agent.set_model_loader(lambda **settings: load_workspace_llm("a", workspace, **settings))
        with caplog.at_level("DEBUG"):
            assert agent._reflection_model() is agent.llm
        assert "The reflection's model could not be loaded" in caplog.text
        assert "invalid YAML at " in caplog.text
        assert "SECRET" not in caplog.text
    finally:
        await agent.aclose()


def test_the_implicit_default_skips_a_decision_model_entry(workspace):
    from nooa_atom.workspace.models import default_model

    path = workspace_file(workspace)
    path.parent.mkdir(parents=True)
    path.write_text(
        "models:\n"
        "  ranker:\n    adapter: openai-decisions\n    model: some/ranker\n"
        "  chat:\n    adapter: openai-chat\n    model: openai/chat\n"
        "    capabilities:\n      tools: true\n",
        encoding="utf-8",
    )
    # load_llm refuses a decision entry: the first LLM entry is the default.
    assert default_model(workspace) == "chat"
