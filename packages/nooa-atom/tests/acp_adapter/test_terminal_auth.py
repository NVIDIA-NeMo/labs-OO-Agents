# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ACP terminal auth: ``nooa atom --connect`` runs the ``nooa connect`` wizard.

The wizard itself is mocked; nothing here touches the network.
"""

import json
import os
import time

import click
import click.testing
import pytest
import yaml
from acp import PROTOCOL_VERSION, RequestError, text_block
from acp.schema import (
    AgentMessageChunk,
    AuthCapabilities,
    ClientCapabilities,
    ConfigOptionUpdate,
    ElicitationCapabilities,
    ElicitationFormCapabilities,
)
from atom_test_agents import ModelFactory, ScriptedModels, reply
from nooa_atom.acp import terminal_auth
from nooa_atom.acp.protocol import initialize_response


@pytest.fixture(autouse=True)
def _no_installed_model_sources(monkeypatch):
    """Ignore model sources installed in the test environment (an installed ``nooa-atom`` registers OpenRouter)."""
    from nooa_atom.workspace import model_sources

    monkeypatch.setattr(model_sources, "_sources", [])
    yield
    model_sources.reset_model_sources()


TERMINAL = ClientCapabilities(auth=AuthCapabilities(terminal=True))
FORMS = ClientCapabilities(elicitation=ElicitationCapabilities(form=ElicitationFormCapabilities()))
FORMS_AND_TERMINAL = ClientCapabilities(
    auth=AuthCapabilities(terminal=True),
    elicitation=ElicitationCapabilities(form=ElicitationFormCapabilities()),
)
METHOD = {
    "id": "nooa-connect",
    "name": "Connect a model",
    "description": "Set up a model provider in a terminal",
    "type": "terminal",
    "args": ["--connect"],
}


@pytest.fixture(autouse=True)
def user_dir(tmp_path, monkeypatch):
    user = tmp_path / "user"
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user))
    monkeypatch.delenv("NOOA_MODEL", raising=False)
    monkeypatch.delenv("NEMO_OO_LLM_CONFIG", raising=False)
    # The saved models name this key variable; it stays unset, and a model
    # whose key is missing still counts as configured.
    monkeypatch.delenv("K", raising=False)
    return user


def _save_user_model(user_dir, alias="local", model="openai/m", api_base="https://api.test/v1"):
    user_dir.mkdir(parents=True, exist_ok=True)
    (user_dir / "llm_config.yaml").write_text(
        yaml.safe_dump(
            {"models": {alias: {"model_name": model, "api_base": api_base, "api_key_env": "K"}}}
        )
    )


def _auth_methods(capabilities):
    response = initialize_response(PROTOCOL_VERSION, client_capabilities=capabilities)
    return response.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True)[
        "authMethods"
    ]


# ---- advertising ---------------------------------------------------------------


def test_the_method_is_advertised_only_to_clients_that_run_terminal_auth():
    assert _auth_methods(TERMINAL) == [METHOD]
    assert _auth_methods(None) == []
    assert _auth_methods(ClientCapabilities()) == []
    assert _auth_methods(ClientCapabilities(auth=AuthCapabilities(terminal=False))) == []
    assert _auth_methods(FORMS) == []
    # Without the capability the answer is exactly the one before terminal auth.
    assert initialize_response(PROTOCOL_VERSION, client_capabilities=FORMS) == initialize_response(
        PROTOCOL_VERSION
    )


def test_the_wire_field_is_client_capabilities_auth_terminal():
    from acp.schema import InitializeRequest

    request = InitializeRequest.model_validate(
        {"protocolVersion": 1, "clientCapabilities": {"auth": {"terminal": True}}}
    )
    assert _auth_methods(request.client_capabilities) == [METHOD]


async def test_the_adapter_answers_initialize_with_the_method(make_adapter, client):
    adapter = await make_adapter(ScriptedModels({None: []}))
    plain = await adapter.initialize(PROTOCOL_VERSION, client_capabilities=FORMS)
    assert plain.auth_methods == []
    offered = await adapter.initialize(PROTOCOL_VERSION, client_capabilities=TERMINAL)
    assert [m.model_dump(mode="json", exclude_none=True) for m in offered.auth_methods] == [METHOD]


# ---- nooa atom --connect --------------------------------------------------------


@pytest.fixture
def no_server(monkeypatch):
    """--connect must not take over stdio or serve ACP."""

    def fail(*args, **kwargs):
        raise AssertionError("--connect started the ACP server")

    monkeypatch.setattr("nooa_atom.acp.cli.run", fail)
    monkeypatch.setattr("nooa_atom.acp.cli.reserve_stdio_for_acp", fail)


@pytest.fixture
def wizard(monkeypatch, user_dir):
    """Replace the CLI wizard: ``wizard.outcome`` is the alias to save, None, or an exception."""

    class Wizard:
        outcome: object = "local"
        calls: list[dict] = []

    def run_wizard(**options):
        Wizard.calls.append(options)
        if isinstance(Wizard.outcome, BaseException):
            raise Wizard.outcome
        if Wizard.outcome:
            _save_user_model(user_dir, Wizard.outcome, api_base="https://user:pw@api.test/v1?k=s")
        return Wizard.outcome

    Wizard.calls = []
    monkeypatch.setattr("nooa_cli.commands._connect_wizard.run_wizard", run_wizard)
    return Wizard


def _connect(*args):
    from nooa_atom.acp.cli import command

    return click.testing.CliRunner().invoke(command, ["--connect", *args])


def test_connect_exits_0_after_a_save_and_leaves_a_result_without_secrets(
    wizard, no_server, user_dir
):
    result = _connect()
    assert result.exit_code == 0, result.output
    saved = json.loads((user_dir / terminal_auth.RESULT_FILE).read_text())
    assert saved["alias"] == "local" and saved["model"] == "openai/m"
    # No user info, query or fragment from the URL; never a key.
    assert saved["server"] == "https://api.test/v1"
    assert set(saved) == {"alias", "model", "server", "saved_at"}
    assert (user_dir / terminal_auth.RESULT_FILE).stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    "outcome", [None, click.ClickException("checks failed"), click.Abort(), KeyboardInterrupt()]
)
def test_connect_exits_non_zero_when_nothing_was_saved(wizard, no_server, user_dir, outcome):
    # A result from an earlier run must not survive a cancelled or failed one.
    terminal_auth.write_result("old", "openai/old", "https://old.test")
    wizard.outcome = outcome
    result = _connect()
    assert result.exit_code != 0
    assert not (user_dir / terminal_auth.RESULT_FILE).exists()


def test_connect_runs_the_wizard_with_the_defaults_of_nooa_connect(wizard, no_server):
    from nooa_cli.commands.connect import command as nooa_connect

    assert _connect().exit_code == 0
    assert click.testing.CliRunner().invoke(nooa_connect, []).exit_code == 0
    via_acp, via_cli = wizard.calls
    assert via_acp == via_cli


# ---- first run: no model ----------------------------------------------------------


async def test_session_new_without_a_model_asks_terminal_clients_to_connect(
    make_adapter, workspace, user_dir
):
    adapter = await make_adapter(ScriptedModels({None: []}), capabilities=TERMINAL)
    with pytest.raises(RequestError) as failed:
        await adapter.new_session(str(workspace))
    assert failed.value.code == -32000
    # The wizard saved a model; the retried session/new (any process) succeeds.
    _save_user_model(user_dir)
    retry = await make_adapter(ScriptedModels({None: []}), capabilities=TERMINAL)
    assert (await retry.new_session(str(workspace))).session_id


async def test_session_new_without_a_model_is_unchanged_for_other_clients(make_adapter, workspace):
    adapter = await make_adapter(ScriptedModels({None: []}), capabilities=FORMS)
    assert (await adapter.new_session(str(workspace))).session_id


async def test_session_new_with_a_server_model_is_not_auth(make_adapter, workspace):
    adapter = await make_adapter(ScriptedModels({None: []}), capabilities=TERMINAL, model="m")
    assert (await adapter.new_session(str(workspace))).session_id


async def test_a_prompt_without_a_model_asks_terminal_clients_to_connect(
    make_adapter, workspace, user_dir
):
    _save_user_model(user_dir)
    adapter = await make_adapter(ScriptedModels({None: []}), capabilities=TERMINAL)
    session_id = (await adapter.new_session(str(workspace))).session_id
    (user_dir / "llm_config.yaml").unlink()
    with pytest.raises(RequestError) as failed:
        await adapter.prompt(session_id, [text_block("hello")])
    assert failed.value.code == -32000
    assert adapter.session(session_id).info.reply_count == 0


# ---- /connect -----------------------------------------------------------------------


async def _connect_prompt(adapter, session_id):
    return await adapter.prompt(session_id, [text_block("/connect")])


async def test_connect_fails_with_auth_required_then_reports_the_save(
    atom_adapter, workspace, client
):
    adapter = await atom_adapter([], capabilities=TERMINAL)
    session_id = (await adapter.new_session(str(workspace))).session_id
    with pytest.raises(RequestError) as failed:
        await _connect_prompt(adapter, session_id)
    assert failed.value.code == -32000
    # The client ran `nooa atom --connect` (it saved) and reconnected: a new
    # agent process, with no memory of the first /connect.
    await adapter.close()
    restarted = await atom_adapter([], capabilities=TERMINAL)
    session_id = (await restarted.new_session(str(workspace))).session_id
    terminal_auth.write_result("local", "openai/m", "https://key:secret@api.test/v1?x=1")
    before = len(client.updates(session_id, ConfigOptionUpdate))
    response = await _connect_prompt(restarted, session_id)
    assert response.stop_reason == "end_turn"
    text = "".join(client.texts(AgentMessageChunk, session_id))
    assert "Saved model alias local: openai/m at https://api.test/v1" in text
    assert "secret" not in text
    assert len(client.updates(session_id, ConfigOptionUpdate)) == before + 1
    assert restarted.session(session_id).info.reply_count == 0
    # One save answers one /connect: the next one asks again.
    with pytest.raises(RequestError) as again:
        await _connect_prompt(restarted, session_id)
    assert again.value.code == -32000


@pytest.mark.parametrize(
    "content",
    [
        None,  # no result: the wizard was cancelled or never ran
        "stale",
        "future",
        "not json",
        json.dumps({"alias": "", "saved_at": 0}),
        json.dumps(["local"]),
    ],
)
async def test_connect_without_a_fresh_result_asks_again(
    atom_adapter, workspace, user_dir, content
):
    adapter = await atom_adapter([], capabilities=TERMINAL)
    session_id = (await adapter.new_session(str(workspace))).session_id
    path = user_dir / terminal_auth.RESULT_FILE
    if content == "stale":
        terminal_auth.write_result(
            "local", "m", "", now=time.time() - terminal_auth.RESULT_MAX_AGE - 1
        )
    elif content == "future":
        terminal_auth.write_result("local", "m", "", now=time.time() + 3600)
    elif content is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    with pytest.raises(RequestError) as failed:
        await _connect_prompt(adapter, session_id)
    assert failed.value.code == -32000
    assert not path.exists()


async def test_session_new_drops_a_left_over_result(atom_adapter, workspace, user_dir):
    # First start: the wizard saved, session/new succeeded. A later /connect
    # must run the wizard, not report that old save.
    terminal_auth.write_result("local", "m", "")
    adapter = await atom_adapter([], capabilities=TERMINAL)
    session_id = (await adapter.new_session(str(workspace))).session_id
    assert not (user_dir / terminal_auth.RESULT_FILE).exists()
    with pytest.raises(RequestError):
        await _connect_prompt(adapter, session_id)


async def test_terminal_auth_wins_over_forms_for_connect(atom_adapter, workspace, client):
    adapter = await atom_adapter([], capabilities=FORMS_AND_TERMINAL)
    session_id = (await adapter.new_session(str(workspace))).session_id
    with pytest.raises(RequestError):
        await _connect_prompt(adapter, session_id)
    assert not [entry for entry in client.log if entry[0] == "elicitation"]


@pytest.mark.parametrize("capabilities", [None, FORMS])
async def test_clients_without_terminal_auth_keep_todays_connect(
    atom_adapter, workspace, client, user_dir, capabilities
):
    from nooa_atom.acp.server import _CONNECT_TEXT

    # Even a fresh result does not change their /connect.
    terminal_auth.write_result("local", "m", "")
    adapter = await atom_adapter([], capabilities=capabilities)
    session_id = (await adapter.new_session(str(workspace))).session_id
    response = await _connect_prompt(adapter, session_id)
    assert response.stop_reason == "end_turn"
    assert _CONNECT_TEXT in "".join(client.texts(AgentMessageChunk, session_id))
    assert not [entry for entry in client.log if entry[0] == "elicitation"]
    assert (user_dir / terminal_auth.RESULT_FILE).exists()


# ---- after a save: the session uses the saved alias ---------------------------------


@pytest.fixture
def saving_wizard(monkeypatch, user_dir):
    """The wizard's own save (``connect.write`` to the user registry), without its screens."""
    from nooa import paths
    from nooa.unifiedllm import connect

    class Wizard:
        alias = "second"

    def run_wizard(**options):
        connect.write(
            {
                "model_name": f"openai/{Wizard.alias}",
                "api_base": "https://api.test/v1",
                "api_key_env": "K",
            },
            paths.get_user_dir("llm_config.yaml"),
            alias=Wizard.alias,
        )
        return Wizard.alias

    monkeypatch.setattr("nooa_cli.commands._connect_wizard.run_wizard", run_wizard)
    return Wizard


class WorkspaceDefault(ModelFactory):
    """Like the server's factory: no alias means the workspace's default model."""

    def __call__(self, alias, workspace):
        from nooa_atom.workspace.models import default_model

        return super().__call__(alias or default_model(workspace), workspace)


def _model_option(config_options):
    (option,) = [option for option in config_options or [] if option.id == "model"]
    return option.current_value, [choice.value for choice in option.options]


async def _connected_session(make_adapter, workspace, user_dir, factory):
    """A session on ``first``; its /connect asks for auth and the wizard saves ``second``."""
    _save_user_model(user_dir, "first")
    adapter = await make_adapter(
        ScriptedModels({None: []}), capabilities=TERMINAL, llm_factory=factory
    )
    new = await adapter.new_session(str(workspace))
    assert _model_option(new.config_options) == ("first", ["first"])
    with pytest.raises(RequestError) as failed:
        await _connect_prompt(adapter, new.session_id)
    assert failed.value.code == -32000
    assert _connect().exit_code == 0  # the client runs `nooa atom --connect`
    return adapter, new.session_id


async def test_a_retried_connect_switches_the_session_to_the_saved_alias(
    make_adapter, workspace, client, user_dir, saving_wizard, no_server
):
    factory = WorkspaceDefault()
    adapter, session_id = await _connected_session(make_adapter, workspace, user_dir, factory)
    response = await _connect_prompt(adapter, session_id)
    assert response.stop_reason == "end_turn"
    assert adapter.session(session_id).info.model == "second"
    (update,) = client.updates(session_id, ConfigOptionUpdate)
    assert _model_option(update.config_options) == ("second", ["first", "second"])
    text = "".join(client.texts(AgentMessageChunk, session_id))
    assert "Saved model alias second: openai/second" in text
    assert "This session uses it from now on." in text


@pytest.mark.parametrize("then", ["prompt", "authenticate", "load", "new"])
async def test_the_saved_alias_is_used_without_a_second_connect(
    make_adapter, workspace, client, user_dir, saving_wizard, no_server, then
):
    factory = WorkspaceDefault({"second": [[reply("From the saved model.")]]})
    adapter, session_id = await _connected_session(make_adapter, workspace, user_dir, factory)
    if then == "prompt":
        response = await adapter.prompt(session_id, [text_block("hello")])
        assert response.stop_reason == "end_turn"
        texts = client.texts(AgentMessageChunk, session_id)
        assert texts[-1] == "From the saved model.\n\n"
        assert any("This session uses it from now on." in text for text in texts)
    elif then == "authenticate":
        await adapter.authenticate(terminal_auth.CONNECT_METHOD_ID)
    elif then == "load":
        # The client reconnected and loads the session again.
        await adapter.close_session(session_id)
        loaded = await adapter.load_session(str(workspace), session_id)
        assert _model_option(loaded.config_options) == ("second", ["first", "second"])
    else:
        # The client restarted the agent and started a new session.
        await adapter.close()
        adapter = await make_adapter(
            ScriptedModels({None: []}), capabilities=TERMINAL, llm_factory=factory
        )
        new = await adapter.new_session(str(workspace))
        session_id = new.session_id
        assert _model_option(new.config_options) == ("second", ["first", "second"])
    assert adapter.session(session_id).info.model == "second"
    if then in {"prompt", "authenticate"}:
        update = client.updates(session_id, ConfigOptionUpdate)[-1]
        assert _model_option(update.config_options) == ("second", ["first", "second"])
    # The save was taken: a later /connect runs the wizard again.
    with pytest.raises(RequestError):
        await _connect_prompt(adapter, session_id)


async def test_first_start_uses_the_saved_alias(
    make_adapter, workspace, user_dir, saving_wizard, no_server
):
    factory = WorkspaceDefault()
    adapter = await make_adapter(
        ScriptedModels({None: []}), capabilities=TERMINAL, llm_factory=factory
    )
    with pytest.raises(RequestError):
        await adapter.new_session(str(workspace))
    assert _connect().exit_code == 0
    new = await adapter.new_session(str(workspace))
    assert _model_option(new.config_options) == ("second", ["second"])
    assert adapter.session(new.session_id).info.model == "second"
    assert not (user_dir / terminal_auth.RESULT_FILE).exists()


async def test_an_alias_the_workspace_cannot_use_is_reported_not_switched_to(
    make_adapter, workspace, client, user_dir
):
    _save_user_model(user_dir, "first")
    adapter = await make_adapter(
        ScriptedModels({None: []}), capabilities=TERMINAL, llm_factory=WorkspaceDefault()
    )
    session_id = (await adapter.new_session(str(workspace))).session_id
    terminal_auth.write_result("elsewhere", "openai/x", "")
    await _connect_prompt(adapter, session_id)
    assert adapter.session(session_id).info.model == "first"
    assert "not in the model configuration" in "".join(client.texts(AgentMessageChunk, session_id))


async def test_a_fresh_save_of_the_current_alias_rebuilds_its_client(
    make_adapter, workspace, client, user_dir, monkeypatch
):
    from nooa_atom.acp import server

    _save_user_model(user_dir, "first")
    adapter = await make_adapter(
        ScriptedModels({None: []}), capabilities=TERMINAL, llm_factory=WorkspaceDefault()
    )
    session_id = (await adapter.new_session(str(workspace))).session_id
    session = adapter.session(session_id)
    session.info.model = "first"
    calls = []
    monkeypatch.setattr(server, "reload_saved_secrets", lambda: calls.append("secrets") or [])
    set_model = session.set_model

    async def recording(alias):
        calls.append(alias)
        await set_model(alias)

    monkeypatch.setattr(session, "set_model", recording)
    # The wizard replaced the entry of the session's own alias.
    _save_user_model(user_dir, "first", model="openai/replaced")
    terminal_auth.write_result("first", "openai/replaced", "")
    await _connect_prompt(adapter, session_id)
    assert calls == ["secrets", "first"]
    assert "This session uses it from now on." in "".join(
        client.texts(AgentMessageChunk, session_id)
    )


async def test_a_saved_alias_another_file_shadows_is_reported_not_switched_to(
    make_adapter, workspace, client, user_dir, tmp_path, monkeypatch
):
    _save_user_model(user_dir, "first")
    adapter = await make_adapter(
        ScriptedModels({None: []}), capabilities=TERMINAL, llm_factory=WorkspaceDefault()
    )
    session_id = (await adapter.new_session(str(workspace))).session_id
    shadow = tmp_path / "team.yaml"
    shadow.write_text(yaml.safe_dump({"models": {"second": {"model_name": "openai/team"}}}))
    monkeypatch.setenv("NEMO_OO_LLM_CONFIG", str(shadow))
    config = yaml.safe_load((user_dir / "llm_config.yaml").read_text())
    config["models"]["second"] = {"model_name": "openai/second", "api_key_env": "K"}
    (user_dir / "llm_config.yaml").write_text(yaml.safe_dump(config))
    terminal_auth.write_result("second", "openai/second", "")
    await _connect_prompt(adapter, session_id)
    assert adapter.session(session_id).info.model != "second"
    text = "".join(client.texts(AgentMessageChunk, session_id))
    assert f"did not switch: {shadow.resolve()} also defines second" in text
    assert "uses it from now on" not in text


def test_reloading_the_saved_secrets_takes_a_new_or_replaced_key(tmp_path, monkeypatch):
    secrets = tmp_path / "secrets.yaml"
    monkeypatch.setenv("NEMO_OO_SECRETS", str(secrets))
    secrets.write_text(yaml.safe_dump({"env": {"FROM_FILE": "old"}}))
    monkeypatch.delenv("FROM_FILE", raising=False)
    monkeypatch.delenv("NEW_KEY", raising=False)
    monkeypatch.setenv("FROM_SHELL", "shell")
    monkeypatch.setattr(terminal_auth, "_from_secrets", set())
    terminal_auth.load_saved_secrets(include_project=False)
    assert os.environ["FROM_FILE"] == "old"
    # A sign-in in another process saves a replaced key and a new one.
    secrets.write_text(
        yaml.safe_dump({"env": {"FROM_FILE": "new", "NEW_KEY": "k", "FROM_SHELL": "file"}})
    )
    assert sorted(terminal_auth.reload_saved_secrets()) == ["FROM_FILE", "NEW_KEY"]
    assert os.environ["FROM_FILE"] == "new" and os.environ["NEW_KEY"] == "k"
    assert os.environ["FROM_SHELL"] == "shell"
    monkeypatch.delenv("FROM_FILE")
    monkeypatch.delenv("NEW_KEY")


class _PickedSource:
    """A model source whose sign-in offers one model to pick."""

    id = "picker"
    name = "Picker"
    description = "One model"

    def models(self, workspace):
        return {}

    def choices(self, workspace):
        return {
            "picker/x": {
                "model_name": "openai/x",
                "api_base": "https://picker.test/v1",
                "api_key_env": "PICKER_API_KEY",
            }
        }

    def sign_in(self):
        return "picker/x"


@pytest.mark.parametrize("then", ["authenticate", "new"])
async def test_a_source_sign_in_switches_the_session_to_the_picked_model(
    make_adapter, workspace, user_dir, no_server, monkeypatch, then
):
    from nooa_atom.workspace import model_sources

    source = _PickedSource()
    monkeypatch.setattr(model_sources, "model_sources", lambda: [source])
    monkeypatch.setattr(model_sources, "find_source", lambda source_id: source)
    _save_user_model(user_dir, "first")
    adapter = await make_adapter(
        ScriptedModels({None: []}), capabilities=TERMINAL, llm_factory=WorkspaceDefault()
    )
    session_id = (await adapter.new_session(str(workspace))).session_id
    assert terminal_auth.run_terminal_sign_in("picker") == 0
    if then == "authenticate":
        await adapter.authenticate(terminal_auth.source_method_id("picker"))
    else:
        session_id = (await adapter.new_session(str(workspace))).session_id
    assert adapter.session(session_id).info.model == "picker/x"


async def test_authenticate_rejects_an_unknown_method(make_adapter):
    adapter = await make_adapter(ScriptedModels({None: []}), capabilities=TERMINAL)
    with pytest.raises(RequestError):
        await adapter.authenticate("other")


async def test_a_session_that_ran_connect_can_be_loaded_after_the_restart(
    atom_adapter, workspace, client
):
    # Pool runs the terminal Connect, starts a new agent process, closes the
    # old one, then loads the same session by id. The old process must not
    # discard it as an empty session when it closes.
    adapter = await atom_adapter([], capabilities=TERMINAL)
    session_id = (await adapter.new_session(str(workspace))).session_id
    with pytest.raises(RequestError) as failed:
        await _connect_prompt(adapter, session_id)
    assert failed.value.code == -32000
    restarted = await atom_adapter([], capabilities=TERMINAL)
    await adapter.close()
    await restarted.load_session(str(workspace), session_id)
    assert restarted.session(session_id).id == session_id


async def test_an_untouched_session_is_still_discarded_at_close(atom_adapter, workspace):
    adapter = await atom_adapter([], capabilities=TERMINAL)
    session_id = (await adapter.new_session(str(workspace))).session_id
    await adapter.close()
    restarted = await atom_adapter([], capabilities=TERMINAL)
    with pytest.raises(RequestError):
        await restarted.load_session(str(workspace), session_id)


def test_a_client_without_auth_capabilities_is_not_a_terminal_client():
    from acp.schema import ClientCapabilities

    # A client that leaves ``auth`` out gets the schema's plain-dict default.
    assert terminal_auth.supports_terminal_auth(ClientCapabilities()) is False
    assert terminal_auth.supports_terminal_auth(None) is False


# ---- model sources ------------------------------------------------------------------


class HubSource:
    """An installed model source whose sign-in "sets up" ``hub-a``."""

    id = "hub"
    name = "Hub"
    description = "Sign in to the hub"

    def models(self, workspace):
        return {"hub-a": {"model_name": "openai/hub-a", "api_base": "https://hub.test/v1"}}

    def sign_in(self):
        return "hub-a"


@pytest.fixture
def hub(monkeypatch):
    from nooa_atom.workspace import model_sources

    monkeypatch.setattr(model_sources, "_sources", [HubSource()])
    yield
    model_sources.reset_model_sources()


async def test_authenticate_accepts_a_source_method(make_adapter, hub):
    adapter = await make_adapter(ScriptedModels({None: []}), capabilities=TERMINAL)
    await adapter.authenticate("nooa-source-hub")
    with pytest.raises(RequestError) as failed:
        await adapter.authenticate("nooa-source-other")
    assert "nooa-source-hub" in str(failed.value.data)


async def test_a_source_sign_in_switches_the_session_to_its_alias(
    make_adapter, workspace, client, user_dir, hub, no_server
):
    from nooa_atom.acp.cli import command

    factory = WorkspaceDefault()
    _save_user_model(user_dir, "first")
    adapter = await make_adapter(
        ScriptedModels({None: []}), capabilities=TERMINAL, llm_factory=factory
    )
    new = await adapter.new_session(str(workspace))
    # The source's models are listed below the configured ones.
    assert _model_option(new.config_options) == ("first", ["first", "hub-a"])
    with pytest.raises(RequestError):
        await _connect_prompt(adapter, new.session_id)
    # The client runs `nooa atom --sign-in hub` (the source's auth method).
    result = click.testing.CliRunner().invoke(command, ["--sign-in", "hub"])
    assert result.exit_code == 0, result.output
    await adapter.authenticate("nooa-source-hub")
    assert adapter.session(new.session_id).info.model == "hub-a"
    text = "".join(client.texts(AgentMessageChunk, new.session_id))
    assert "Saved model alias hub-a: openai/hub-a at https://hub.test/v1" in text
    assert "This session uses it from now on." in text
