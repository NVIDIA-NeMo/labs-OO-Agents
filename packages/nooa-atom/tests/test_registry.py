# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SessionRegistry: the tree of live sessions and their files."""

import asyncio
import contextlib
import sqlite3

import pytest
from atom_test_agents import (
    BLOCKING_CELL,
    LeveledModelFactory,
    ModelFactory,
    ScriptedModels,
    TrackedLLM,
    cell,
    done,
    fresh_events,
    until,
    work_done,
)
from nooa_atom.agent.factory import create_session_agent
from nooa_atom.session.events import TurnEnded
from nooa_atom.session.registry import (
    ChildActiveElsewhereError,
    DepthLimitError,
    SessionRegistry,
)
from nooa_atom.session.session import (
    ModelSelectionRequiredError,
    SessionClosedError,
    TurnFailedError,
)
from nooa_atom.session.store import SessionStore
from nooa_atom.workspace.models import ModelConfigurationError

from nooa.interactive import Done
from nooa.llm import ConfigError

TIMEOUT = 20


def _db_files(sessions_dir):
    return sorted(p.name for p in sessions_dir.glob("*.db")) if sessions_dir.exists() else []


async def test_create_publishes_a_started_session(registry, root_options, models):
    models.scripts[None] = [done("hello back")]
    root = await registry.create(root_options)
    assert registry.get(root.id) is root
    assert (root.parent_id, root.depth) == (None, 0)
    assert await asyncio.wait_for(root.prompt("hello"), TIMEOUT) == Done(explanation="hello back")
    assert models.built == [root_options]


async def test_a_failing_build_leaves_no_file_and_no_reservation(
    registry, root_options, sessions_dir
):
    failing = root_options.model_copy(update={"agent_spec": "atom_test_agents:FailingAgent"})
    real = SessionRegistry(registry.store, agent_factory=create_session_agent)  # imports the spec
    with pytest.raises(RuntimeError, match="construction failed"):
        await real.create(failing)
    assert _db_files(sessions_dir) == []
    assert real.sessions == {} and real._reserved == {}
    assert real.list() == []


async def test_a_child_on_the_default_model_can_choose_a_reasoning_level(
    root_options, sessions_dir
):
    from atom_test_agents import LeveledModelFactory

    class DefaultLeveled(LeveledModelFactory):
        def resolve(self, alias, workspace):
            return alias or "default-model"

    factory = DefaultLeveled()
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        root = await registry.create(root_options)  # no alias: the default model
        child = await registry.create(root.options.inherit(name="child"), parent_id=root.id)
        assert child.info.model == "default-model"
        assert child._next_llm() is root._next_llm()  # shares the model
        await child.set_reasoning("high")
        assert factory.loads[-1] == ("default-model", {"reasoning_level": "high"})
    finally:
        await registry.close_all()


async def test_depth_is_capped_by_the_options(registry, root_options, sessions_dir):
    root = await registry.create(root_options.model_copy(update={"max_depth": 1}))
    child = await registry.create(root.options.inherit(name="child"), parent_id=root.id)
    assert child.depth == 1
    before = _db_files(sessions_dir)
    with pytest.raises(DepthLimitError):
        await registry.create(child.options.inherit(name="grandchild"), parent_id=child.id)
    assert _db_files(sessions_dir) == before


async def test_the_parent_is_told_about_a_new_child(registry, root_options):
    root = await registry.create(root_options)
    seen = []
    root.subscribe(lambda e: seen.append(e) if e.kind == "child_created" else None)
    child = await registry.create(
        root.options.inherit(name="Review auth", kept=True), parent_id=root.id
    )
    [created] = seen
    assert (created.child_id, created.name, created.depth, created.retained) == (
        child.id,
        "Review auth",
        1,
        True,
    )


async def test_initial_items_are_in_the_first_notification(registry, root_options, models):
    models.scripts["child"] = [work_done("got both")]
    root = await registry.create(root_options)
    root._agent.queue_manager.queue("context")
    child_options = root.options.inherit(name="child")

    def add_context_channel(options, storage):
        agent = models(options, storage)
        agent.queue_manager.queue("context")
        return agent

    registry._agent_factory = add_context_channel
    seen = []
    child = await registry.create(
        child_options,
        parent_id=root.id,
        initial_items=[("user_messages", "THE-PROMPT"), ("context", {"k": "THE-CONTEXT"})],
    )
    child.subscribe(lambda e: seen.append(e) if e.kind == "turn_ended" else None)
    await until(lambda: seen)
    first_call = str(models.llms["child"].calls[0].messages)
    assert "THE-PROMPT" in first_call and "THE-CONTEXT" in first_call


async def test_list_and_children_report_live_and_on_disk_status(registry, root_options, models):
    started, block = fresh_events()
    models.scripts["busy"] = [
        cell(
            BLOCKING_CELL
            + "return_result(Done(explanation='x', result=TaskResult(solution_description='s', evidence='e', how_to_verify='v')))"
        )
    ]
    root = await registry.create(root_options)
    kept = await registry.create(root.options.inherit(name="kept", kept=True), parent_id=root.id)
    busy = await registry.create(root.options.inherit(name="busy"), parent_id=root.id)
    gone = await registry.create(root.options.inherit(name="gone"), parent_id=root.id)
    await registry.close(gone.id)
    await busy.submit("work")
    await asyncio.wait_for(started.wait(), TIMEOUT)

    statuses = {info.name: info.status for info in registry.children(root.id)}
    assert statuses == {"kept": "retained", "busy": "running", "gone": "on_disk"}
    [listed] = registry.list()
    assert (listed.id, listed.status) == (root.id, "idle")
    assert {info.id for info in registry.list(roots_only=False)} == {
        root.id,
        kept.id,
        busy.id,
        gone.id,
    }
    assert registry.list(workspace=root_options.workspace / "elsewhere") == []
    block.set()


async def test_close_goes_children_first(registry, root_options):
    root = await registry.create(root_options)
    child = await registry.create(root.options.inherit(name="child"), parent_id=root.id)
    grandchild = await registry.create(child.options.inherit(name="grandchild"), parent_id=child.id)
    other = await registry.create(root_options.model_copy(update={"name": "other"}))
    order = []
    for session in (root, child, grandchild, other):
        session.subscribe(lambda e, s=session: order.append(s.name) if e.kind == "closed" else None)

    await registry.close(root.id)
    assert order == ["grandchild", "child", None]
    assert set(registry.sessions) == {other.id}
    assert registry.get(root.id) is None

    await registry.close_all()
    assert order[-1] == "other" and registry.sessions == {}
    store = registry.store
    assert {info.status for info in store.list(roots_only=False)} == {"on_disk"}


async def test_load_of_a_live_id_attaches_to_the_same_session(registry, root_options):
    root = await registry.create(root_options)
    assert await registry.load(root.id) is root


async def test_load_runs_after_restore_once_before_the_session_is_wired(
    registry, root_options, sessions_dir, models
):
    """The restore runs after_restore() (AgentSnapshot.restore) once, before the port is installed."""
    models.scripts[None] = [cell("self.v.note = 'kept'\nreturn_result(Done(explanation='noted'))")]
    root = await registry.create(root_options)
    assert await asyncio.wait_for(root.prompt("first"), TIMEOUT) == Done(explanation="noted")
    await root.wait_for_checkpoint()
    await registry.close_all()

    resumed_models = ScriptedModels({None: []})
    calls: list[tuple[object, object]] = []

    def factory(options, storage):
        built = type(resumed_models(options, storage))

        class CountingAgent(built):
            def after_restore(self) -> None:
                calls.append((self, getattr(self, "session", None)))
                super().after_restore()

        return CountingAgent(storage=storage, llm=resumed_models.llms[options.name])

    fresh = SessionRegistry(SessionStore(sessions_dir), agent_factory=factory)
    try:
        loaded = await fresh.load(root.id)
        assert loaded._agent.v.note == "kept"
        assert calls == [(loaded._agent, None)]
    finally:
        await fresh.close_all()


async def test_load_restores_state_and_requeues_unhandled_items(
    registry, root_options, sessions_dir, models
):
    started, block = fresh_events()
    models.scripts[None] = [
        cell("self.v.note = 'kept'\nreturn_result(Done(explanation='noted'))"),
        cell(BLOCKING_CELL),
        cell(BLOCKING_CELL),
    ]
    root = await registry.create(root_options)
    assert await asyncio.wait_for(root.prompt("first"), TIMEOUT) == Done(explanation="noted")
    await root.wait_for_checkpoint()

    second = asyncio.ensure_future(root.prompt("second"))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    await root.steer("STEER-SEEN")
    later = await root.submit("LATER")
    withdrawn = await root.submit("WITHDRAWN")
    assert root.withdraw(withdrawn)
    started_again, _ = fresh_events()
    block.set()  # the next model call sees the steer, then the cell blocks again
    await asyncio.wait_for(started_again.wait(), TIMEOUT)
    assert "STEER-SEEN" in str(models.llms[None].calls[2].messages)
    await registry.close_all()
    await second

    resumed_models = ScriptedModels({None: [done("resumed")]})
    resumed_events = []

    def factory(options, storage):
        agent = resumed_models(options, storage)
        agent.event_manager.on("SessionResumed", resumed_events.append)
        return agent

    fresh = SessionRegistry(SessionStore(sessions_dir), agent_factory=factory)
    try:
        loaded = await fresh.load(root.id)
        ended = []
        loaded.subscribe(lambda e: ended.append(e) if e.kind == "turn_ended" else None)
        await until(lambda: ended)
        assert loaded._agent.v.note == "kept"
        [resumed] = resumed_events
        assert (resumed.session_id, resumed.restored) == (root.id, True)
        assert "LATER" in str(resumed_models.llms[None].calls[0].messages)
        # Only the unhandled item is re-queued; the withdrawn one and the steer
        # the model already saw are not.
        turns = fresh.store.load_rows(root.id, frozenset({"TurnStarted"}))
        assert turns[-1][1]["item_ids"] == [later.item_id]
        requeued = [
            raw["item_id"] for _, raw in fresh.store.load_rows(root.id, frozenset({"ItemRequeued"}))
        ]
        assert requeued == [later.item_id]
    finally:
        await fresh.close_all()


async def test_concurrent_loads_share_one_session(registry, root_options, sessions_dir):
    root = await registry.create(root_options)
    await registry.close_all()
    models = ScriptedModels()
    fresh = SessionRegistry(SessionStore(sessions_dir), agent_factory=models)
    try:
        first, second = await asyncio.gather(fresh.load(root.id), fresh.load(root.id))
        assert first is second
        assert len(models.built) == 1
    finally:
        await fresh.close_all()


async def test_loading_a_parent_whose_child_is_live_elsewhere_is_refused(
    registry, root_options, sessions_dir
):
    root = await registry.create(root_options)
    child = await registry.create(root.options.inherit(name="child", kept=True), parent_id=root.id)
    await registry.close_all()

    elsewhere = SessionRegistry(SessionStore(sessions_dir), agent_factory=ScriptedModels())
    here = SessionRegistry(SessionStore(sessions_dir), agent_factory=ScriptedModels())
    try:
        detached = await elsewhere.load(child.id)  # a detached child is allowed
        assert detached.parent_id == root.id
        with pytest.raises(ChildActiveElsewhereError, match=child.id):
            await here.load(root.id)
        assert here.sessions == {} and here._reserved == {}
        await elsewhere.close_all()
        loaded = await here.load(root.id)
        assert loaded.id == root.id
    finally:
        await elsewhere.close_all()
        await here.close_all()


async def test_a_child_opened_elsewhere_between_check_and_open_is_caught(
    registry, root_options, sessions_dir, monkeypatch
):
    root = await registry.create(root_options)
    child = await registry.create(root.options.inherit(name="child", kept=True), parent_id=root.id)
    await registry.close_all()

    here = SessionRegistry(SessionStore(sessions_dir), agent_factory=ScriptedModels())
    elsewhere = SessionStore(sessions_dir)
    held = []
    real_open = here.store.open

    def open_after_the_other_process(session_id):
        # The other process opens the child right after this one checked.
        if not held:
            held.append(elsewhere.open(child.id))
        return real_open(session_id)

    monkeypatch.setattr(here.store, "open", open_after_the_other_process)
    try:
        with pytest.raises(ChildActiveElsewhereError, match=child.id):
            await here.load(root.id)
        assert here.sessions == {} and here._reserved == {}
        assert not here.store.is_active(root.id)
    finally:
        for handle in held:
            handle.close()
        await here.close_all()


async def test_a_child_cannot_be_loaded_while_its_parent_is_live_elsewhere(
    registry, root_options, sessions_dir
):
    root = await registry.create(root_options)
    child = await registry.create(root.options.inherit(name="child", kept=True), parent_id=root.id)
    grandchild = await registry.create(
        child.options.inherit(name="grandchild", kept=True), parent_id=child.id
    )
    await registry.close(child.id)  # the root stays live in `registry`

    other = SessionRegistry(SessionStore(sessions_dir), agent_factory=ScriptedModels())
    try:
        with pytest.raises(ChildActiveElsewhereError, match=root.id):
            await other.load(child.id)
        with pytest.raises(ChildActiveElsewhereError, match=root.id):
            await other.load(grandchild.id)
        assert other.sessions == {}
        # The registry that has the parent live can open it.
        assert (await registry.open_child(root, child.id)).id == child.id
    finally:
        await other.close_all()


async def test_delete_closes_keeps_files_and_leaves_a_tombstone(
    registry, root_options, sessions_dir
):
    root = await registry.create(root_options)
    child = await registry.create(root.options.inherit(name="child"), parent_id=root.id)
    await registry.delete(child.id)
    assert registry.get(child.id) is None
    assert (sessions_dir / f"{child.id}.db").exists()
    [(_, tombstone)] = registry.store.load_rows(root.id, frozenset({"ChildDeleted"}))
    assert (tombstone["child_id"], tombstone["name"]) == (child.id, "child")

    other = await registry.create(root.options.inherit(name="other"), parent_id=root.id)
    await registry.delete(other.id, keep_files=False)
    assert not (sessions_dir / f"{other.id}.db").exists()


async def test_the_llm_factory_loads_each_sessions_model(root_options, sessions_dir):
    factory = ModelFactory(
        {
            "alias-a": [
                [
                    cell(
                        "c = await self.session.delegate('Other', 'x', model='alias-b', name='other')\n"
                        "await c.wait()\n"
                        "return_result(Done(explanation='ok'))"
                    )
                ]
            ],
            "alias-b": [[work_done("child ok")]],
        }
    )
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
        [root_llm] = factory.made
        assert root._agent.llm is root_llm
        assert factory.calls == [("alias-a", root_options.workspace)]
        assert await asyncio.wait_for(root.prompt("go"), TIMEOUT) == Done(explanation="ok")
        child_llm = factory.made[1]
        assert (child_llm.alias, factory.calls[1][0]) == ("alias-b", "alias-b")
    finally:
        await registry.close_all()


async def test_a_given_model_is_not_loaded_again(root_options, sessions_dir):
    factory = ModelFactory()
    given = TrackedLLM("given", [])
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    root = await registry.create(root_options.model_copy(update={"model": "alias-a", "llm": given}))
    assert root._agent.llm is given and factory.calls == []
    await registry.close_all()


async def test_set_model_swaps_the_client_before_the_next_turn(root_options, sessions_dir):
    started, block = fresh_events()
    factory = ModelFactory(
        {
            "alias-a": [[cell(BLOCKING_CELL + "return_result(Done(explanation='on a'))")]],
            "alias-b": [[done("on b")]],
        }
    )
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
        first = asyncio.ensure_future(root.prompt("one"))
        await asyncio.wait_for(started.wait(), TIMEOUT)
        await root.set_model("alias-b")  # built now; swapped in at the next turn
        assert len(factory.made) == 2 and root._agent.llm is factory.made[0]
        with pytest.raises(ValueError, match="bad-alias"):
            await root.set_model("bad-alias")  # fails at the call
        block.set()
        assert await asyncio.wait_for(first, TIMEOUT) == Done(explanation="on a")
        assert await asyncio.wait_for(root.prompt("two"), TIMEOUT) == Done(explanation="on b")
        old, new = factory.made
        assert root._agent.llm is new
        assert (root.info.model, root.options.model) == ("alias-b", "alias-b")
    finally:
        await registry.close_all()


async def test_set_model_records_the_alias_at_once_and_says_so(root_options, sessions_dir):
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=ModelFactory()
    )
    try:
        root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
        seen = []
        root.subscribe(lambda e: seen.append(e) if e.kind == "model_changed" else None)
        await root.set_model("alias-b")
        assert root.info.model == "alias-b"
        assert [e.model for e in seen] == ["alias-b"]
    finally:
        await registry.close_all()


async def test_a_same_model_child_shares_the_parents_client(root_options, sessions_dir):
    factory = ModelFactory()
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
        [root_llm] = factory.made
        kid = await registry.create(root.options.inherit(name="kid", kept=True), parent_id=root.id)
        assert kid._agent.llm is root_llm and len(factory.calls) == 1
        await registry.close(kid.id)
        reopened = await registry.open_child(root, kid.id)
        assert reopened._agent.llm is root_llm and len(factory.calls) == 1
        other = await registry.create(
            root.options.inherit(name="other", model="alias-b"), parent_id=root.id
        )
        assert other._agent.llm is not root_llm and len(factory.calls) == 2
    finally:
        await registry.close_all()


async def test_a_reopened_child_on_another_reasoning_level_loads_its_own_model(
    root_options, sessions_dir
):
    factory = LeveledModelFactory()
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
        [root_llm] = factory.made
        kid = await registry.create(root.options.inherit(name="kid", kept=True), parent_id=root.id)
        await kid.set_reasoning("high")
        await registry.close(kid.id)
        reopened = await registry.open_child(root, kid.id)
        assert reopened.info.reasoning == "high"
        assert reopened._agent.llm is not root_llm
        assert factory.loads[-1] == ("alias-a", {"reasoning_level": "high"})
    finally:
        await registry.close_all()


async def test_set_model_leaves_a_child_on_the_model_it_shares(root_options, sessions_dir):
    factory = ModelFactory({"alias-b": [[done("on b")]]})
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
        kid = await registry.create(root.options.inherit(name="kid", kept=True), parent_id=root.id)
        await root.set_model("alias-b")
        assert await asyncio.wait_for(root.prompt("go"), TIMEOUT) == Done(explanation="on b")
        old, new = factory.made
        assert kid._agent.llm is old
        assert root._agent.llm is new
    finally:
        await registry.close_all()


@pytest.mark.parametrize("error", [RuntimeError("aclose failed"), asyncio.CancelledError()])
async def test_the_session_closes_when_the_agent_close_fails(
    root_options, sessions_dir, monkeypatch, error
):
    factory = ModelFactory()
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))

    async def broken_aclose():
        raise error

    # Agent.aclose() awaits the event manager's aclose(), which can raise.
    monkeypatch.setattr(root._agent.event_manager, "aclose", broken_aclose)
    await asyncio.wait_for(registry.close(root.id), TIMEOUT)
    assert root.handle.closed and root.info.status == "closed"
    assert registry.get(root.id) is None


async def test_a_failing_handle_close_still_closes_the_session(registry, root_options):
    root = await registry.create(root_options)
    real_close = root.handle.close
    closed = []
    root.subscribe(lambda e: closed.append(e) if e.kind == "closed" else None)

    def broken_close():
        raise sqlite3.OperationalError("database is locked")

    root.handle.close = broken_close
    try:
        await asyncio.wait_for(registry.close(root.id), TIMEOUT)
        await asyncio.wait_for(root.close(), TIMEOUT)  # idempotent: no cached error
        assert len(closed) == 1 and root.info.status == "closed"
        assert registry.get(root.id) is None
    finally:
        real_close()


async def test_mode_and_model_changes_survive_a_reload(root_options, sessions_dir):
    factory = ModelFactory()
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
        await root.set_mode("ask")
        await root.set_model("alias-b")
        kid = await registry.create(root.options.inherit(name="kid"), parent_id=root.id)
    finally:
        await registry.close_all()
    stored = registry.store.get(root.id)
    assert (stored.mode, stored.model) == ("ask", "alias-b")
    assert registry.store.get(kid.id).mode == "ask"  # inherited at creation, and recorded

    fresh_factory = ModelFactory()
    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=fresh_factory
    )
    try:
        loaded = await fresh.load(root.id)
        assert (loaded.options.permission_mode, loaded.info.mode) == ("ask", "ask")
        assert (loaded.options.model, loaded.info.model) == ("alias-b", "alias-b")
        assert fresh_factory.calls[0][0] == "alias-b"
    finally:
        await fresh.close_all()


class GoneFactory(ModelFactory):
    """A factory whose ``gone`` alias no longer loads."""

    def __call__(self, alias, workspace, **settings):
        if self.resolve(alias, workspace) == "gone":
            raise ValueError(f"unknown model alias {alias!r}")
        return super().__call__(alias, workspace, **settings)


async def _saved_on(
    sessions_dir,
    root_options,
    alias,
    *,
    history=False,
    queued=None,
    agent_spec="atom_test_agents:HostModelAgent",
):
    """A saved root session on ``alias``; with a first exchange, or an input left queued.

    Its agent (``agent_spec``) has no class model by default: a session whose
    saved model no longer loads would run on one.
    """
    factory = ModelFactory({alias: [[done("first answer")]]})
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        root = await registry.create(
            root_options.model_copy(update={"model": alias, "agent_spec": agent_spec})
        )
        if history:
            await asyncio.wait_for(root.prompt("first question"), TIMEOUT)
        if queued is not None:
            root.pause_dispatch()
            await root.submit(queued)
    finally:
        await registry.close_all()
    return root.id


async def test_a_saved_model_that_no_longer_loads_waits_for_a_model_choice(
    root_options, sessions_dir
):
    root_id = await _saved_on(sessions_dir, root_options, "gone", history=True)
    factory = GoneFactory({"alias-b": [[done("on b")]]})
    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        loaded = await fresh.load(root_id)  # opens instead of failing
        assert loaded.info.model == "gone" and loaded.model_selection_required
        notice = loaded.model_notice()
        assert notice is not None and "'gone'" in notice and "Choose a model" in notice
        # The history stays readable.
        assert [(e.role, e.content) for e in loaded.transcript()][:1] == [
            ("user", "first question")
        ]
        rows = fresh.store.load_rows(root_id)
        for _ in range(2):  # every prompt is refused, not only the first
            with pytest.raises(ModelSelectionRequiredError, match="'gone'"):
                await loaded.prompt("go")
        with pytest.raises(ModelSelectionRequiredError, match="'gone'"):
            await loaded.submit("queued", channel="system_messages")
        with pytest.raises(ModelSelectionRequiredError, match="'gone'"):
            await loaded.steer("steer")
        with pytest.raises(ModelSelectionRequiredError, match="'gone'"):
            loaded.resume_dispatch()
        with pytest.raises(ModelSelectionRequiredError, match="'gone'"):
            await loaded.set_reasoning(None)
        # Nothing was recorded or queued, and no other model was loaded in its place.
        assert fresh.store.load_rows(root_id) == rows
        assert not loaded.has_queued_input()
        assert factory.made == []
        assert fresh.store.get(root_id).model == "gone"

        # A choice that fails keeps the session waiting, on its saved alias.
        with pytest.raises(ValueError, match="bad-alias"):
            await loaded.set_model("bad-alias")
        assert loaded.model_selection_required and loaded.info.model == "gone"
        with pytest.raises(ModelSelectionRequiredError):
            await loaded.prompt("go")

        await loaded.set_model("alias-b")
        assert not loaded.model_selection_required and loaded.model_notice() is None
        assert await asyncio.wait_for(loaded.prompt("go"), TIMEOUT) == Done(explanation="on b")
    finally:
        await fresh.close_all()
    assert fresh.store.get(root_id).model == "alias-b"

    again = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=GoneFactory()
    )
    try:
        reloaded = await again.load(root_id)
        assert reloaded.info.model == "alias-b" and not reloaded.model_selection_required
    finally:
        await again.close_all()


async def test_a_saved_model_that_no_longer_loads_gives_way_to_the_class_model(
    root_options, sessions_dir
):
    # A programmed agent's own model applies, as for any instance of its class;
    # no configured or host default is loaded.
    import atom_test_agents

    root_id = await _saved_on(
        sessions_dir, root_options, "gone", agent_spec="atom_test_agents:EchoAgent"
    )
    factory = GoneFactory()
    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        loaded = await fresh.load(root_id)
        assert not loaded.model_selection_required
        assert loaded._agent._llm is atom_test_agents.EchoAgent._agent_llm
        notice = loaded.model_notice()
        assert notice is not None and "'gone'" in notice and "agent's own model" in notice
        assert factory.made == []
    finally:
        await fresh.close_all()
    assert fresh.store.get(root_id).model == "gone"


async def test_a_saved_model_that_no_longer_loads_without_a_class_model_waits(
    root_options, sessions_dir
):
    # AtomAgent declares no model of its own.
    root_id = await _saved_on(
        sessions_dir, root_options, "gone", agent_spec="nooa_atom.agent:AtomAgent"
    )
    factory = GoneFactory()
    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        loaded = await fresh.load(root_id)  # opens instead of failing
        assert loaded.model_selection_required and loaded.info.model == "gone"
        assert loaded._agent._llm is None
        assert loaded.options.llm is None
        assert factory.made == []
    finally:
        await fresh.close_all()


async def test_a_saved_model_that_no_longer_loads_fails_to_open_when_the_class_model_fails_too(
    root_options, sessions_dir
):
    # ClassAliasAgent names a model alias that no configuration has: an error,
    # as for any instance of it. The session does not open without a model.
    root_id = await _saved_on(
        sessions_dir, root_options, "gone", agent_spec="atom_test_agents:ClassAliasAgent"
    )
    factory = GoneFactory()
    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        for _ in range(2):  # nothing is left half-open: the next load fails the same way
            with pytest.raises(ConfigError) as caught:
                await fresh.load(root_id)
            message = str(caught.value)
            assert "'gone'" in message
            assert "'class-alias-not-configured'" in message and "ClassAliasAgent" in message
            assert not isinstance(caught.value, ModelConfigurationError)
            assert root_id not in fresh.sessions
        assert factory.made == []
    finally:
        await fresh.close_all()
    assert fresh.store.get(root_id).model == "gone"
    # The saved model is back: the session opens on it.
    back = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=ModelFactory()
    )
    try:
        loaded = await back.load(root_id)
        assert loaded.info.model == "gone" and not loaded.model_selection_required
    finally:
        await back.close_all()


@pytest.mark.parametrize("alias", ["", "  "])
async def test_an_empty_alias_does_not_release_a_session_waiting_for_a_model(
    root_options, sessions_dir, alias
):
    root_id = await _saved_on(sessions_dir, root_options, "gone", queued="left queued")
    calls = []

    class Counting(GoneFactory):
        def __call__(self, alias, workspace, **settings):
            calls.append(alias)
            return super().__call__(alias, workspace, **settings)

    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=Counting()
    )
    try:
        loaded = await fresh.load(root_id)
        calls.clear()
        with pytest.raises(ValueError, match="needs a model alias"):
            await loaded.set_model(alias)
        assert calls == [], "nothing was loaded"
        assert loaded.model_selection_required and loaded.info.model == "gone"
        assert fresh.store.get(root_id).model == "gone"
        await asyncio.sleep(0.05)
        assert loaded.has_queued_input()
    finally:
        await fresh.close_all()


async def test_a_session_waiting_for_a_model_stays_waiting_after_a_reload(
    root_options, sessions_dir
):
    root_id = await _saved_on(sessions_dir, root_options, "gone")
    for _ in range(2):
        registry = SessionRegistry(
            SessionStore(sessions_dir),
            agent_factory=create_session_agent,
            llm_factory=GoneFactory(),
        )
        try:
            loaded = await registry.load(root_id)
            assert loaded.model_selection_required
            with pytest.raises(ModelSelectionRequiredError, match="'gone'"):
                await loaded.prompt("go")
        finally:
            await registry.close_all()
        assert registry.store.get(root_id).model == "gone"


async def test_queued_input_waits_for_the_model_choice(root_options, sessions_dir):
    root_id = await _saved_on(sessions_dir, root_options, "gone", queued="left queued")
    factory = GoneFactory({"alias-b": [[done("on b")]]})
    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        loaded = await fresh.load(root_id)
        await asyncio.sleep(0.05)
        # The replayed input stays queued: no turn runs without a model.
        assert loaded.has_queued_input() and loaded._agent.turns.paused
        assert loaded.info.status == "idle"
        await loaded.set_model("alias-b")
        await until(lambda: not loaded.has_queued_input() and loaded.info.status == "idle")
        assert [llm.alias for llm in factory.made] == ["alias-b"]
        assert factory.made[0].calls
    finally:
        await fresh.close_all()


async def test_a_model_choice_does_not_lift_a_host_pause(root_options, sessions_dir):
    root_id = await _saved_on(sessions_dir, root_options, "gone")
    fresh = SessionRegistry(
        SessionStore(sessions_dir),
        agent_factory=create_session_agent,
        llm_factory=GoneFactory({"alias-b": [[done("on b")]]}),
    )
    try:
        loaded = await fresh.load(root_id)
        loaded.pause_dispatch()
        await loaded.set_model("alias-b")
        assert loaded._agent.turns.paused  # the host's pause holds
        loaded.resume_dispatch()
        assert not loaded._agent.turns.paused
        assert await asyncio.wait_for(loaded.prompt("go"), TIMEOUT) == Done(explanation="on b")
    finally:
        await fresh.close_all()


async def test_a_level_chosen_on_the_default_model_is_saved_with_that_model(
    root_options, sessions_dir
):
    class DefaultIs(LeveledModelFactory):
        def __init__(self, default):
            super().__init__()
            self.default = default

        def resolve(self, alias, workspace):
            return alias or self.default

    registry = SessionRegistry(
        SessionStore(sessions_dir),
        agent_factory=create_session_agent,
        llm_factory=DefaultIs("model-a"),
    )
    try:
        root = await registry.create(root_options)  # no alias: runs on the default, model-a
        assert registry.store.get(root.id).model == ""
        await root.set_reasoning("high")
    finally:
        await registry.close_all()
    stored = registry.store.get(root.id)
    assert (stored.model, stored.reasoning) == ("model-a", "high")

    # The default changes later: the level stays with the model it was chosen for.
    factory = DefaultIs("model-b")
    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        reloaded = await fresh.load(root.id)
        assert (reloaded.info.model, reloaded.info.reasoning) == ("model-a", "high")
        assert factory.loads == [("model-a", {"reasoning_level": "high"})]
    finally:
        await fresh.close_all()


async def test_a_failed_level_save_on_the_default_model_saves_no_model_either(
    root_options, sessions_dir, monkeypatch
):
    class DefaultIs(LeveledModelFactory):
        def resolve(self, alias, workspace):
            return alias or "model-a"

    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=DefaultIs()
    )
    try:
        root = await registry.create(root_options)  # no alias: runs on the default, model-a
        events = root.handle.events
        add = events.add

        def failing_add(event, *args, **kwargs):
            # The write that carries the level fails (a full disk, say).
            if "high" in (getattr(event, "level", None), getattr(event, "reasoning", None)):
                raise OSError("disk full")
            return add(event, *args, **kwargs)

        monkeypatch.setattr(events, "add", failing_add)
        with pytest.raises(OSError, match="disk full"):
            await root.set_reasoning("high")
        assert root.info.reasoning is None and root._pending_model is None
    finally:
        await registry.close_all()
    stored = registry.store.get(root.id)
    assert (stored.model, stored.reasoning) == ("", None)


async def test_a_saved_model_that_loads_is_kept_over_the_default(root_options, sessions_dir):
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=ModelFactory()
    )
    try:
        root = await registry.create(root_options.model_copy(update={"model": "alias-b"}))
    finally:
        await registry.close_all()

    fresh = SessionRegistry(
        SessionStore(sessions_dir),
        agent_factory=create_session_agent,
        llm_factory=GoneFactory({"alias-b": [[done("on b")]]}),
    )
    try:
        loaded = await fresh.load(root.id)
        assert loaded.info.model == "alias-b"
        assert loaded.model_notice() is None
        assert await asyncio.wait_for(loaded.prompt("go"), TIMEOUT) == Done(explanation="on b")
    finally:
        await fresh.close_all()


@pytest.mark.parametrize("content", ["models: [unclosed\n", "models: [a, b]\n", "[a, b]\n"])
async def test_a_model_config_that_cannot_be_read_fails_the_load_until_repaired(
    root_options, sessions_dir, tmp_path, monkeypatch, content
):
    from nooa_atom.workspace.models import ModelConfigurationError, default_model

    class ConfigDefault(ModelFactory):
        def resolve(self, alias, workspace):
            return alias or default_model(workspace)  # reads the model config

    config = tmp_path / "models.yaml"
    config.write_text("models:\n  alias-b: {adapter: fake}\n")
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(config))
    factory = ConfigDefault({"alias-b": [[], [done("on b")]]})
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        root = await registry.create(root_options)  # on the default: no saved alias
    finally:
        await registry.close_all()
    assert not registry.store.get(root.id).model

    config.write_text(content)
    for _ in range(2):  # the failed read is not cached as an empty configuration
        fresh = SessionRegistry(
            SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
        )
        with pytest.raises(ModelConfigurationError, match="repair the file and try again"):
            await fresh.load(root.id)
        assert fresh.sessions == {}
    with pytest.raises(ModelConfigurationError):
        await fresh.create(root_options)  # a new session too: nothing is loaded instead

    config.write_text("models:\n  alias-b: {adapter: fake}\n")
    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    try:
        loaded = await fresh.load(root.id)
        assert loaded.info.model == "alias-b" and not loaded.model_selection_required
        assert await asyncio.wait_for(loaded.prompt("go"), TIMEOUT) == Done(explanation="on b")
    finally:
        await fresh.close_all()


async def test_set_model_needs_an_llm_factory(registry, root_options):
    root = await registry.create(root_options)
    with pytest.raises(RuntimeError, match="llm_factory"):
        await root.set_model("alias-b")


async def test_prepare_runs_before_publish_and_start(registry, root_options, models, sessions_dir):
    models.scripts["child"] = [work_done("first turn")]
    root = await registry.create(root_options)
    seen = []

    async def prepare(session):
        assert registry.get(session.id) is None  # not published yet
        assert not session._agent.turns.started  # not started yet
        session.subscribe(seen.append)

    child = await registry.create(
        root.options.inherit(name="child"),
        parent_id=root.id,
        initial_items=[("user_messages", "go")],
        prepare=prepare,
    )
    await _until_turn_ended(seen)
    assert [e.kind for e in seen if e.kind in ("item_admitted", "turn_started", "turn_ended")] == [
        "item_admitted",
        "turn_started",
        "turn_ended",
    ]
    assert registry.get(child.id) is child

    async def broken(session):
        raise RuntimeError("bridge failed")

    before = _db_files(sessions_dir)
    with pytest.raises(RuntimeError, match="bridge failed"):
        await registry.create(root.options.inherit(name="x"), parent_id=root.id, prepare=broken)
    assert _db_files(sessions_dir) == before
    assert registry._reserved == {}


async def test_prepare_on_load_sees_requeued_turns_but_not_on_attach(
    registry, root_options, sessions_dir
):
    root = await registry.create(root_options)
    root_id = root.id
    await root.cancel()
    # Leave an unhandled item behind: close before the loop can consume it.
    root._agent.turns._task.cancel()
    await root.submit("LEFT-BEHIND")
    await registry.close_all()

    fresh = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=ScriptedModels({None: [done("resumed")]})
    )
    seen = []
    calls = []

    async def prepare(session):
        calls.append(session.id)
        session.subscribe(seen.append)

    try:
        loaded = await fresh.load(root_id, prepare=prepare)
        await _until_turn_ended(seen)
        [admitted] = [e for e in seen if e.kind == "item_admitted"]
        assert admitted.channel == "user_messages"
        assert calls == [root_id]
        assert await fresh.load(root_id, prepare=prepare) is loaded
        assert calls == [root_id]
    finally:
        await fresh.close_all()


async def _until_turn_ended(seen):
    await until(lambda: any(e.kind == "turn_ended" for e in seen))


async def test_load_takes_options_from_the_record(registry, root_options, sessions_dir):
    root = await registry.create(root_options)
    child = await registry.create(
        root.options.inherit(name="worker", model="alias-w", turn_method="handle_batch"),
        parent_id=root.id,
    )
    await registry.close_all()

    fresh = SessionRegistry(SessionStore(sessions_dir), agent_factory=ScriptedModels())
    try:
        loaded = await fresh.load(child.id)
        assert (loaded.options.agent_spec, loaded.options.model, loaded.options.name) == (
            root_options.agent_spec,
            "alias-w",
            "worker",
        )
        assert loaded.options.workspace == root_options.workspace
        assert loaded.options.turn_method == "handle_batch"
        assert (loaded.parent_id, loaded.depth) == (root.id, 1)
        await fresh.close_all()

        # Fields the caller sets win; the rest still come from the record.
        batch = await fresh.load(child.id, host="acp", turn_method="handle")
        assert (batch.options.host, batch.options.turn_method, batch.options.model) == (
            "acp",
            "handle",
            "alias-w",
        )
        await fresh.close_all()
        # Options are not merged in: only explicit keyword overrides count.
        with pytest.raises(TypeError):
            await fresh.load(child.id, root_options)
    finally:
        await fresh.close_all()


async def test_a_throwaway_childs_turn_method_is_recorded(registry, root_options, models):
    models.scripts[None] = [
        cell(
            "c = await self.session.delegate('T', 't', name='t')\n"
            "await c.wait()\n"
            "return_result(Done(explanation='ok'))"
        )
    ]
    models.scripts["t"] = [work_done("t")]
    root = await registry.create(root_options)
    await asyncio.wait_for(root.prompt("go"), TIMEOUT)
    [child] = registry.children(root.id)
    assert child.turn_method == "handle_work"
    assert registry.store.get(root.id).turn_method == "handle"


async def test_a_turn_cancelled_from_inside_fails_and_the_loop_goes_on(root_options, sessions_dir):
    registry = SessionRegistry(SessionStore(sessions_dir), agent_factory=create_session_agent)
    options = root_options.model_copy(update={"agent_spec": "atom_test_agents:SelfCancelAgent"})
    root = await registry.create(options)
    with pytest.raises(TurnFailedError, match="cancelled from inside"):
        await asyncio.wait_for(root.prompt("one"), 5)
    assert not root._agent.turns._task.done()
    assert await asyncio.wait_for(root.prompt("two"), 5) == Done(explanation="finished")
    [first, _] = [raw for _, raw in registry.store.load_rows(root.id, frozenset({"TurnEnded"}))]
    assert first["outcome_kind"] == "error"
    await registry.close_all()
    assert not registry.store.is_active(root.id)


async def test_a_failing_turn_record_does_not_stop_the_loop(registry, root_options, models):
    models.scripts[None] = [done("first"), done("second")]
    root = await registry.create(root_options)
    add = root.handle.events.add
    failures = []

    def failing_add(event, **kwargs):
        if isinstance(event, TurnEnded) and not failures:
            failures.append(event)
            raise sqlite3.OperationalError("database is locked")
        return add(event, **kwargs)

    root.handle.events.add = failing_add
    with pytest.raises(TurnFailedError) as failed:
        await asyncio.wait_for(root.prompt("one"), 5)
    assert isinstance(failed.value.error, sqlite3.OperationalError)
    assert failed.value.__cause__ is failed.value.error
    assert await asyncio.wait_for(root.prompt("two"), 5) == Done(explanation="second")
    await registry.close_all()
    assert not registry.store.is_active(root.id)


async def test_close_all_goes_on_when_one_close_fails(registry, root_options):
    first = await registry.create(root_options)
    second = await registry.create(root_options)

    async def broken():
        raise RuntimeError("children could not close")

    first._before_close = broken
    await registry.close_all()
    assert first._closed and second._closed
    assert not registry.store.is_active(first.id)
    assert not registry.store.is_active(second.id)


async def test_a_failed_prepare_closes_the_half_built_session(root_options, sessions_dir):
    factory = ModelFactory()
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    closed = []

    async def prepare(session):
        async def on_close():
            closed.append(session.id)

        session._agent.event_manager.on_close(on_close)
        raise RuntimeError("bridge failed")

    with pytest.raises(RuntimeError, match="bridge failed"):
        await registry.create(root_options.model_copy(update={"model": "alias-a"}), prepare=prepare)
    assert len(factory.made) == 1 and len(closed) == 1
    assert _db_files(sessions_dir) == []
    assert not registry.store.is_active(closed[0])


async def test_a_failed_agent_build_leaves_no_session(root_options, sessions_dir):
    factory = ModelFactory()
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    failing = root_options.model_copy(
        update={"model": "alias-a", "agent_spec": "atom_test_agents:FailingAgent"}
    )
    with pytest.raises(RuntimeError, match="construction failed"):
        await registry.create(failing)
    assert len(factory.made) == 1
    assert _db_files(sessions_dir) == []


async def test_without_an_alias_the_factorys_default_is_loaded(root_options, sessions_dir):
    factory = ModelFactory({"default-model": [[done("default")]]})
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=factory
    )
    root = await registry.create(root_options)  # no model: the factory's default
    [llm] = factory.made
    assert factory.calls == [("default-model", root_options.workspace)]
    assert root._agent.llm is llm
    assert root.info.model == "default-model"
    assert await asyncio.wait_for(root.prompt("go"), 5) == Done(explanation="default")
    await registry.close_all()


async def test_a_closing_parent_gets_no_new_children(registry, root_options, sessions_dir):
    root = await registry.create(root_options)
    before = _db_files(sessions_dir)
    root._closing = True  # as while its close() is closing its children
    try:
        with pytest.raises(SessionClosedError):
            await registry.create(root.options.inherit(name="late"), parent_id=root.id)
    finally:
        root._closing = False
    assert _db_files(sessions_dir) == before


async def test_a_steer_buffered_at_a_crash_is_requeued(
    registry, root_options, models, sessions_dir
):
    started, _block = fresh_events()
    models.scripts[None] = [cell(BLOCKING_CELL)]
    root = await registry.create(root_options)
    first = asyncio.ensure_future(root.prompt("start"))
    await asyncio.wait_for(started.wait(), TIMEOUT)
    receipt = await root.steer("STEER-CRASH")
    # Crash: the loop dies without settling the turn, and the file is let go.
    root._agent.turns._task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await root._agent.turns._task
    root.handle.close()
    first.cancel()

    later = ScriptedModels({None: [done("resumed")]})
    fresh = SessionRegistry(SessionStore(sessions_dir), agent_factory=later)
    try:
        loaded = await fresh.load(root.id)
        assert await asyncio.wait_for(loaded.outcome(receipt.item_id), TIMEOUT) == Done(
            explanation="resumed"
        )
        assert "STEER-CRASH" in str(later.llms[None].calls[0].messages)
        requeued = [
            raw["item_id"] for _, raw in fresh.store.load_rows(root.id, frozenset({"ItemRequeued"}))
        ]
        assert receipt.item_id in requeued
    finally:
        await fresh.close_all()


async def test_a_child_outcome_whose_withdrawal_could_not_be_recorded_can_be_taken_again(
    registry, root_options, models, monkeypatch
):
    models.scripts[None] = []
    models.scripts["child"] = [work_done("child finished")]
    parent = await registry.create(root_options)
    parent.pause_dispatch()  # the outcome stays queued for the parent
    child = await registry.create(
        parent.options.inherit(name="child"),
        parent_id=parent.id,
        initial_items=[("user_messages", "child work")],
    )
    await until(lambda: child.closing)
    delegate_queue = parent._agent.queue_manager.get_channel("delegates")
    await until(lambda: delegate_queue.qsize() == 1)
    original = parent.handle.events.add

    def failing(event, *args, **kwargs):
        if type(event).__name__ == "ItemWithdrawn":
            raise OSError("disk full")
        return original(event, *args, **kwargs)

    monkeypatch.setattr(parent.handle.events, "add", failing)
    with pytest.raises(OSError):
        registry.take_queued_result(parent, child.id)
    assert delegate_queue.qsize() == 1  # still queued, and the registry still knows it
    monkeypatch.setattr(parent.handle.events, "add", original)
    result = registry.take_queued_result(parent, child.id)
    assert result is not None and result.done.explanation == "child finished"
    assert delegate_queue.qsize() == 0


async def test_an_answered_question_that_could_not_be_withdrawn_is_no_longer_an_outcome(
    registry, root_options, models, monkeypatch
):
    from nooa_atom.session.items import ChildQuestion, ChildRef

    models.scripts[None] = []
    parent = await registry.create(root_options)
    parent.pause_dispatch()
    ref = ChildRef(id="c", name="kid", depth=1, status="retained", parent_id=parent.id)
    question = ChildQuestion(child=ref, question="Which branch?")
    receipt = parent.admit(question, channel="delegates", source="child:kid")
    key = (parent.id, "c")
    registry._queued[key] = [(receipt, question)]
    registry._questions[key] = question
    delegate_queue = parent._agent.queue_manager.get_channel("delegates")
    original = parent.handle.events.add

    def failing(event, *args, **kwargs):
        if type(event).__name__ == "ItemWithdrawn":
            raise OSError("disk full")
        return original(event, *args, **kwargs)

    monkeypatch.setattr(parent.handle.events, "add", failing)
    # The reply was already sent: a failed cleanup must not raise, or the sender would resend.
    registry._end_question(key)
    assert key not in registry._questions and key not in registry._queued
    assert delegate_queue.qsize() == 1 and len(registry._stale_questions[key]) == 1
    monkeypatch.setattr(parent.handle.events, "add", original)
    registry._end_question(key)  # the next look at this child's outcomes cleans up
    assert delegate_queue.qsize() == 0 and key not in registry._stale_questions


async def test_paused_parent_durably_receives_child_finish_and_consumes_on_resume(
    registry, root_options, models, monkeypatch
):
    models.scripts[None] = [done("parent resumed")]
    models.scripts["child"] = [work_done("child finished")]
    parent = await registry.create(root_options)
    original = parent.handle.events.record_batch

    def fail(_events):
        raise OSError("parent dispatch blocked")

    monkeypatch.setattr(parent.handle.events, "record_batch", fail)
    with pytest.raises(TurnFailedError, match="parent dispatch blocked"):
        await asyncio.wait_for(parent.prompt("initial"), TIMEOUT)
    monkeypatch.setattr(parent.handle.events, "record_batch", original)
    assert parent._agent.turns.paused
    for action in (parent.submit, parent.prompt, parent.steer):
        with pytest.raises(TurnFailedError, match="dispatch is blocked"):
            await action("external rejected")
    child = await registry.create(
        parent.options.inherit(name="child"),
        parent_id=parent.id,
        initial_items=[("user_messages", "child work")],
    )
    await until(lambda: child.closing)
    delegate_queue = parent._agent.queue_manager.get_channel("delegates")
    [result] = delegate_queue.snapshot()
    assert result.child.id == child.id and result.done.explanation == "child finished"
    admissions = registry.store.load_rows(parent.id, frozenset({"ItemAdmitted"}))
    [admitted] = [raw for _, raw in admissions if raw["channel"] == "delegates"]
    assert admitted["source"] == "child:child"
    assert parent._agent.turns.paused and not models.llms[None].calls
    seen = []
    parent.subscribe(lambda update: seen.append(update) if update.kind == "turn_ended" else None)
    parent.resume_dispatch()
    await until(lambda: seen)
    consumed = registry.store.load_rows(parent.id, frozenset({"ItemConsumed"}))
    assert admitted["item_id"] in {raw["item_id"] for _, raw in consumed}
    assert delegate_queue.snapshot() == []
    assert seen[-1].outcome_kind == "done"
    assert registry.take_queued_result(parent, child.id) is None


async def test_failed_parent_delivery_does_not_auto_close_child(
    registry, root_options, models, monkeypatch
):
    from nooa_atom.session.events import ItemAdmitted

    models.scripts["child"] = [work_done("durable child result")]
    parent = await registry.create(root_options)
    parent._agent.turns.pause()
    original = parent.handle.events.add

    def fail(event, **kwargs):
        if isinstance(event, ItemAdmitted) and event.channel == "delegates":
            raise OSError("delivery ledger failed")
        return original(event, **kwargs)

    monkeypatch.setattr(parent.handle.events, "add", fail)
    child = await registry.create(
        parent.options.inherit(name="child"),
        parent_id=parent.id,
        initial_items=[("user_messages", "work")],
    )
    await until(lambda: child.info.status == "idle" and models.llms["child"].calls)
    assert not child.closing and registry.get(child.id) is child
    assert parent._agent.queue_manager.get_channel("delegates").snapshot() == []
    [ended] = registry.store.load_rows(child.id, frozenset({"TurnEnded"}))
    assert ended[1]["explanation"] == "durable child result"
