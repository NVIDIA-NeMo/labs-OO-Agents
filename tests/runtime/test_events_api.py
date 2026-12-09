# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for EventsApi — Skill wrapper for event queries."""

from types import SimpleNamespace

import pytest

from nooa import Agent
from nooa.context_blocks import ResultStatus
from nooa.events import PythonOutput, Task
from nooa.runtime import events as events_module
from nooa.unifiedllm import FakeLLMClient

_LLM = FakeLLMClient()


class _TestAgent(Agent, llm=_LLM):
    pass


@pytest.fixture
def api_with_event():
    agent = _TestAgent()
    event = Task(prompt="test")
    agent.event_manager.add(event)
    api = agent.events
    tag = list(agent.event_manager.keys())[0]
    return api, tag


def test_query_works():
    agent = _TestAgent()
    assert isinstance(agent.events.query(), list)


def test_get_single_returns_event(api_with_event):
    api, tag = api_with_event
    assert api.get(tag) is not None


def test_get_list_returns_found(api_with_event):
    api, tag = api_with_event
    result = api.get([tag, "missing"])
    assert len(result) == 1


def test_get_list_empty_for_all_missing():
    agent = _TestAgent()
    assert agent.events.get(["nonexistent-1", "nonexistent-2"]) == []


def test_getitem_returns_event(api_with_event):
    api, tag = api_with_event
    assert api[tag] is not None


def test_getitem_list_returns_events(api_with_event):
    api, tag = api_with_event
    result = api[[tag]]
    assert len(result) == 1


def test_getitem_raises_for_missing():
    agent = _TestAgent()
    with pytest.raises(KeyError):
        _ = agent.events["nonexistent"]


def test_getitem_list_raises_for_missing():
    agent = _TestAgent()
    with pytest.raises(KeyError):
        _ = agent.events[["nonexistent-1", "nonexistent-2"]]


def test_contains(api_with_event):
    api, tag = api_with_event
    assert tag in api
    assert "missing" not in api


def test_repr(api_with_event):
    api, _ = api_with_event
    assert "EventsApi" in repr(api)


def test_collapse_returns_summary_tag():
    """collapse() delegates to EventManager and returns the summary tag."""
    agent = _TestAgent()
    em = agent.event_manager
    for _ in range(5):
        em.add(Task(prompt="filler"))
    tags = list(em.keys())
    first, last = tags[0], tags[-1]
    summary_tag = agent.events.collapse(first, last, summary_text="collapsed")
    assert ".." in summary_tag
    assert agent.events.get(summary_tag) is not None
    # Individual collapsed tags remain accessible
    assert agent.events.get(first) is not None
    assert agent.events.get(last) is not None


@pytest.mark.parametrize(
    "start,end,previous",
    [
        (1, 3, None),
        ("1", 3, None),
        (1, "3", None),
        ("1", "3", None),
        ("1..2", 3, ("1", "2")),
        (1, "2..3", ("2", "3")),
        (1, 3, ("1", "2")),
    ],
)
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_collapse_accepts_existing_integer_tags(start, end, previous, backend, tmp_path, capsys):
    from nooa.storage.sqlite import SQLiteStorageManager

    agent = _TestAgent()
    storage = SQLiteStorageManager(tmp_path / "events.db") if backend == "sqlite" else None
    if storage is not None:
        agent.event_manager.set_backend(storage.event_backend)
    try:
        tags = [agent.event_manager.add(Task(prompt=f"original {i}")) for i in range(3)]
        assert tags == ["1", "2", "3"]
        if previous:
            agent.events.collapse(*previous, summary_text="earlier summary")
        children = agent.events.keys()
        capsys.readouterr()

        result = agent.events.collapse(start, end, summary_text="combined summary")

        assert result == "1..3"
        assert agent.events.keys() == [result]
        assert agent.events[result].children_tags == children
        assert agent.events[result].summary_text == "combined summary"
        assert all(agent.events.get(tag) is not None for tag in tags)
        assert capsys.readouterr().out == ""
    finally:
        if storage is not None:
            storage.close()


@pytest.mark.parametrize("bad", [0, 999, True, False, 1.0, None])
@pytest.mark.parametrize("side", ["start", "end"])
def test_collapse_invalid_numeric_boundary_does_not_change_history(bad, side, capsys):
    agent = _TestAgent()
    tags = [agent.event_manager.add(Task(prompt="original")) for _ in range(3)]
    before = agent.events.keys()
    start, end = (bad, tags[-1]) if side == "start" else (tags[0], bad)
    error = ValueError if type(bad) is int else TypeError
    with pytest.raises(error, match="tag"):
        agent.events.collapse(start, end, summary_text="must not be written")
    assert agent.events.keys() == before
    assert all(agent.events[tag].prompt == "original" for tag in tags)
    assert "Please use strings" not in capsys.readouterr().out


@pytest.mark.parametrize("nested", [False, True])
def test_summary_documents_working_archive_recovery(nested):
    """Recovery instructions come from the archive, not generated summary text."""
    agent = _TestAgent()
    originals = [Task(prompt="needle: exact decision"), Task(prompt="other detail")]
    tags = [agent.event_manager.add(event) for event in originals]
    summary_tag = agent.events.collapse(*tags, summary_text="short recap")
    if nested:
        last = agent.event_manager.add(Task(prompt="later detail"))
        summary_tag = agent.events.collapse(summary_tag, last, summary_text="second recap")
    summary = agent.events[summary_tag]
    search = 'self.events.query(query="keyword", limit=10)'
    read = f'self.events["{tags[0]}"]'
    expand = f'self.events[self.events["{summary_tag}"].children_tags]'
    for expression in (search, read, expand):
        assert expression in summary.doc
    assert "archived" in summary.doc
    assert "nested" in summary.doc
    # Execute the documented API operations: collapse must not hide source data.
    assert agent.events.query(query="needle", limit=10) == [originals[0]]
    assert agent.events[tags[0]] is originals[0]
    children = agent.events[summary.children_tags]
    if nested:
        children = agent.events[children[0].children_tags]
    assert children == originals


@pytest.mark.parametrize("formatter_name", ["MarkdownBlockFormatter", "XMLBlockFormatter"])
def test_summary_recovery_instructions_reach_model_context(formatter_name):
    from nooa.context_blocks import formatter

    agent = _TestAgent()
    tag = agent.event_manager.add(Task(prompt="original"))
    summary = agent.events[agent.events.collapse(tag, tag, summary_text="recap")]
    rendered = getattr(formatter, formatter_name)().format_event(summary)
    assert "self.events.query" in rendered
    assert "limit=10" in rendered
    assert "children_tags" in rendered


def test_keys_reflects_active_tags():
    """keys() exposes the active tag list from the manager."""
    agent = _TestAgent()
    em = agent.event_manager
    assert agent.events.keys() == list(em.keys())
    em.add(Task(prompt="one"))
    em.add(Task(prompt="two"))
    keys = agent.events.keys()
    assert len(keys) == 2
    assert keys == list(em.keys())
    # After collapse, range tag replaces individual tags in keys()
    first, last = keys[0], keys[-1]
    agent.events.collapse(first, last)
    post_keys = agent.events.keys()
    assert len(post_keys) == 1
    assert ".." in post_keys[0]


def test_collapse_invalid_range_raises():
    """collapse() with invalid range propagates ValueError."""
    agent = _TestAgent()
    with pytest.raises((ValueError, KeyError)):
        agent.events.collapse("999", "1000")


def test_query_filters_execution_status_and_limit():
    agent = _TestAgent()
    for count, status in enumerate(
        (ResultStatus.ERROR, ResultStatus.COMPLETE, ResultStatus.ERROR), start=1
    ):
        agent.event_manager.add(
            PythonOutput(
                tool_call_id=str(count),
                execution_count=count,
                execution_status=status,
                error="failed" if status is ResultStatus.ERROR else "",
            )
        )

    failures = agent.events.query(type="PythonOutput", execution_status="error", limit=1)

    assert len(failures) == 1
    assert failures[0].execution_count == 3


def test_python_output_excerpt_returns_labeled_stdout():
    agent = _TestAgent()
    tag = agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell-1",
            execution_count=1,
            execution_status=ResultStatus.COMPLETE,
            stdout="Revenue: $42",
        )
    )

    excerpt = agent.events.python_output_excerpt(tag)

    assert excerpt.startswith(f'PythonOutput tag="{tag}" (execution_status=complete)')
    assert "stdout (bounded excerpt):\nRevenue: $42" in excerpt


def test_python_output_excerpt_uses_configured_event_string_limit(monkeypatch):
    agent = _TestAgent()
    tag = agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell-1",
            execution_count=1,
            execution_status=ResultStatus.COMPLETE,
            stdout="0123456789abcdef",
        )
    )
    owners = []

    def configured(_config, owner=None):
        owners.append(owner)
        return SimpleNamespace(event_format=SimpleNamespace(max_string=8))

    monkeypatch.setattr(events_module, "effective", configured)

    excerpt = agent.events.python_output_excerpt(tag)

    assert "stdout (bounded excerpt):\n" in excerpt
    assert (
        f'0123\n[... 8 chars omitted; saved text: self.events["{tag}"].stdout]\ncdef'
    ) in excerpt
    assert "456789ab" not in excerpt
    assert owners == [agent]


def test_python_output_excerpt_preserves_full_stdout_when_limit_is_unbounded(monkeypatch):
    agent = _TestAgent()
    stdout = "complete output at full configured length"
    tag = agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell-1",
            execution_count=1,
            execution_status=ResultStatus.COMPLETE,
            stdout=stdout,
        )
    )
    monkeypatch.setattr(
        events_module,
        "effective",
        lambda _config, owner=None: SimpleNamespace(event_format=SimpleNamespace(max_string=None)),
    )

    excerpt = agent.events.python_output_excerpt(tag)

    assert excerpt.endswith(f"stdout (bounded excerpt):\n{stdout}")


def test_python_output_excerpt_supports_nonweakref_owner_with_its_own_limits():
    from nooa.config import FormatConfig, TruncationConfig
    from nooa.runtime.event_manager import EventManager

    owner = SimpleNamespace(
        event_manager=EventManager(),
        _truncation=TruncationConfig(event_format=FormatConfig(max_string=4)),
    )
    api = events_module.EventsApi(owner)
    tag = owner.event_manager.add(
        PythonOutput(
            tool_call_id="cell",
            execution_count=1,
            execution_status=ResultStatus.COMPLETE,
            stdout="0123456789",
        )
    )

    assert api.python_output_excerpt(tag).endswith(
        f'01\n[... 6 chars omitted; saved text: self.events["{tag}"].stdout]\n89'
    )
    assert owner.event_manager.get(tag).stdout == "0123456789"


def test_python_output_excerpt_can_read_archived_tag():
    agent = _TestAgent()
    output_tag = agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell-1",
            execution_count=1,
            execution_status=ResultStatus.COMPLETE,
            stdout="archived evidence",
        )
    )
    task_tag = agent.event_manager.add(Task(prompt="later work"))
    agent.events.collapse(output_tag, task_tag, summary_text="short recap")

    excerpt = agent.events.python_output_excerpt(output_tag)

    assert f'tag="{output_tag}"' in excerpt
    assert "archived evidence" in excerpt


def test_python_output_excerpt_rejects_missing_wrong_type_and_non_tag():
    agent = _TestAgent()
    task_tag = agent.event_manager.add(Task(prompt="not output"))

    with pytest.raises(KeyError, match="9999"):
        agent.events.python_output_excerpt("9999")
    with pytest.raises(TypeError, match="not PythonOutput"):
        agent.events.python_output_excerpt(task_tag)
    with pytest.raises(ValueError, match="Invalid tag"):
        agent.events.python_output_excerpt("not-a-tag")
    with pytest.raises(ValueError, match="one numeric event tag"):
        agent.events.python_output_excerpt("1..3")


def test_python_output_excerpt_uses_tag_lookup_without_observing_returned_event(monkeypatch):
    agent = _TestAgent()
    tag = agent.event_manager.add(
        PythonOutput(
            tool_call_id="cell-1",
            execution_count=1,
            execution_status=ResultStatus.COMPLETE,
            stdout="archived stdout",
        )
    )
    next_tag = agent.event_manager.add(Task(prompt="later event"))
    agent.events.collapse(tag, next_tag, summary_text="short recap")
    observations = []
    monkeypatch.setattr(events_module, "observe_context", lambda *a, **kw: observations.append(kw))
    monkeypatch.setattr(
        agent.event_manager._backend,
        "get_by_id",
        lambda _event_id: pytest.fail("excerpt lookup must not fall back to UUID"),
    )

    excerpt = agent.events.python_output_excerpt(tag)
    with pytest.raises(TypeError, match="not PythonOutput"):
        agent.events.python_output_excerpt(next_tag)

    assert "archived stdout" in excerpt
    assert observations == []


def test_python_output_excerpt_does_not_treat_numeric_tag_as_uuid_fallback(monkeypatch):
    agent = _TestAgent()
    event = PythonOutput(
        tool_call_id="cell-1",
        execution_count=1,
        execution_status=ResultStatus.COMPLETE,
        stdout="different event",
    )
    monkeypatch.setattr(agent.event_manager._backend, "get_by_id", lambda _key: event)

    with pytest.raises(KeyError, match="999"):
        agent.events.python_output_excerpt("999")


def test_rejected_summary_rewrite_is_reported_as_error(monkeypatch):
    import importlib

    manager_module = importlib.import_module("nooa.runtime.event_manager")
    agent = _TestAgent()
    first = agent.event_manager.add(Task(prompt="first"))
    second = agent.event_manager.add(Task(prompt="second"))
    tag = agent.events.collapse(first, second, summary_text="original")
    observations = []
    monkeypatch.setattr(
        agent.event_manager._backend,
        "update",
        lambda *_a, **_kw: False,
    )
    monkeypatch.setattr(
        manager_module,
        "observe_context",
        lambda _manager, operation, **kwargs: observations.append((operation, kwargs)),
    )

    with pytest.raises(KeyError, match="no longer exists"):
        agent.events.collapse(first, second, summary_text="replacement")

    assert observations == [("collapse", {"status": "error"})]
    assert agent.event_manager._backend.get(tag).summary_text == "original"


def _agent_with_tasks(count: int = 4):
    agent = _TestAgent()
    tags = [agent.event_manager.add(Task(prompt=f"task {n}")) for n in range(count)]
    return agent, tags


@pytest.mark.parametrize(
    "bad",
    ["python_cell:0#188d", "prefill_37e22754", 'sys tag="1"', '<sys tag="1">', "", "abc"],
)
def test_collapse_invalid_tag_explains_valid_tags_without_changing_history(bad):
    agent, tags = _agent_with_tasks()
    before = agent.events.keys()
    with pytest.raises(ValueError) as error:
        agent.events.collapse(bad, tags[-1], "must not be written")
    message = str(error.value)
    assert '<sys tag="N">' in message
    assert '"2..40"' in message
    assert "self.events.keys()" in message
    assert agent.events.keys() == before


def test_collapse_doc_says_synchronous_and_tag_format():
    import inspect

    from nooa.runtime.events import EventsApi

    doc = inspect.getdoc(EventsApi.collapse)
    assert doc.splitlines()[0].endswith("Synchronous: do not await.")
    assert '<sys tag="N">' in doc
    assert not inspect.iscoroutinefunction(EventsApi.collapse)


def test_collapse_hint_names_the_real_parameters():
    """The context_usage compaction hint (shown on every turn) names collapse()'s
    real parameters, and filled in with tags it runs."""
    import inspect

    from nooa.context_blocks.models import ContextWindowStats
    from nooa.runtime.events import EventsApi

    rendered = ContextWindowStats(
        context_blocks_count=1,
        events_count=1,
        context_blocks_chars=1,
        events_chars=1,
        prompt_tokens=1_000,
        model_context_window=100_000,
    ).format()
    hint = "self.events.collapse(start_tag, end_tag, summary_text=...)"
    assert f"Compact history: {hint}" in rendered
    params = list(inspect.signature(EventsApi.collapse).parameters)
    assert params[1:4] == ["start_tag", "end_tag", "summary_text"]

    agent = _TestAgent()
    for n in range(45):
        agent.event_manager.add(Task(prompt=f"task {n}"))
    call = hint.replace("start_tag", '"2"').replace("end_tag", '"40"').replace("...", '"recap"')
    result = eval(call, {"self": agent})  # noqa: S307 - fixed, test-owned string
    assert result == "2..40"


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({}, "first"),
        ({"summary_text": None}, "first"),
        ({"summary_text": "second"}, "second"),
        ({"summary_text": ""}, ""),
    ],
)
def test_recollapse_of_a_summary_range_reuses_it_in_place(backend, tmp_path, kwargs, expected):
    """Collapsing a summary's own range again keeps the summary (SQLite used to raise
    IntegrityError after archiving it)."""
    from nooa.storage.sqlite import SQLiteStorageManager

    agent = _TestAgent()
    storage = SQLiteStorageManager(tmp_path / "events.db") if backend == "sqlite" else None
    if storage is not None:
        agent.event_manager.set_backend(storage.event_backend)
    try:
        tags = [agent.event_manager.add(Task(prompt=f"original {i}")) for i in range(5)]
        assert agent.events.collapse("2", "4", summary_text="first") == "2..4"
        children = agent.events["2..4"].children_tags

        assert agent.events.collapse("2", "4", **kwargs) == "2..4"

        assert agent.events.keys() == ["1", "2..4", "5"]
        assert agent.events["2..4"].summary_text == expected
        assert agent.events["2..4"].children_tags == children
        assert all(agent.events.get(tag) is not None for tag in tags)
    finally:
        if storage is not None:
            storage.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_collapse_inside_a_summary_raises_without_changing_history(backend, tmp_path):
    from nooa.storage.sqlite import SQLiteStorageManager

    agent = _TestAgent()
    storage = SQLiteStorageManager(tmp_path / "events.db") if backend == "sqlite" else None
    if storage is not None:
        agent.event_manager.set_backend(storage.event_backend)
    try:
        for i in range(5):
            agent.event_manager.add(Task(prompt=f"original {i}"))
        agent.events.collapse("2", "4", summary_text="first")
        before = agent.events.keys()

        with pytest.raises(ValueError, match="already collapsed into summary '2..4'"):
            agent.events.collapse("3", "3", summary_text="part of it")

        assert agent.events.keys() == before
        assert agent.events["2..4"].summary_text == "first"
    finally:
        if storage is not None:
            storage.close()
