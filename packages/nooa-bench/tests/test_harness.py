# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The harness protocol: one set-up object, three calls, and the default harness for a plain agent."""

import asyncio
import inspect

import pytest
from nooa_bench.harness import (
    DefaultHarness,
    Harness,
    HarnessBase,
    TaskSetup,
    check_harness,
    is_harness,
    unused_task_parts,
)

from nooa.setup_log import collect_setup
from nooa.skill import Skill
from nooa.unifiedllm import Tool


class Plain:
    """A plain agent: the model client and one async turn. It knows nothing of hosts."""

    def __init__(self, llm, workdir=None, style="short"):
        self.llm, self.workdir, self.style = llm, workdir, style
        self.closed = 0

    async def solve(self, task):
        return f"{self.style}:{task}"

    async def go(self, task):
        return f"went:{task}"

    async def aclose(self):
        self.closed += 1


class WithImages(Plain):
    async def solve(self, task, attachments=None):
        return f"{task}+{len(attachments or [])}"


class Looping(Plain):
    """An agent with a tool-calling loop: it keeps its function tools in ``extra_tools``."""

    def __init__(self, llm, **kwargs):
        super().__init__(llm, **kwargs)
        self.extra_tools = []


class Records(Plain):
    """An agent that names the session folder and the command timeout."""

    def __init__(self, llm, sessions_dir=None, working_dir=None, command_timeout_seconds=9.0):
        super().__init__(llm)
        self.given = (sessions_dir, working_dir, command_timeout_seconds)


def _tools(calls=None):
    calls = calls if calls is not None else []

    async def lookup(key: str = "") -> str:
        calls.append(key)
        return f"found:{key}"

    return (Tool(name="lookup", description="Look a key up.", callable=lookup),)


class Server:
    """Stands for one connected MCP server: an object with a method per tool."""

    _tool_method_names = ("search",)

    async def search(self, query: str = "") -> str:
        """Search the documents."""
        return f"hit:{query}"


def _connecting(log):
    async def connect(grants):
        log.append(sorted(grants))
        return {name.replace("-", "_"): Server() for name in grants}

    return connect


async def test_the_default_harness_gives_a_plain_agent_what_the_task_brings():
    connections: list = []
    setup = TaskSetup(
        workdir="/work",
        tools=_tools(),
        mcp_servers={"docs": {"url": "http://x/mcp"}},
        _connect=_connecting(connections),
    )
    with collect_setup() as report:
        harness = DefaultHarness.for_agent(Plain)("LLM", setup, style="long")
        assert isinstance(harness, Harness)
        assert connections == []  # connected during the turn, not at construction
        assert await harness.solve("fix it") == "long:fix it"
        await harness.close()
        await harness.close()  # a second close does nothing
    agent = harness.agent
    assert (agent.llm, agent.workdir, agent.closed) == ("LLM", "/work", 1)
    assert isinstance(agent.task_tools, Skill)
    assert await agent.task_tools.lookup(key="a") == "found:a"
    assert await agent.docs.search(query="q") == "hit:q"
    assert [(e["step"], e["item"], e["outcome"]) for e in report] == [
        ("constructor", "workdir", "given"),
        ("constructor", "style", "given"),
        ("tool", "task_tools", "bound"),
        ("mcp_server", "docs", "connected"),
        ("mcp_server", "docs", "bound"),
    ]
    assert unused_task_parts(setup) == []


async def test_a_tool_calling_agent_gets_the_tools_and_mcp_tools_as_function_tools():
    setup = TaskSetup(
        workdir="/w", tools=_tools(), mcp_servers={"my-docs": {}}, _connect=_connecting([])
    )
    harness = DefaultHarness.for_agent(Looping)(None, setup)
    assert harness.agent.extra_tools == []  # bound when the turn starts, not by the constructor
    await harness.solve("go")
    assert [tool.name for tool in harness.agent.extra_tools] == ["lookup", "mcp__my_docs__search"]


async def test_the_turn_method_and_the_tool_binder_are_options_of_the_default_harness():
    bound: list = []
    harness_class = DefaultHarness.for_agent(
        Plain, method="go", bind_tools=lambda agent, tools: bound.append((agent, tools))
    )
    assert is_harness(harness_class) and check_harness(harness_class) == []
    harness = harness_class(None, TaskSetup(workdir="/w", tools=_tools()))
    assert await harness.solve("x") == "went:x"
    assert [(agent, [tool.name for tool in tools]) for agent, tools in bound] == [
        (harness.agent, ["lookup"])
    ]
    assert not hasattr(harness.agent, "task_tools")  # the binder replaced the default
    with pytest.raises(ValueError, match="has no method `missing`"):
        DefaultHarness.for_agent(Plain, method="missing")(None, TaskSetup(workdir="/w"))
    with pytest.raises(TypeError, match="use for_agent"):
        DefaultHarness(None, TaskSetup(workdir="/w"))


async def test_a_plain_agent_gets_the_folders_and_the_timeout_it_names():
    setup = TaskSetup(workdir="/w", sessions_dir="/s", command_timeout_seconds=30.0)
    with collect_setup() as report:
        harness = DefaultHarness.for_agent(Records)(None, setup)
    assert harness.agent.given == ("/s", "/w", 30.0)
    assert not [e for e in report if e["outcome"] == "skipped"]
    # The run's own setting of such a name wins, and an absent value leaves the agent's default.
    harness = DefaultHarness.for_agent(Records)(None, TaskSetup(workdir="/w"), working_dir="/mine")
    assert harness.agent.given == (None, "/mine", 9.0)


@pytest.mark.parametrize(
    "name", ["workdir", "working_dir", "sessions_dir", "command_timeout_seconds"]
)
def test_only_a_parameter_the_constructor_names_receives_a_part_of_the_set_up(name):
    """Nothing is guessed: a class that forwards ``**kwargs`` never sees what it did not ask for."""
    import inspect

    setup = TaskSetup(workdir="/w", sessions_dir="/s", command_timeout_seconds=5.0)
    for kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.VAR_POSITIONAL,
        inspect.Parameter.VAR_KEYWORD,
    ):

        class Recording:
            def __init__(self, *args, **kwargs):
                self.kwargs = kwargs

            async def solve(self, task):
                return task

        Recording.__signature__ = inspect.Signature([inspect.Parameter(name, kind)])
        supported = kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        given = DefaultHarness.for_agent(Recording)(None, setup, mine=1).agent.kwargs
        assert given == ({"llm": None, "mine": 1} | ({name: given.get(name)} if supported else {}))
        assert (name in given) is supported


async def test_what_the_default_harness_does_not_use_is_reported_and_skills_are_refused():
    with collect_setup() as report:
        DefaultHarness.for_agent(Plain)(
            None, TaskSetup(workdir="/w", metadata={"k": "v"}, sessions_dir="/s")
        )
    skipped = {e["item"] for e in report if e["outcome"] == "skipped"}
    assert skipped == {"metadata", "sessions_dir"}
    with pytest.raises(ValueError, match="brings skills .*write a harness for this agent"):
        DefaultHarness.for_agent(Plain)(None, TaskSetup(workdir="/w", skills_dir="/task/skills"))


async def test_a_name_the_agent_already_uses_is_refused_not_shadowed():
    class Taken(Plain):
        task_tools = "mine"
        docs = "mine too"

    # Refused when the turn starts: the harness exists by then, so the host can close it.
    refused = DefaultHarness.for_agent(Taken)(None, TaskSetup(workdir="/w", tools=_tools()))
    with pytest.raises(ValueError, match="cannot bind the task's tools as agent.task_tools"):
        await refused.solve("x")
    await refused.close()
    setup = TaskSetup(workdir="/w", mcp_servers={"docs": {}}, _connect=_connecting([]))
    with pytest.raises(ValueError, match="cannot bind MCP server 'docs'"):
        await DefaultHarness.for_agent(Taken)(None, setup).solve("x")


async def test_attachments_are_refused_before_any_mcp_server_is_connected():
    connections: list = []
    setup = TaskSetup(workdir="/w", mcp_servers={"docs": {}}, _connect=_connecting(connections))
    with pytest.raises(ValueError, match="takes no `attachments`"):
        await DefaultHarness.for_agent(Plain)(None, setup).solve("look", ["image"])
    assert connections == []
    assert await DefaultHarness.for_agent(WithImages)(None, setup).solve("look", ["i"]) == "look+1"
    assert connections == [["docs"]]


async def test_mcp_servers_are_connected_once_and_the_host_can_release_them():
    connections: list = []
    setup = TaskSetup(workdir="/w", mcp_servers={"docs": {}}, _connect=_connecting(connections))
    assert setup.connected_mcp_servers == {}
    first = await setup.connect_mcp_servers()
    second = await setup.connect_mcp_servers()
    assert connections == [["docs"]] and first["docs"] is second["docs"]
    assert setup.connected_mcp_servers["docs"] is first["docs"]
    # No grants: nothing to connect. Grants without a host that connects: say so.
    assert await TaskSetup(workdir="/w").connect_mcp_servers() == {}
    with pytest.raises(RuntimeError, match="connects no MCP servers"):
        await TaskSetup(workdir="/w", mcp_servers={"docs": {}}).connect_mcp_servers()


def test_skill_bindings_go_to_the_hosts_list_and_into_the_report():
    bindings: list = []
    setup = TaskSetup(workdir="/w", skills_dir="/task/skills", _skill_bindings=bindings)
    record = {"source_folder": "/task/skills/pdf", "declared_name": "pdf", "binding": "pdf"}
    with collect_setup() as report:
        assert unused_task_parts(setup) == ["the task's skills (/task/skills) were not bound"]
        setup.report_skill_bindings([record])
    assert bindings == [record] and setup.skill_bindings is bindings
    assert [(e["step"], e["item"], e["outcome"]) for e in report] == [("skill", "pdf", "bound")]
    assert unused_task_parts(setup) == []


def test_the_tools_skill_documents_each_tool_and_names_its_call_path():
    setup = TaskSetup(workdir="/w", tools=list(_tools()))
    assert isinstance(setup.tools, tuple)
    skill = setup.tools_skill(attr="env")
    assert "await self.env.<name>(...)" in type(skill).__doc__ and "lookup" in type(skill).__doc__
    assert type(skill).lookup.__doc__ == "Look a key up."
    assert TaskSetup(workdir="/w").tools_skill() is None


def test_what_a_harness_did_not_use_is_named():
    setup = TaskSetup(
        workdir="/w",
        tools=_tools(),
        mcp_servers={"my-docs": {}, "extra": {"required": False}},
        skills_dir="/task/skills",
    )
    assert unused_task_parts(setup) == [
        "the task's tools (1 tool(s): lookup) were not bound",
        "the required MCP server 'my-docs' was not connected",
        "the task's skills (/task/skills) were not bound",
    ]
    # What the harness tells the set-up counts, with or without a collected report: a line
    # the log filtered out or a report that was cut must not fail a good run.
    setup.report_used("tool", "task_tools", "given")
    setup.report_used("mcp_server", "my_docs", "connected")
    assert unused_task_parts(setup) == ["the task's skills (/task/skills) were not bound"]
    with pytest.raises(ValueError, match="outcome must be one of"):
        setup.report_used("tool", "task_tools", "skipped")


class Good:
    harness_protocol = 1

    def __init__(self, llm, setup, **settings):
        pass

    async def solve(self, task, attachments=None):
        return task

    async def close(self):
        pass


class Unmarked(Good):
    harness_protocol = None


class NoSetup(Good):
    def __init__(self, llm):
        pass


class Forwarding(Good):
    def __init__(self, setup, **kwargs):
        pass


class SyncClose(Good):
    def close(self):
        pass


class NoAttachments(Good):
    async def solve(self, task):
        return task


class PolicyWithoutReceipt(Good):
    benchmark_policy_required = True


class TaskArgument:
    """A plain agent whose constructor happens to name ``task`` or ``setup``: still a plain agent."""

    def __init__(self, llm, task=None, setup=None):
        pass


def test_the_check_names_each_gap():
    assert check_harness(Good) == [] and is_harness(Good)
    assert check_harness(Forwarding) == []  # `llm` may arrive through **kwargs
    assert not is_harness(Plain) and not is_harness(TaskArgument) and not is_harness(Good(1, 2))
    assert check_harness(Unmarked) == [
        "Unmarked: no `harness_protocol = 1`, so it is read as a plain agent"
    ]
    assert check_harness(NoSetup) == ["NoSetup: the constructor takes no `setup` (the TaskSetup)"]
    assert check_harness(SyncClose) == ["SyncClose.close is not `async def`"]
    assert "takes no `attachments`" in check_harness(NoAttachments)[0]
    assert "no `benchmark_policy_receipt()` method" in check_harness(PolicyWithoutReceipt)[0]
    assert check_harness("x") == ["'x' is not a class"]


def test_a_tool_without_a_parameter_model_shows_the_parameters_of_its_callable():
    async def search(query: str, limit: int = 5) -> str:
        return f"{query}:{limit}"

    tool = Tool(name="search", description="Search the notes.", callable=search)
    method = type(TaskSetup(workdir="/w", tools=[tool]).tools_skill()).search
    parameters = inspect.signature(method).parameters
    assert list(parameters) == ["self", "query", "limit"]
    assert parameters["query"].default is inspect.Parameter.empty
    assert parameters["limit"].default == 5
    assert method.__doc__ == "Search the notes."  # a callable carries no argument texts


async def test_an_agents_own_skill_at_the_tools_name_is_refused_not_replaced():
    class WithSkill(Plain):
        def __init__(self, llm, **kwargs):
            super().__init__(llm, **kwargs)
            self.task_tools = Skill(content="The agent's own notes.")

    harness = DefaultHarness.for_agent(WithSkill)(None, TaskSetup(workdir="/w", tools=_tools()))
    own = harness.agent.task_tools
    with pytest.raises(ValueError, match="cannot bind the task's tools as agent.task_tools"):
        await harness.solve("x")
    assert harness.agent.task_tools is own


def test_grants_named_twice_are_refused_with_the_reason():
    class Connects(Plain):
        def __init__(self, llm, mcp_servers=None, **kwargs):
            super().__init__(llm, **kwargs)

    setup = TaskSetup(workdir="/w", mcp_servers={"docs": {}})
    with pytest.raises(ValueError, match="given by the task's grants"):
        DefaultHarness.for_agent(Connects)(None, setup, mcp_servers={"other": {}})


async def test_a_set_up_without_a_connector_connects_nothing():
    """A harness under a benchmark policy gets no connector from the worker: it cannot open a
    granted server outside the policy's sight."""
    setup = TaskSetup(workdir="/w", mcp_servers={"docs": {}}, _connect=None)
    with pytest.raises(RuntimeError, match="connects no MCP servers"):
        await setup.connect_mcp_servers()
    assert setup.connected_mcp_servers == {}


async def test_callers_that_overlap_share_one_connection():
    """Two calls that overlap open the servers once: both get the same tools, and the host has
    exactly one set to close."""
    attempts: list = []

    async def slow_connect(grants):
        attempts.append(sorted(grants))
        await asyncio.sleep(0.01)
        return {name: object() for name in grants}

    setup = TaskSetup(workdir="/w", mcp_servers={"docs": {}}, _connect=slow_connect)
    first, second = await asyncio.gather(setup.connect_mcp_servers(), setup.connect_mcp_servers())
    assert attempts == [["docs"]]
    assert first["docs"] is second["docs"] is setup.connected_mcp_servers["docs"]
    assert len(setup.connected_mcp_servers) == 1


async def test_a_plain_agent_with_only_discard_is_released_when_its_turn_never_ran():
    released: list[str] = []

    class OnlyDiscard:
        def __init__(self, llm):
            pass

        async def solve(self, task):
            return task

        def discard(self):
            released.append("discarded")

    harness = DefaultHarness.for_agent(OnlyDiscard)(None, TaskSetup(workdir="/w"))
    await harness.close()
    await harness.close()
    assert released == ["discarded"]


def test_a_tool_name_that_the_skill_itself_uses_is_refused_by_name():
    async def call() -> str:
        return "x"

    for name in ("__init__", "attach", "_private"):
        with pytest.raises(ValueError, match="names are reserved"):
            TaskSetup(
                workdir="/w", tools=[Tool(name=name, description="d", callable=call)]
            ).tools_skill()


def test_a_plain_policy_agent_keeps_its_policy_members_on_the_harness():
    """A host reads the policy members from the harness; for a plain agent class under a
    policy the default harness passes them through."""

    class Guarded(Plain):
        benchmark_policy_required = True
        benchmark_policy_gym_tools = True

        def __init__(self, llm, **kwargs):
            super().__init__(llm, **kwargs)
            self.benchmark_guard = object()

        def benchmark_policy_receipt(self):
            return {"verdict": "pass"}

    harness_class = DefaultHarness.for_agent(Guarded)
    assert harness_class.benchmark_policy_required is True
    assert harness_class.benchmark_policy_gym_tools is True
    assert check_harness(harness_class) == []
    harness = harness_class(None, TaskSetup(workdir="/w"))
    assert harness.benchmark_guard is harness.agent.benchmark_guard
    assert harness.benchmark_policy_receipt() == {"verdict": "pass"}
    plain = DefaultHarness.for_agent(Plain)(None, TaskSetup(workdir="/w"))
    assert plain.benchmark_guard is None and plain.benchmark_policy_receipt() is None
    assert DefaultHarness.for_agent(Plain).benchmark_policy_required is False


def test_a_command_timeout_the_agent_does_not_take_is_reported_as_skipped():
    setup = TaskSetup(workdir="/w", command_timeout_seconds=30.0)
    with collect_setup() as report:
        DefaultHarness.for_agent(Plain)(None, setup)
    assert ("task", "command_timeout_seconds", "skipped") in [
        (e["step"], e["item"], e["outcome"]) for e in report
    ]


def test_a_plain_policy_agent_is_given_the_hosts_receipt_path_when_it_names_it():
    class WritesReceipt(Plain):
        def __init__(self, llm, benchmark_policy_path=None, **kwargs):
            super().__init__(llm, **kwargs)
            self.receipt_path = benchmark_policy_path

    setup = TaskSetup(workdir="/w", policy_receipt_path="/out/result.json.atom-policy.json")
    harness = DefaultHarness.for_agent(WritesReceipt)(None, setup)
    assert harness.agent.receipt_path == "/out/result.json.atom-policy.json"
    # An agent that does not name it is not handed it.
    DefaultHarness.for_agent(Plain)(None, setup)


def test_the_shell_agent_refuses_a_callers_shell_instead_of_ignoring_it():
    from nooa_bench.gym import ShellAgent

    async def remote(command: str) -> str:
        return ""

    with pytest.raises(TypeError, match="no longer takes run_command"):
        ShellAgent(None, run_command=remote)


# --- HarnessBase: two methods, and the protocol's duties are done ---------------------------------


class Minimal(HarnessBase):
    """All an author writes: how the agent is built and how its turn is run."""

    def build_agent(self, llm, setup, **settings):
        return Looping(llm, workdir=setup.workdir, **settings)

    async def run_turn(self, agent, task):
        return await agent.solve(task)


def _events(report):
    return [(e["step"], e["item"], e["outcome"]) for e in report]


async def test_a_harness_of_two_methods_binds_and_reports_what_the_task_brings():
    connections: list = []
    setup = TaskSetup(
        workdir="/work",
        tools=_tools(),
        mcp_servers={"docs": {"url": "http://x/mcp"}},
        _connect=_connecting(connections),
    )
    assert is_harness(Minimal) and check_harness(Minimal) == []
    with collect_setup() as report:
        harness = Minimal("LLM", setup, style="long")
        assert isinstance(harness, Harness)
        # Nothing is bound or connected by the constructor: the host can close what it holds.
        assert connections == [] and harness.agent.extra_tools == [] and report == []
        assert unused_task_parts(setup) != []
        assert await harness.solve("fix it") == "long:fix it"
        # What the worker asks after the turn: nothing the task brought was left unused.
        assert unused_task_parts(setup) == []
        await harness.close()
        await harness.close()  # a second close does nothing
    agent = harness.agent
    assert (agent.llm, agent.workdir, agent.closed) == ("LLM", "/work", 1)
    assert await agent.task_tools.lookup(key="a") == "found:a"
    assert await agent.docs.search(query="q") == "hit:q"
    assert [tool.name for tool in agent.extra_tools] == ["lookup", "mcp__docs__search"]
    assert _events(report) == [
        ("tool", "task_tools", "bound"),
        ("mcp_server", "docs", "connected"),
        ("mcp_server", "docs", "bound"),
    ]
    # A second turn binds nothing again.
    assert await harness.solve("again") == "long:again"
    assert connections == [["docs"]] and len(agent.extra_tools) == 2


async def test_a_subclass_overrides_one_step_and_the_rest_stays():
    class Connects(Looping):
        """An agent that connects MCP servers itself, once it is handed the grants."""

        grants: dict = {}

    class OwnServers(Minimal):
        def build_agent(self, llm, setup, **settings):
            return Connects(llm)

        async def bind_mcp_servers(self, agent, grants):
            agent.grants = dict(grants)
            for name in grants:
                self.setup.report_used("mcp_server", name, "given", detail="to the agent")

    connections: list = []
    setup = TaskSetup(
        workdir="/w",
        tools=_tools(),
        mcp_servers={"docs": {"url": "http://x/mcp"}},
        _connect=_connecting(connections),
    )
    with collect_setup() as report:
        harness = OwnServers(None, setup)
        await harness.solve("go")
    assert harness.agent.grants == {"docs": {"url": "http://x/mcp"}}
    assert connections == [] and not hasattr(harness.agent, "docs")
    assert _events(report) == [("tool", "task_tools", "bound"), ("mcp_server", "docs", "given")]
    assert unused_task_parts(setup) == []


async def test_a_step_that_does_not_report_fails_before_the_turn_runs():
    turns: list = []

    class Forgets(Minimal):
        def bind_tools(self, agent, tools):
            agent.mine = tools  # bound, and not reported

        async def run_turn(self, agent, task):
            turns.append(task)

    harness = Forgets(None, TaskSetup(workdir="/w", tools=_tools()))
    with pytest.raises(RuntimeError, match=r"Forgets did not report .*lookup\) were not bound"):
        await harness.solve("x")
    # The failure stays: a second call neither binds again nor runs without the tools.
    with pytest.raises(RuntimeError, match="could not be bound when the turn first started"):
        await harness.solve("x")
    assert turns == []
    await harness.close()
    assert harness.agent.closed == 1
    # An optional server that did not connect is nobody's fault.
    setup = TaskSetup(
        workdir="/w", mcp_servers={"extra": {"required": False}}, _connect=_connecting_none
    )
    assert await Minimal(None, setup).solve("x") == "short:x"


async def _connecting_none(grants):
    return {}


async def test_the_base_class_closes_once_and_keeps_the_turns_own_error(caplog):
    class Breaks(Minimal):
        closing = 0

        async def run_turn(self, agent, task):
            if task == "cancel":
                raise asyncio.CancelledError
            if task == "fail":
                raise ValueError("the turn's own error")
            return "fine"

        async def close_agent(self, agent):
            self.closing += 1
            raise OSError("the shell would not stop")

    for task, error in (("fail", ValueError), ("cancel", asyncio.CancelledError)):
        harness = Breaks(None, TaskSetup(workdir="/w"))
        with pytest.raises(error):
            await harness.solve(task)
        caplog.clear()
        await harness.close()  # the turn's error is what the host reports; this one is logged
        assert "closing Breaks after a failed turn failed" in caplog.text
        # Kept where the episode runner reads it (runtime["cleanup_unconfirmed"]).
        assert harness.cleanup_failure == "OSError: the shell would not stop"
        await harness.close()
        assert harness.closing == 1
    # After a turn that succeeded, and when no turn ran, a failed close is the host's to see.
    harness = Breaks(None, TaskSetup(workdir="/w"))
    assert await harness.solve("go") == "fine"
    with pytest.raises(OSError, match="would not stop"):
        await harness.close()
    await harness.close()
    assert harness.closing == 1 and harness.cleanup_failure is None
    # A turn that failed and a later one that succeeded: the last turn decides, so the
    # failed close is raised and not hidden by the earlier failure.
    harness = Breaks(None, TaskSetup(workdir="/w"))
    with pytest.raises(ValueError):
        await harness.solve("fail")
    assert await harness.solve("go") == "fine"
    with pytest.raises(OSError, match="would not stop"):
        await harness.close()
    assert harness.cleanup_failure is None
    unused = Breaks(None, TaskSetup(workdir="/w"))
    with pytest.raises(OSError):
        await unused.close()


async def test_the_episode_says_that_a_base_class_harness_was_not_cleaned_up(caplog):
    """A failed turn and a failed close: the episode keeps the turn's error and names the close."""
    from nooa_bench.gym import run_gym_episode

    class Breaks(Minimal):
        async def run_turn(self, agent, task):
            raise RuntimeError("the turn failed")

        async def close_agent(self, agent):
            raise OSError("the shell did not close")

    with caplog.at_level("WARNING"):
        episode = await run_gym_episode(
            lambda llm, tools: Breaks(llm, TaskSetup(workdir="/w")),
            lambda harness: harness.solve("anything"),
            model_url="http://example.invalid/v1",
        )
    assert episode.stop_reason == "error" and "the turn failed" in episode.error
    assert episode.runtime["cleanup_unconfirmed"] == "OSError: the shell did not close"


async def test_the_base_class_refuses_attachments_before_anything_is_bound_or_connected():
    connections: list = []
    setup = TaskSetup(
        workdir="/w", tools=_tools(), mcp_servers={"docs": {}}, _connect=_connecting(connections)
    )
    harness = Minimal(None, setup)
    with pytest.raises(ValueError, match="Minimal.run_turn takes no `attachments`"):
        await harness.solve("look", ["image"])
    assert connections == [] and harness.agent.extra_tools == []
    assert await harness.solve("look") == "short:look"  # the same task without them still runs

    class Seeing(Minimal):
        async def run_turn(self, agent, task, attachments):
            return f"{task}+{len(attachments)}"

    setup = TaskSetup(workdir="/w", mcp_servers={"docs": {}}, _connect=_connecting(connections))
    harness = Seeing(None, setup)
    assert await harness.solve("look", ["i", "j"]) == "look+2"
    assert await harness.solve("look") == "look+0"


def _skills_folder(root, *names):
    for name in names:
        (root / name).mkdir(parents=True)
        (root / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: The {name} guide.\n---\nUse the guide.\n",
            encoding="utf-8",
        )
    return root


async def test_a_task_with_skills_is_refused_unless_the_subclass_says_how_to_bind_them(tmp_path):
    from nooa import Agent
    from nooa.unifiedllm import FakeLLMClient

    skills = _skills_folder(tmp_path / "skills", "guide", "task-tools")
    built: list = []

    class Counting(Minimal):
        def build_agent(self, llm, setup, **settings):
            built.append(setup)
            return super().build_agent(llm, setup, **settings)

    # Refused by the constructor, before the agent is built: the task starts nothing.
    with pytest.raises(ValueError, match="brings skills .*Counting does not say how"):
        Counting(None, TaskSetup(workdir="/w", skills_dir=str(skills)))
    assert built == []

    class Coding(Agent):
        """An agent whose model writes Python against ``self``."""

    class WithSkills(HarnessBase):
        bind_skills = HarnessBase.bind_skills_as_attributes

        def build_agent(self, llm, setup, **settings):
            return Coding(llm=llm)

        async def run_turn(self, agent, task):
            return "done"

    setup = TaskSetup(workdir=str(tmp_path), tools=_tools(), skills_dir=str(skills))
    harness = WithSkills(FakeLLMClient([]), setup)
    assert setup.skill_bindings == []  # loaded by the constructor, bound when the turn starts
    assert await harness.solve("x") == "done"
    # The tools were bound first and keep their name; the skill of that name moved aside.
    assert setup.skill_bindings == [
        {"source_folder": str(skills / "guide"), "declared_name": "guide", "binding": "guide"},
        {
            "source_folder": str(skills / "task-tools"),
            "declared_name": "task-tools",
            "binding": "skill_task_tools",
        },
    ]
    agent = harness.agent
    assert agent.guide.id == "guide" and agent.skill_task_tools.id == "task-tools"
    assert await agent.task_tools.lookup(key="a") == "found:a"
    assert "self.guide: The guide guide." in str(agent.context_manager["task_skills"])
    assert unused_task_parts(setup) == []
    await harness.close()
    assert agent.guide._agent is None  # each skill's own shell is released with the harness


def test_a_harness_on_the_base_class_is_not_an_agent():
    from nooa import Agent

    with pytest.raises(TypeError, match="methods would be visible to the model"):

        class Both(HarnessBase, Agent):
            pass

    with pytest.raises(NotImplementedError, match="must define build_agent"):
        HarnessBase(None, TaskSetup(workdir="/w"))


async def test_a_harness_on_the_base_class_passes_the_workers_check_for_unused_parts(
    tmp_path, monkeypatch
):
    """Through the worker, as a host runs it: tools and a required MCP server, nothing dropped."""
    import json

    from nooa_bench import gym_worker

    class Worked(Minimal):
        async def run_turn(self, agent, task):
            return await agent.task_tools.lookup(key="a") + "+" + await agent.docs.search(query="q")

    monkeypatch.setattr(gym_worker, "_import", lambda name: Worked)
    monkeypatch.setattr(gym_worker, "resource_tools", lambda schemas, **access: list(_tools()))
    monkeypatch.setattr(gym_worker, "connect_mcp_servers", _connecting([]))
    monkeypatch.setattr("nooa.mcp.release_tool", lambda server: None)
    episode = await gym_worker.run_payload(
        {
            "task": "do the task",
            "agent": "probe:Worked",
            "model_url": "http://policy.invalid/v1",
            "workdir": str(tmp_path),
            "payload_version": 1,
            "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
            "tool_access": {"base_url": "http://resources.invalid"},
            "mcp_servers": {"docs": {"url": "http://docs.invalid/mcp"}},
        },
        tmp_path / "result.json",
        handle_sigterm=False,
    )
    assert episode.stop_reason == "completed", episode.error
    assert episode.return_value == "found:a+hit:q"
    assert [(e["step"], e["outcome"]) for e in json.loads(episode.runtime["setup"])] == [
        ("tool", "bound"),
        ("mcp_server", "connected"),
        ("mcp_server", "bound"),
    ]
