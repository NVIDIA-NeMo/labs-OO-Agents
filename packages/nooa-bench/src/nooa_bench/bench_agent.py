# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Generic benchmark agent for code and system tasks.

A single, non-specialized CodeAct agent that works on any task requiring shell
access inside a container. Not tuned for any particular benchmark -- the same
agent handles SWE-bench, Terminal-Bench, or any Harbor-compatible task.

Core contract:
- ``self.shell`` for persistent shell access (run/read/replace/write_file)
- Structured return: the agent must declare solution_description, evidence,
  and how_to_verify when finishing -- forcing reflection before return.
"""

from __future__ import annotations

from nooa import hidden as _hidden

# The core TaskResult, re-exported: bench results and the Atom agent's child
# results are one class. Visible to generated cells.
from nooa.errors import hints as _hints
from nooa.interactive import TaskResult
from nooa.tools import shell_tools as _shell_tools
from nooa.tools.method_writing_lib import MethodWriting
from nooa.tools.shell_tools import ShellTools

_agentdoc_hidden_names = {"_hidden"}

with _hidden:
    import logging
    import os
    from pathlib import Path
    from typing import TYPE_CHECKING, Annotated, Any

    from nooa import Agent, Context, no_trace, strategy
    from nooa.agentdoc import doc, spec
    from nooa.atif import atif_scope
    from nooa.config import CodeActConfig, LoopGuardConfig
    from nooa.context_blocks import BlockMetadata, Role
    from nooa.context_view import Block
    from nooa.default_context_view import CodeActV2View
    from nooa.interactive import SummarizationConfig, install_summarizer
    from nooa.media import Media
    from nooa.strategies import CodeActV2
    from nooa.strategies.prefill import InspectInputsPrefill
    from nooa.unifiedllm import FakeLLMClient

    # The task text is rendered in full; other inputs keep the default bounds.
    _TaskDescription = Annotated[str, spec(max_string=None)]

    def _mkdir_recording_folder(folder: Path) -> None:
        """Create missing directories owner-only; leave existing permissions alone."""
        try:
            folder.mkdir(mode=0o700, exist_ok=True)
        except FileNotFoundError:
            # Path.mkdir(parents=True) applies the requested mode only to the leaf.
            _mkdir_recording_folder(folder.parent)
            folder.mkdir(mode=0o700, exist_ok=True)

    class _BenchView(CodeActV2View):
        """CodeActV2's view with concise class docs and no state or cell-state inventory.

        The namespace context stays; the duplicated state blocks are dropped.
        """

        async def view_blocks(self, owner: Any, call: Any) -> tuple[Block, ...]:
            blocks = await super().view_blocks(owner, call)
            return tuple(
                _concise_interface(owner) if block.key == "self" else block
                for block in blocks
                if block.key not in {"state", "python_cell_state"}
            )

    class _AttachmentsPrefill(InspectInputsPrefill):
        """Input inspection that also shows the media a task brings in ``supplied_context``.

        A Gym task's images arrive as a list in ``supplied_context``. The cell prints the inputs
        as ``InspectInputsPrefill`` does, then shows each medium of that list, so the model sees
        the images with the task. Nothing else is searched, and a call without such media gets
        the same cell as before.
        """

        def get_code(self, call: Any, config: Any = None) -> str | None:
            code = super().get_code(call, config)
            supplied = call.kwargs.get("supplied_context")
            if not code or not isinstance(supplied, (list, tuple)):
                return code
            shows = [
                f"show(supplied_context[{index}])"
                for index, item in enumerate(supplied)
                if isinstance(item, Media)
            ]
            if not shows:
                return code
            lines = code.split("\n")
            after = next(
                (
                    i + 1
                    for i, line in enumerate(lines)
                    if line.startswith("pprint(supplied_context,")
                ),
                len(lines),
            )
            return "\n".join([*lines[:after], *shows, *lines[after:]])

    def _concise_interface(owner: Any) -> Block:
        return Block(
            key="self",
            content=doc(type(owner), concise=True),
            role=Role.SYSTEM,
            metadata=BlockMetadata(expr="doc(type(self), concise=True)", static=True),
        )


if TYPE_CHECKING:
    from nooa.unifiedllm import UnifiedLLM

_logger = logging.getLogger(__name__)

_OPTIONAL_TESTBED_ACTIVATE = (
    "if [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then "
    "[ -d /opt/harbor/cpython312/bin ] && export PATH=/opt/harbor/cpython312/bin:$PATH; "
    "source /opt/miniconda3/etc/profile.d/conda.sh; "
    "conda env list | awk '{print $1}' | grep -qx testbed && conda activate testbed || true; "
    "fi"
)

_SOLVE_STRATEGY = CodeActV2(
    config=CodeActConfig(
        max_retries=10,
        cell_timeout=1800.0,
        loop_guard=LoopGuardConfig(),
        prefill=_AttachmentsPrefill(),
    )
)
_SOLVE_VIEW = _BenchView()
_SOLVE_CONTEXT = {
    # Method inputs remain live even if their prefill events are summarized.
    # Honor description's unbounded string spec while keeping other inputs bounded.
    "task": Context(
        expr="runtime.current_call.format_parameters_as_code(tc=runtime.truncation_config)",
        prefix=True,
    ),
}


@_hidden
def _problem_statement(task_input: dict) -> str:
    """Extract the task text from supported Harbor/benchmark field names."""
    for key in ("user_message", "problem_statement", "task_description"):
        value = task_input.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(
        "task_input must include a non-empty user_message, problem_statement, or task_description"
    )


class BenchAgent(
    Agent,
    llm=FakeLLMClient(),
    context={
        "context_usage": Context(expr="self._context_usage()"),
    },
):
    """You are an autonomous software engineering agent.

    Understand the task and inspect relevant inputs before acting. Preserve unrelated
    work. Define how success will be verified; for code changes, reproduce the failure
    or add a failing test first. Make the smallest sufficient change. Never claim a
    task is complete without verifying that it meets the requested requirements:
    run the relevant checks and inspect their results. If verification is blocked,
    report the blocker rather than claiming completion. Finish with ``TaskResult``.
    """

    shell: ShellTools
    methodwriting: MethodWriting

    def __init__(
        self,
        llm: UnifiedLLM | None = None,
        *,
        summarization: SummarizationConfig | None = None,
        working_dir: str | None = None,
        delegation_depth: int = 0,
        max_delegation_depth: int = 4,
        sessions_dir: str | os.PathLike[str] | None = None,
        **kwargs: Any,
    ) -> None:
        # With sessions_dir the agent's event history is kept in a database file of its own in
        # that folder; without it the history lives in memory and ends with the process. An
        # agent this one delegates to gets a file of its own in the same folder.
        session_storage = None
        folder = None
        if sessions_dir is not None:
            if kwargs.get("storage") is not None:
                raise ValueError("give sessions_dir or storage, not both")
            from uuid import uuid4

            from nooa.storage import SQLiteStorageManager

            # Reconnects and delegated agents must not reinterpret a relative path after chdir.
            folder = Path(sessions_dir).resolve()
            _mkdir_recording_folder(folder)
            database = folder / f"{uuid4().hex}.db"
            # Reserve fresh inodes before opening storage: SQLite derives the rollback
            # journal mode bits from the database. The manager retains its .lock inode.
            database.touch(mode=0o600, exist_ok=False)
            database.with_suffix(".lock").touch(mode=0o600, exist_ok=False)
            # The rollback journal, as for Atom's session files: the folder may be copied out of
            # a sandbox, and one closed file then holds everything.
            session_storage = SQLiteStorageManager(
                database, must_exist=True, journal_mode="delete", check_same_thread=False
            )
            kwargs["storage"] = session_storage
        try:
            super().__init__(**({"llm": llm} if llm is not None else {}), **kwargs)
            self._sessions_dir = folder
            self._session_storage = session_storage
            cwd = working_dir or next(
                (d for d in ("/testbed", "/app") if os.path.isdir(d)), os.getcwd()
            )
            self._delegation_depth = delegation_depth
            self._max_delegation_depth = max_delegation_depth
            self._summarization = summarization or SummarizationConfig()
            self._install_python_tools(cwd)
            self.methodwriting = MethodWriting()
            self.methodwriting.attach(self)
            self.context_manager["python_cell_tools"] = Context(
                doc(ShellTools, MethodWriting), prefix=True
            )
            self.context_manager["working_directory"] = Context(
                expr="self._working_directory_context()"
            )
            install_summarizer(self._summarization, self)
        except BaseException:
            if session_storage is not None:
                session_storage.close()
            raise

    @no_trace
    def _context_usage(self) -> str:
        """Context window usage, with the pointers to the history and context APIs.

        The first snapshot is taken before any model response, so no usage is measured yet.
        It says so and still carries the pointers; under the append policy that snapshot stays
        in the history, and an empty block there told the model nothing.
        """
        from nooa.context_blocks.models import ContextWindowStats

        stats = self.context_stats or ContextWindowStats(context_blocks_count=0, events_count=0)
        return stats.format()

    @no_trace
    def _working_directory_context(self) -> str:
        """Render the application's shell location as a bounded context label."""
        from html import escape

        path = str(self.shell.cwd).replace("\n", "\\n").replace("\r", "\\r")
        return "Working directory for self.shell: " + escape(path[:160], quote=False)

    def _install_python_tools(self, cwd: str) -> None:
        """Install the shell tools rooted at the working directory.

        Background jobs survive shell close: benchmark verifiers run after the
        agent exits and may check servers the agent started.
        """
        self.shell = ShellTools(
            cwd=cwd,
            init_command=_OPTIONAL_TESTBED_ACTIVATE,
            keep_background_on_close=True,
        )

    @_hidden
    async def close(self) -> None:
        """Compatibility alias for the standard async cleanup contract."""
        await self.aclose()

    @_hidden
    async def aclose(self) -> None:
        """Drain background summaries and close the shell, leaving the LLM to its owner."""
        if self.event_manager.in_close_callback:
            return  # Only the outer close may tear down resources used by later callbacks.
        try:
            await super().aclose()
        finally:
            try:
                await self.shell.close()
            finally:
                self._close_session_storage()

    @_hidden
    @no_trace
    def discard(self) -> None:
        """Release this agent's recording when the Gym worker cannot start its turn."""
        self._close_session_storage()

    @no_trace
    def _close_session_storage(self) -> None:
        """Close only the database opened by this agent, at most once."""
        storage, self._session_storage = self._session_storage, None
        if storage is not None:
            storage.close()

    async def _run_evaluation(self, task_input: dict) -> dict:
        """Entry point called by the Harbor runner."""
        description = _problem_statement(task_input)
        instructions = task_input.get("system_prompt") or task_input.get("instructions") or ""
        initial_obs = task_input.get("initial_observation") or ""

        self.context["instructions"] = instructions or None
        self.context["initial_observation"] = initial_obs or None

        cwd = task_input.get("working_dir")
        if cwd:
            if not os.path.isdir(cwd):
                raise ValueError(f"working_dir does not exist: {cwd!r}")
        else:
            cwd = next((d for d in ("/testbed", "/app") if os.path.isdir(d)), os.getcwd())
        old_shell = self.shell
        await old_shell.close()
        self._install_python_tools(cwd)

        try:
            result = await self._solve_task(description)
            if isinstance(result, TaskResult):
                output = {
                    "response": result.how_to_verify,
                    "success": bool(result.solution_description),
                    "result": result.model_dump(),
                }
                if result.value:
                    # The runner prefers "answer" over "response" for the answer file.
                    output["answer"] = result.value
                return output
            result_str = str(result) if result is not None else ""
            return {"response": result_str, "success": True, "result": result}
        except Exception as e:
            _logger.error("BenchAgent failed: %s", e)
            return {"response": "", "success": False, "error": str(e)}

    async def delegate(self, objective: str, supplied_context: Any = None) -> TaskResult:
        """Ask an isolated subagent to complete a bounded objective.

        The objective is used as the subagent's task text verbatim.
        ``supplied_context`` is passed as an ordinary method argument to the worker;
        NOOA's standard parameter formatting displays it to the model.

        Use delegation when isolated context helps exploration, diagnosis, review, or
        implementation. Recursive same-kind delegation is bounded by
        ``max_delegation_depth`` (default 4). Independent calls may run concurrently
        with ``asyncio.gather``. Inspect and integrate each result; you retain final
        verification ownership.
        """
        if self._delegation_depth >= self._max_delegation_depth:
            raise RuntimeError(f"maximum delegation depth ({self._max_delegation_depth}) reached")
        subagent = type(self)(
            llm=self.llm,
            working_dir=str(self.shell.cwd),
            delegation_depth=self._delegation_depth + 1,
            max_delegation_depth=self._max_delegation_depth,
            summarization=self._summarization,
            **({"sessions_dir": self._sessions_dir} if self._sessions_dir is not None else {}),
        )
        try:
            async with atif_scope(subagent, inherit_parent=True):
                return await subagent._solve_task(str(objective), supplied_context=supplied_context)
        finally:
            await subagent.close()

    @_hidden
    @strategy(
        _SOLVE_STRATEGY,
        context=_SOLVE_CONTEXT,
        context_view=_SOLVE_VIEW,
    )
    async def _solve_task(
        self,
        description: _TaskDescription,
        supplied_context: Any = None,
    ) -> TaskResult:
        """Solve the supplied task completely.

        Inspect before editing. Make the minimum sufficient change, preserve unrelated
        work, and run relevant tests. Then call ``return_result(TaskResult(...))``
        with the root cause and fix, concrete observed evidence, and how to verify
        the result. If the task asks for a specific output, put exactly that output
        in ``value`` and keep any explanation in the other fields.
        """
        ...


# A blocked subprocess/os.system: use self.shell (installed in _install_python_tools).
_hints.register_hint(_hints.RUN_COMMAND, _shell_tools.SHELL_RUN_HINT, owner=BenchAgent)
