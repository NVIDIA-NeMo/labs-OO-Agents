# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run any NOOA agent as a NeMo Gym policy harness, inside the task sandbox.

Gym supplies a rollout-prefixed Responses URL, headers and cookies; this module
runs the agent against it with NOOA's ``gym-responses`` adapter and returns the
exact wire evidence Gym needs: every request/response pair as sent, every tool
execution, the id of the terminal model response, and a stop reason. Nothing
here imports Gym: the boundary with Gym is the worker process
(``nooa_bench.gym_worker``) and its JSON payload and result.

The agent is reached by configuration, not by inheritance: Gym names a class
(``module:Class``), which is a harness in the sense of :mod:`nooa_bench.harness` or a
plain agent class that the default harness runs. :func:`run_gym_episode` builds it
through a factory that receives the episode's model client and the environment's
tools, awaits its turn and closes it. The tools arrive as Gym function schemas
(:func:`resource_tools`) and reach the harness as ``TaskTool`` objects in its
``TaskSetup``; a harness puts them on its agent its own way (a Skill of async
callables as ``self.task_tools`` for a CodeAct agent, function tools on
``agent.extra_tools`` for an agent that drives a tool-calling loop).

This module holds two of the classes a run can name: ``BenchAgentHarness`` (a harness
for ``BenchAgent``) and ``ShellAgent`` (a plain agent with one shell tool).
"""

from __future__ import annotations

import ast as _ast
import asyncio
import functools
import inspect
import json
import keyword
import logging
import os
import re
import shlex
import signal
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from pydantic import BaseModel

from nooa import Agent, Context, strategy
from nooa.agents.summarization import summary_fork_active
from nooa.context_blocks.events import ResultStatus, ToolCallEvent, ToolResult
from nooa.errors import (
    GenerationError,
    IterationLimitExceeded,
    LoopDetectedError,
    OutputTokensExhausted,
    ResultValidationLimitExceeded,
    RetryLimitExceeded,
    TextOnlyLimitExceeded,
)
from nooa.events import BeforeTurn, Task
from nooa.llm import (
    LLM,
    LLMRequest,
    LLMResponse,
    OutputLimit,
    RetrySettings,
    ToolCall,
    load_llm,
)
from nooa.runtime.hooks import call_after_hook, call_before_hook, hooks_scope
from nooa.setup_log import setup_event
from nooa.skill import TextSkill
from nooa.strategies.base import GenerationStrategy, RuntimeServices
from nooa.strategies.current_call import CurrentCall
from nooa.task_skills import (
    TaskSkillError,
    allocate_task_skills,
    load_task_skills,
    task_skill_records,
)
from nooa_bench.gym_adapter import ADAPTER_NAME as GYM_ADAPTER
from nooa_bench.gym_adapter import register_http_clients
from nooa_bench.harness import (
    HARNESS_PROTOCOL,
    TaskSetup,
    TaskTool,
    ToolBinder,
    bind_mcp_servers,
)
from nooa_bench.harness import bind_tools as bind_gym_tools
from nooa_bench.harness import tools_skill as gym_tools_skill

__all__ = [
    "GymEpisode",
    "ModelCallRecord",
    "OutputTokenLimitExceeded",
    "PolicyCallBudgetExceeded",
    "BenchAgentHarness",
    "ShellAgent",
    "TaskTool",
    "ToolBinder",
    "ToolLoopStrategy",
    "bind_gym_tools",
    "bind_mcp_servers",
    "bind_task_skills",
    "connect_mcp_servers",
    "is_stdio_mcp_grant",
    "load_task_media",
    "load_task_skills",
    "gym_tools_skill",
    "resource_tools",
    "run_gym_episode",
]


class PolicyCallBudgetExceeded(RuntimeError):
    """The rollout used its configured number of policy calls."""


class OutputTokenLimitExceeded(RuntimeError):
    """A policy response stopped at max_output_tokens; its tool calls were not executed."""


@dataclass(slots=True)
class ModelCallRecord:
    """One wire request/response pair, exactly as sent and received."""

    invocation_id: str
    request: dict[str, Any]
    response: dict[str, Any] | None = None
    status_code: int | None = None
    started_at: float = 0.0
    completed_at: float | None = None
    # "policy" for the agent's own calls; "compaction" for a summarizer's helper call, which
    # Gym reports as a context-compaction event and never counts as a policy turn.
    purpose: str = "policy"


@dataclass(slots=True)
class ToolCallRecord:
    invocation_id: str
    tool_call_id: str
    name: str
    arguments: dict[str, Any]
    output: Any
    started_at: float
    completed_at: float
    status: str  # completed | failed


@dataclass(slots=True)
class CompactionRecord:
    """One collapse of an agent's history into a summary, however it was started.

    Every compaction ends in ``EventManager.collapse``: a summarizer applying its helper
    call's summary, the agent calling ``self.events.collapse()`` from its own code, or a
    runtime policy such as the image limit.
    """

    invocation_id: str
    trigger: str  # automatic | agent
    summary: str | None  # None when the range was dropped without a summary text
    collapsed_tags: list[str]
    at: float
    # The served response id of the summarizer's helper call: the one that produced the summary,
    # or, for a failed attempt, the last one that answered.
    helper_response_id: str | None = None
    # That helper call's served ``usage`` object, when it reported one.
    helper_usage: dict[str, Any] | None = None
    # "applied" for a collapse; "failed" for a summary attempt that left history unchanged.
    outcome: str = "applied"
    # For a failed attempt: the SummaryFailed event's fields (reason, finish_reason, usage,
    # tool calls, retry, failure count, exception). None for an applied compaction.
    failure: dict[str, Any] | None = None
    # The runtime fallback that made an applied compaction (``Summary.reason``): "context_guard"
    # (archived before sending a request that would not fit the window) or "context_error" (archived
    # after the provider rejected the request as too long). None otherwise.
    reason: str | None = None


@dataclass(slots=True)
class GymEpisode:
    """What a Gym agent server needs to answer `/v1/responses` and `close`."""

    output_items: list[dict[str, Any]]
    conversation: list[dict[str, Any]]
    model_calls: list[ModelCallRecord]
    tool_calls: list[ToolCallRecord]
    return_value: Any
    stop_reason: str  # completed | policy_budget_exceeded | max_output_tokens_exceeded | max_iterations_exceeded | loop_detected | retry_limit_exceeded | text_only_limit_exceeded | result_validation_limit_exceeded | timeout_exceeded | error
    error: str | None = None
    # The served ``response.id`` of the root agent's last completed model call. Gym attributes
    # the rollout's main chain to it; sub-agent chains end elsewhere and never claim it.
    terminal_response_id: str | None = None
    resource_cookies: dict[str, str] = field(default_factory=dict)
    # Where the agent ran (interpreter path, version, host), filled in by the worker.
    runtime: dict[str, str] = field(default_factory=dict)
    compactions: list[CompactionRecord] = field(default_factory=list)

    def to_json(self, *, requests: bool = True) -> str:
        """The episode as JSON. ``requests=False`` leaves out each model call's request body.

        Every request repeats the conversation so far, so a result that keeps them all grows
        with the square of the rollout's length. Gym's model server holds the authoritative
        copy of each call; a reader that needs only outcomes can do without them here.
        """

        def default(value: Any) -> Any:
            if isinstance(value, BaseModel):
                return value.model_dump(mode="json")
            return str(value)

        source = self
        if not requests:
            # Dropped before the copy: `asdict` would otherwise copy every body, which is the
            # cost this option exists to avoid.
            source = replace(
                self, model_calls=[replace(call, request={}) for call in self.model_calls]
            )
        data = asdict(source)
        for record in data["compactions"]:
            # Older readers build CompactionRecord(**record) without a ``reason`` field:
            # write it only when set, so episodes without runtime fallbacks stay readable.
            if record.get("reason") is None:
                record.pop("reason", None)
        return json.dumps(data, default=default)

    @classmethod
    def from_json(cls, text: str) -> GymEpisode:
        data = json.loads(text)
        data["model_calls"] = [ModelCallRecord(**m) for m in data["model_calls"]]
        data["tool_calls"] = [ToolCallRecord(**t) for t in data["tool_calls"]]
        data["compactions"] = [CompactionRecord(**c) for c in data.get("compactions", [])]
        return cls(**data)


_current_invocation: ContextVar[str] = ContextVar("nooa_gym_invocation", default="root")
# True while a tool call or a model-authored code cell runs in this context.
_in_execution: ContextVar[bool] = ContextVar("nooa_gym_in_execution", default=False)


def _response_text(response: dict[str, Any] | None) -> str:
    """The text of a Responses reply's message items."""
    parts: list[str] = []
    for item in (response or {}).get("output") or []:
        if isinstance(item, dict) and item.get("type") == "message":
            parts += [
                str(c.get("text", "")) for c in item.get("content") or [] if isinstance(c, dict)
            ]
    return "".join(parts)


def _answer_strings(response: dict[str, Any] | None) -> list[str]:
    """Every text a reply could carry an answer in: its message text, and the strings in its tool calls.

    A model may answer a summary request through a tool call: a ``return_result`` call, or a code
    cell that returns a string literal. The arguments' own strings are listed, and for an
    argument that is Python source, its string literals. Nothing is run.
    """
    found = [_response_text(response)]

    def collect(value: Any) -> None:
        if isinstance(value, str):
            found.append(value)
            try:
                tree = _ast.parse(value)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                return
            found.extend(
                node.value
                for node in _ast.walk(tree)
                if isinstance(node, _ast.Constant) and isinstance(node.value, str)
            )
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    for item in (response or {}).get("output") or []:
        if not (isinstance(item, dict) and item.get("type") == "function_call"):
            continue
        try:
            collect(json.loads(item.get("arguments") or "null"))
        except (ValueError, RecursionError):
            continue
    return found


class _PolicySlot:
    """One admitted ``acall``: counts against the budget until a response under 400 lands."""

    __slots__ = ("answered",)

    def __init__(self) -> None:
        self.answered = False


_current_slot: ContextVar[_PolicySlot | None] = ContextVar("nooa_gym_policy_slot", default=None)


# Every media kind the Responses API takes in a message, and its MIME types; audio and
# video it does not take.
_MEDIA_TYPES = {"image": "image/*", "pdf": "application/pdf"}
_MEDIA_KINDS = frozenset(_MEDIA_TYPES)
# The keys a declared `reasoning` object may hold: `effort` is the gym-responses
# `reasoning_level`, the others go to its `reasoning` request field as they are.
_REASONING_KEYS = frozenset({"effort", "summary", "context", "mode"})

_SESSION_AFFINITY_HEADER = "x-session-affinity"


class _RecordingClient(LLM):
    """The Gym policy model: an ``LLM`` on the gym-responses adapter, with wire capture.

    The model is loaded with ``load_llm`` from a ``gym-responses`` entry (see
    ``nooa_bench.gym_adapter``) built from the arguments; this object is the ``LLM`` the agent
    is given, and sends every call through the loaded one after its own checks.

    One client serves the root agent and every child session of a rollout, so the policy
    call budget is one count across all of them. Per call (``acall``): the benchmark policy
    check, the budget (admitted calls still in flight count against it; a summarizer's
    compaction call neither spends nor is refused by it), and the refusal of a reply that was
    cut off at ``max_output_tokens`` while calling tools. Per HTTP request (httpx event hooks):
    the ``x-session-id`` header naming the invocation, the policy check of the body about to be
    dispatched, and the record of the request and its response exactly as sent and received.
    Retries are the ``LLM`` class's (``max_retries`` replaces its count of retries after a
    timeout, a lost connection or a server error; rate limits are still waited out); each
    attempt is one request and one record.

    The client has one prompt cache key, ``nooa-`` and 32 hex digits, made when it is built:
    one key per LLM object, so every request of the rollout (root agent and child sessions
    alike) carries it as ``prompt_cache_key``, and the adapter sends it as the
    ``x-session-affinity`` header too (a routing hint that keeps the rollout on the worker
    holding its prefix) unless Gym's own headers set that header.
    """

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str,
        max_policy_calls: int | None,
        records: list[ModelCallRecord],
        headers: Mapping[str, str] | None = None,
        cookies: Mapping[str, str] | None = None,
        timeout: float = 600.0,
        context_window: int | None = None,
        replay_reasoning: bool = False,
        media_inputs: tuple[str, ...] = (),
        sampling: Mapping[str, Any] | None = None,
        prompt_cache_options: Mapping[str, Any] | None = None,
        max_retries: int | None = None,
    ) -> None:
        unknown_media = sorted(set(media_inputs) - _MEDIA_KINDS)
        if unknown_media:
            raise ValueError(
                f"media_inputs {unknown_media} are not supported by the Responses API; "
                f"allowed: {sorted(_MEDIA_KINDS)}"
            )
        fields = _sampling_fields(sampling)
        reasoning = fields.pop("reasoning", None) or {}
        if not isinstance(reasoning, Mapping):
            raise ValueError(
                "sampling field reasoning must be an object, such as {'effort': 'high'}"
            )
        unknown = sorted(set(reasoning) - _REASONING_KEYS)
        if unknown:
            raise ValueError(
                f"unknown reasoning fields {unknown}; allowed: {sorted(_REASONING_KEYS)}"
            )
        reasoning = {key: value for key, value in reasoning.items() if value is not None}
        if (effort := reasoning.pop("effort", None)) is not None:
            fields["reasoning_level"] = effort
        if reasoning:
            fields["reasoning"] = reasoning
        # One prompt cache key for the client (one per rollout), sent by the adapter in the body
        # and in the x-session-affinity header; Gym's own headers win, including its
        # Authorization header if it sends one (else the adapter sends a placeholder).
        cache_key = f"nooa-{uuid4().hex}"
        # Media the policy takes reach it; everything else is replaced by a short note in the
        # request (the LLM class's history rule). Gym's request schema requires `detail` on
        # input_image, which the adapter always sets ("auto" unless the image names one).
        capabilities: dict[str, Any] = {
            "tools": True,
            "media_input": {
                _MEDIA_TYPES[kind]: {"inline": True, "url": True} for kind in media_inputs
            },
        }
        if context_window is not None:
            capabilities["context_window"] = context_window
        if "reasoning_level" in fields:
            capabilities["reasoning_levels"] = [fields["reasoning_level"]]
        # The adapter borrows these clients (registered under a name its settings carry);
        # this class owns and closes them.
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            cookies=dict(cookies or {}),
            event_hooks={"request": [self._on_request], "response": [self._on_response]},
        )
        self._http_sync = httpx.Client(timeout=httpx.Timeout(timeout))
        entry: dict[str, Any] = {
            "adapter": GYM_ADAPTER,
            "model": model_name,
            "base_url": base_url,
            "timeout": timeout,
            "default_headers": dict(headers or {}),
            "cache_key_header": _SESSION_AFFINITY_HEADER,
            "prompt_cache_key": cache_key,
            "replay_reasoning": replay_reasoning,
            "http_clients": register_http_clients(self),
            "capabilities": capabilities,
            **fields,
        }
        # Gym's model server validates requests strictly (no extra body keys) and fronts
        # vLLM, so OpenAI's explicit prompt-cache option would be a 400 there. Off unless
        # the harness asks for it explicitly.
        if prompt_cache_options is not None:
            entry["prompt_cache_options"] = dict(prompt_cache_options)
        self._llm = load_llm(
            "gym-policy",
            config={"gym-policy": entry},
            retry=None if max_retries is None else RetrySettings(max_retries=max_retries),
        )
        # This object is the LLM the agent is given: it sends every call through the loaded
        # one, after the checks below (budget, policy, cut-off tool calls).
        super().__init__(
            self._llm._adapter,
            model=self._llm.model,
            endpoint=base_url,
            reasoning_level=self._llm.reasoning_level,
        )
        self._max_policy_calls = max_policy_calls
        self._records = records
        self._pending: dict[int, ModelCallRecord] = {}
        # Admitted calls still waiting for a successful response. Root and child sessions
        # share this client and call it concurrently, so admission must count them.
        self._slots: set[_PolicySlot] = set()
        self._slot_of: dict[int, _PolicySlot] = {}
        self._episode_policy_guard: Any = None
        self._required_episode_policy: Any = None
        # Called after every completed model call, so the episode runner can checkpoint.
        self._after_call: Callable[[], None] | None = None

    @property
    def http_client(self) -> httpx.AsyncClient:
        """The recording HTTP client the adapter borrows."""
        return self._http

    @property
    def sync_http_client(self) -> httpx.Client:
        """The blocking HTTP client the adapter borrows (``call`` is refused, so it stays idle)."""
        return self._http_sync

    def bind_episode_policy(self, guard: Any) -> None:
        if self._required_episode_policy is not None:
            raise RuntimeError("episode policy was already bound")
        self._episode_policy_guard = self._required_episode_policy = guard
        guard.bind_client(self)

    def _check_episode_policy(self, output_model: Any = None) -> None:
        guard = self._required_episode_policy
        if guard is not None:
            if self._episode_policy_guard is not guard:
                guard.refuse("client_policy_guard_missing")
            guard.check_model(_current_invocation.get(), output_model)

    async def _on_request(self, request: httpx.Request) -> None:
        # Gym attributes a model call to an invocation through this header.
        request.headers["x-session-id"] = _current_invocation.get()
        try:
            body = json.loads(request.content or b"{}")
        except ValueError:
            body = {"_raw": request.content.decode(errors="replace")}
        guard = self._required_episode_policy
        if guard is not None:
            if self._episode_policy_guard is not guard:
                guard.refuse("client_policy_guard_missing")
            guard.check_dispatch(_current_invocation.get(), body)
        record = ModelCallRecord(
            invocation_id=_current_invocation.get(),
            request=body,
            started_at=time.time(),
            purpose="compaction" if summary_fork_active() else "policy",
        )
        self._pending[id(request)] = record
        self._records.append(record)
        slot = _current_slot.get()
        if slot is not None:
            self._slot_of[id(request)] = slot

    async def _on_response(self, response: httpx.Response) -> None:
        record = self._pending.pop(id(response.request), None)
        slot = self._slot_of.pop(id(response.request), None)
        if record is None:
            return
        await response.aread()
        record.status_code = response.status_code
        if slot is not None and response.status_code < 400:
            slot.answered = True  # counted by its record from here on
        record.completed_at = time.time()
        try:
            record.response = response.json()
        except ValueError:
            record.response = {"_raw": response.text}
        if self._after_call is not None:
            try:
                self._after_call()
            except Exception:  # a checkpoint that cannot be written must not fail the model call
                logger.warning("The episode checkpoint could not be written", exc_info=True)

    async def acall(self, request: LLMRequest) -> LLMResponse:
        # Before the budget check, serialization and inference.
        self._check_episode_policy(request.output_type)
        if summary_fork_active():
            # A compaction (summary) call is not a policy turn: it neither spends the budget
            # nor is refused by it. It is recorded with purpose "compaction" and sent with the
            # same declared request settings as every other call of this client.
            return await self._llm.acall(request)
        # Admit synchronously, before the first await: a concurrent root or child call
        # must see this one, which gets its status only when its response arrives.
        used = sum(
            1
            for r in self._records
            if r.purpose == "policy" and r.status_code is not None and r.status_code < 400
        )
        used += sum(1 for slot in self._slots if not slot.answered)
        if self._max_policy_calls is not None and used >= self._max_policy_calls:
            raise PolicyCallBudgetExceeded(
                f"policy call budget of {self._max_policy_calls} exhausted"
            )
        slot = _PolicySlot()
        self._slots.add(slot)
        token = _current_slot.set(slot)
        try:
            response = await self._llm.acall(request)
        except OutputLimit as cut:
            partial = cut.partial.output.parts if cut.partial is not None else ()
            if any(isinstance(part, ToolCall) for part in partial):
                # Never execute a tool call that was cut off mid-generation.
                raise OutputTokenLimitExceeded(
                    "policy response exhausted max_output_tokens before completion"
                ) from cut
            raise
        finally:
            _current_slot.reset(token)
            self._slots.discard(slot)
        return response

    def call(self, request: LLMRequest) -> LLMResponse:
        # A blocking call would pass the httpx hooks above: no record, header or budget.
        raise RuntimeError("the Gym policy model is called with acall only")

    def cookies(self) -> dict[str, str]:
        """The model server's session cookies, as set so far."""
        return {c.name: c.value for c in self._http.cookies.jar}

    async def aclose(self) -> None:
        await self._http.aclose()
        self._http_sync.close()


_SCHEMA_TYPES = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def resource_tools(
    schemas: list[dict[str, Any]],
    *,
    base_url: str,
    headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    timeout: float = 300.0,
    failures: list[str] | None = None,
) -> list[TaskTool]:
    """Gym Resources tools (OpenAI function schemas, POST ``<base_url>/<name>``) as NOOA tools.

    Server failures (5xx) and failures to reach the server raise; other HTTP errors and invalid
    arguments are returned to the model as tool output. ``cookies`` is updated in
    place with the Resources server's session cookies.

    A raise ends a tool-calling agent's run. An agent that calls the tool from its own code (Atom)
    sees it as an exception in that code and may carry on, so each such failure is also added to
    ``failures``, as ``"<tool>: <what failed>"``. The caller decides what a run with one means:
    the Resources server did not do what the task needed, whatever the agent did next.
    """
    from jsonschema import Draft202012Validator, ValidationError
    from pydantic import Field, create_model

    cookie_jar = cookies if cookies is not None else {}
    tools: list[TaskTool] = []
    for schema_item in schemas:
        if schema_item.get("type") != "function":
            raise ValueError(
                f"resource tools support function tools only, got {schema_item.get('type')!r}"
            )
        name = schema_item["name"]
        schema = schema_item.get("parameters") or {"type": "object", "properties": {}}
        validator = Draft202012Validator(schema)
        required = set(schema.get("required", []))
        fields = {
            key: (
                _SCHEMA_TYPES.get(prop.get("type"), Any),
                Field(
                    ... if key in required else prop.get("default"),
                    description=prop.get("description"),
                ),
            )
            for key, prop in (schema.get("properties") or {}).items()
        }
        model = create_model(f"{name}_arguments", **fields)

        async def call(
            __name: str = name, __validator: Draft202012Validator = validator, **arguments: Any
        ) -> Any:
            try:
                __validator.validate(arguments)
            except ValidationError as error:
                return {"error": f"Invalid arguments for {__name}: {error.message}"}
            try:
                async with httpx.AsyncClient(timeout=timeout, cookies=cookie_jar) as http:
                    response = await http.post(
                        f"{base_url.rstrip('/')}/{__name}", json=arguments, headers=headers or {}
                    )
            except httpx.TransportError as error:
                if failures is not None:
                    failures.append(f"{__name}: {type(error).__name__}")
                raise
            cookie_jar.update({c.name: c.value for c in http.cookies.jar})
            if response.status_code >= 500:
                if failures is not None:
                    failures.append(f"{__name}: HTTP {response.status_code}")
                response.raise_for_status()
            try:
                return response.json()
            except ValueError:
                return response.text

        tools.append(
            TaskTool(
                name=name,
                description=schema_item.get("description") or name,
                callable=call,
                parameters_model=model,
            )
        )
    return tools


def _checkpointed(tool: TaskTool, checkpoint: Callable[[], None]) -> TaskTool:
    """``tool``, taking a checkpoint when a call to it ends, whether it returned or raised."""
    inner = tool.callable

    @functools.wraps(inner)
    async def call(*args: Any, **arguments: Any) -> Any:
        try:
            result = inner(*args, **arguments)
            return await result if inspect.isawaitable(result) else result
        finally:
            try:
                checkpoint()
            except Exception:  # a checkpoint that cannot be written must not fail the tool call
                logger.warning("The episode checkpoint could not be written", exc_info=True)

    return replace(tool, callable=call)


logger = logging.getLogger(__name__)


def bind_task_skills(agent: Any, skills: Mapping[str, TextSkill]) -> None:
    """Bind and advertise skills with the supplied names, without replacing agent attributes."""
    for attr, skill in skills.items():
        try:
            if hasattr(agent, attr):
                raise ValueError("the agent already defines it")
            setattr(agent, attr, skill)
            skill.attach(agent)
            if getattr(agent, attr) is not skill:
                raise ValueError("attribute does not hold the skill")
        except Exception as error:
            raise TaskSkillError(
                f"cannot bind task skill {skill._source_folder} as self.{attr}: {error}"
            ) from error
    agent.context_manager["task_skills"] = _task_skills_block(skills)


def _task_skills_block(skills: Mapping[str, TextSkill]) -> Context:
    lines = [f"- self.{attr}: {skill.description}" for attr, skill in skills.items()]
    return Context(
        "Skills this task brings. Before you use one, read its instructions with "
        "print(doc(self.<name>)); its files are in self.<name>.files.\n" + "\n".join(lines),
        prefix=True,
    )


class BenchAgentHarness:
    """NOOA's ``BenchAgent`` for a Gym rollout: ``agent: nooa_bench.gym:BenchAgentHarness``.

    ``BenchAgent``'s own entry point for a benchmark runner catches every error into a result
    dictionary. This harness calls the same generation method directly, so Gym sees a model
    failure, a spent budget or a cancellation as what it is, and the structured ``TaskResult``
    comes back as the return value. Its ``value`` field, the exact output the task asked for,
    is what a harness should hand to a verifier that grades the final text.

    Shells the agent started are closed when the task ends, except for services it left
    running on purpose, which stay up for the verifier.

    A task's images (``attachments``) are passed to the agent as its ``supplied_context``
    argument; its first cell shows them with the task.

    The task's skills folder (``setup.skills_dir``, see :func:`load_task_skills`) is loaded and
    each skill is put on the agent and named in its context. The task's tools are bound as
    ``self.task_tools`` and each granted MCP server as ``self.<server>``, on the agent that
    runs the model's code. A tool or a server keeps its name; a skill of the same name moves
    aside (``skill_<name>``), so both stay usable.

    The folder for session records (``setup.sessions_dir``) is given to the agent: the event
    history of the agent, and of each agent it delegates to, is kept there as one database
    file each. A host that wants them after the run names a folder it copies out.
    """

    harness_protocol = HARNESS_PROTOCOL

    def __init__(self, llm: Any, setup: TaskSetup, **bench_agent_kwargs: Any) -> None:
        from nooa_bench.bench_agent import BenchAgent

        # Read before the agent exists: a task whose skills cannot be loaded starts nothing.
        task_skills = load_task_skills(setup.skills_dir) if setup.skills_dir is not None else {}
        self.setup = setup
        self._closed = False
        # Set when releasing the shells failed after a turn that had itself failed or been
        # stopped; the host records it with the episode (``runtime["cleanup_unconfirmed"]``).
        self.cleanup_failure: str | None = None
        self._loaded_task_skills = task_skills
        self._task_skills: dict[str, Any] = {}
        self._prepared = False
        self.agent = BenchAgent(
            llm=llm,
            working_dir=setup.workdir,
            sessions_dir=setup.sessions_dir,
            **bench_agent_kwargs,
        )
        setup_event("workspace", "working_dir", "given", detail=setup.workdir)
        if setup.sessions_dir is not None:
            setup_event("task", "sessions_dir", "given", detail=setup.sessions_dir)

    def _prepare(self) -> None:
        """Bind what the task brings, once, when the turn starts.

        Not in the constructor: a binding can be refused, and only a harness that exists can
        be closed by the host.
        """
        if self._prepared:
            return
        self._prepared = True
        setup = self.setup
        tools = setup.tools_skill()
        if tools is not None and hasattr(self.agent, "task_tools"):
            raise ValueError(
                "cannot bind the task's tools as self.task_tools: BenchAgent already defines it"
            )
        # Every name a grant will take is known now, so each skill gets its final name at once.
        granted = {name.replace("-", "_") for name in setup.mcp_servers}
        if tools is not None:
            granted.add("task_tools")
        self._task_skills = allocate_task_skills(
            self._loaded_task_skills.values(), {*dir(self.agent), *granted}
        )
        if self._task_skills:
            bind_task_skills(self.agent, self._task_skills)
            setup.report_skill_bindings(task_skill_records(self._task_skills))
        if tools is not None:
            self.agent.task_tools = tools
            tools.attach(self.agent)
            setup.report_used(
                "tool",
                "task_tools",
                detail=f"{len(setup.tools)} tool(s): " + ", ".join(t.name for t in setup.tools),
            )
        for name, unused in (
            ("metadata", setup.metadata),
            # BenchAgent's shell has its own timeouts, which the model sets for each command.
            ("command_timeout_seconds", setup.command_timeout_seconds),
        ):
            if unused:
                setup_event(
                    "task",
                    name,
                    "skipped",
                    detail="BenchAgent does not use it",
                    level=logging.WARNING,
                )

    async def solve(self, task: str, attachments: list[Any] | None = None) -> Any:
        from nooa.tools.shell_lifecycle import preserve_background_services

        self._prepare()
        # Connected here, inside the running task: a stop that lands during a slow discovery
        # still leaves a result. The host closes the servers it connected.
        servers = await self.setup.connect_mcp_servers()
        if servers:
            bind_mcp_servers(self.agent, servers)
            for name in servers:
                self.setup.report_used("mcp_server", name, detail=f"self.{name}")
        async with preserve_background_services() as shells:
            # The release is inside the scope above, so that services the agent left running
            # on purpose stay up. close() then finds nothing left to do.
            try:
                shells.adopt(self.agent.shell.session)
                # A skill's shell is the agent's too: a service started from it stays up for
                # the verifier like one started from the agent's own shell.
                for skill in self._task_skills.values():
                    shells.adopt(skill.shell.session)
                if attachments:
                    result = await self.agent._solve_task(task, supplied_context=list(attachments))
                else:
                    # No images: the same call, and the same first request, as before.
                    result = await self.agent._solve_task(task)
            except BaseException:
                self._closed = True
                try:
                    await self._release()
                except Exception as release_error:
                    # The turn's own failure (or its cancellation) is what the host must see;
                    # the failed release is logged beside it and kept for the episode.
                    logger.warning("closing BenchAgent after a failed turn failed", exc_info=True)
                    self.cleanup_failure = f"{type(release_error).__name__}: {release_error}"
                raise
            self._closed = True
            await self._release()
            return result

    async def _release(self) -> None:
        """Close the agent's shell and the shell of each of the task's skills."""
        try:
            await self.agent.aclose()
        finally:
            # Each of the task's skills has a shell of its own in its folder. Every one
            # is closed, also when closing another failed; the first failure is raised.
            failures: list[BaseException] = []
            # Before the turn starts the skills are loaded and not yet bound.
            skills = self._task_skills or self._loaded_task_skills
            for skill in skills.values():
                try:
                    closing = skill.detach()
                    if inspect.isawaitable(closing):
                        await closing
                except Exception as error:
                    failures.append(error)
            if failures:
                raise failures[0]

    async def close(self) -> None:
        """Close what ``solve`` did not: the shells of a harness whose turn never ran."""
        if self._closed:
            return
        self._closed = True
        await self._release()


# A safety bound on one file a task brings in, not a limit on text a model reads. The same bound
# as an Atom session puts on a medium sent with a message.
MAX_TASK_MEDIA_BYTES = 20_000_000


def load_task_media(entries: Iterable[Mapping[str, Any]] | None) -> list[Any]:
    """The media a task brings with it, as NOOA media objects, in order.

    ``entries`` are the payload's ``task_media``: ``{"path": ..., "media_type": ...}`` for each
    file the harness placed where this process can read it. Only images are taken; any other
    kind is refused, never dropped, because a task without one of its inputs is a different task.
    A file over ``MAX_TASK_MEDIA_BYTES`` is refused before it is read.
    """
    from nooa.media import Image

    media: list[Any] = []
    for index, entry in enumerate(entries or (), start=1):
        kind = str(entry.get("media_type") or "")
        if not kind.startswith("image/"):
            raise ValueError(
                f"task media {index} is {kind or 'of unknown type'}; only images are supported"
            )
        # Checked before the file is read, so the read is bounded: it runs in a thread that
        # cannot be stopped once started.
        size = Path(entry["path"]).stat().st_size
        # snapshot: allow reject oversized task media; nothing is shown
        if size > MAX_TASK_MEDIA_BYTES:
            raise ValueError(
                f"task media {index} is {size} bytes; at most {MAX_TASK_MEDIA_BYTES} are accepted"
            )
        media.append(Image.from_file(entry["path"]))
    return media


_SAMPLING_FIELDS = frozenset({"temperature", "top_p", "max_output_tokens", "reasoning"})


def _sampling_fields(sampling: Mapping[str, Any] | None) -> dict[str, Any]:
    """The declared request fields for every policy call; an unknown field is refused, not sent."""
    fields = dict(sampling or {})
    unknown = sorted(set(fields) - _SAMPLING_FIELDS)
    if unknown:
        raise ValueError(f"unknown sampling fields {unknown}; allowed: {sorted(_SAMPLING_FIELDS)}")
    return {key: value for key, value in fields.items() if value is not None}


_MCP_SERVER_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


def is_stdio_mcp_grant(grant: Any) -> bool:
    """Whether a granted MCP server is one the process starts itself (``command``), not a URL."""
    return isinstance(grant, Mapping) and grant.get("command") is not None


def _stdio_grant(
    name: str, grant: Mapping[str, Any]
) -> tuple[str, list[str], dict[str, str] | None] | None:
    """The command, arguments and extra environment of a stdio grant; ``None`` for a URL grant.

    Messages name the server and the key, never a value: arguments and environment may hold
    credentials.
    """
    if not is_stdio_mcp_grant(grant):
        return None
    if grant.get("url") is not None:
        raise ValueError(f"MCP server {name!r}: give 'url' or 'command', not both")
    if grant.get("transport", "stdio") != "stdio":
        raise ValueError(f"MCP server {name!r}: a 'command' server has transport 'stdio'")
    command = grant["command"]
    if not isinstance(command, str) or not command.strip():
        raise ValueError(f"MCP server {name!r}: 'command' must be a non-empty string")
    arguments = grant.get("args") or []
    if not isinstance(arguments, list) or not all(isinstance(item, str) for item in arguments):
        raise ValueError(f"MCP server {name!r}: 'args' must be a list of strings")
    environment = grant.get("env")
    if environment is not None and not (
        isinstance(environment, Mapping)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in environment.items())
    ):
        raise ValueError(f"MCP server {name!r}: 'env' must map strings to strings")
    return command, list(arguments), dict(environment) if environment else None


async def connect_mcp_servers(
    grants: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Connect the MCP servers Gym grants a rollout; return attribute name -> NOOA MCP tool.

    ``grants`` maps a server's name to ``{"url": ..., "transport": ..., "headers": ...,
    "required": ...}``, or, for a server this process starts and talks to over its standard
    streams, to ``{"command": ..., "args": [...], "env": {...}, "required": ...}``. A stdio
    server runs with this process's files and environment, so the caller grants one only where
    this process is the place the task may act in (the worker in the task sandbox does; see
    ``run_payload``). A server is known to the agent by its own name (``-`` becomes ``_``),
    never by a name NOOA invents: a task's instructions refer to its servers by name. Two
    servers that would share an attribute are refused. A required server that does not
    connect raises; an optional one is left out with a warning.

    This is how the Gym worker connects grants for a harness that asks it to
    (``TaskSetup.connect_mcp_servers``). A harness whose agent connects servers its own way
    (Atom's) takes the grants from its set-up instead and never calls this.

    Each tool keeps one session open from its first call. The caller closes the tools when the
    episode ends (``nooa.mcp.close_tool`` or ``release_tool``); when this function raises, it
    has released the ones it had connected.
    """
    from nooa.mcp import MCPManager, release_tool

    connected: dict[str, Any] = {}
    owners: dict[str, str] = {}
    # Check every grant before connecting any: a grant refused here must not leave an earlier
    # server connected with nobody to release it.
    plan: list[
        tuple[str, str, Mapping[str, Any], tuple[str, list[str], dict[str, str] | None] | None]
    ] = []
    for name, grant in grants.items():
        if not isinstance(name, str) or not _MCP_SERVER_NAME.fullmatch(name):
            raise ValueError(f"invalid MCP server name {name!r}: use letters, digits, '_' or '-'")
        attr = name.replace("-", "_")
        if keyword.iskeyword(attr):
            raise ValueError(f"invalid MCP server name {name!r}: it is a Python keyword")
        if "__" in attr:
            # `mcp__<server>__<tool>` must read one way only.
            raise ValueError(f"invalid MCP server name {name!r}: it must not contain '__'")
        if attr in owners:
            raise ValueError(f"MCP servers {owners[attr]!r} and {name!r} would both be self.{attr}")
        owners[attr] = name
        stdio = _stdio_grant(name, grant)
        url = grant.get("url")
        if stdio is None and (
            not isinstance(url, str) or not url.startswith(("http://", "https://"))
        ):
            raise ValueError(f"MCP server {name!r}: 'url' must be an http(s) URL")
        plan.append((name, attr, grant, stdio))
    for name, attr, grant, stdio in plan:
        try:
            if stdio is not None:
                command, arguments, environment = stdio
                server = await MCPManager.create_stdio_server(
                    name, command, args=arguments, env=environment
                )
            else:
                server = await MCPManager.create_url_server(
                    name,
                    grant["url"],
                    headers=dict(grant.get("headers") or {}),
                    transport=grant.get("transport", "streamable-http"),
                    # A grant is used with the identity Gym supplied and no other. With the
                    # OAuth cache, NOOA's MCP tool answers a 401 by looking for a token in this
                    # process's cache and retrying with it; for a grant that would be a call
                    # under a different principal. Without it the tool reports the 401.
                    use_oauth_cache=False,
                )
            connected[attr] = server
        except asyncio.CancelledError:
            # A stop while a server connects: the caller never receives the earlier ones.
            for earlier in connected.values():
                release_tool(earlier)
            raise
        except Exception as error:
            # The message may quote the URL or a header: name the server and the error type only.
            reason = type(error).__name__
            if grant.get("required", True):
                for earlier in connected.values():
                    release_tool(earlier)  # nobody else will: the caller gets no tools
                raise RuntimeError(
                    f"required MCP server {name!r} granted to this rollout did not connect: {reason}"
                ) from None
            logger.warning(
                "Optional MCP server %r granted to this rollout did not connect: %s; continuing",
                name,
                reason,
            )
    return connected


class ToolLoopStrategy(GenerationStrategy):
    """Expose named agent methods as function tools and loop until the model answers in text.

    Minimal on purpose: each tool call is executed and recorded as a
    ``ToolCallEvent`` so the next turn's history carries the result. Tool
    execution fires the standard ``before/after_tool_execution`` hooks.
    """

    def __init__(self, tool_methods: tuple[str, ...], *, max_iterations: int = 50) -> None:
        self.tool_methods = tool_methods
        self.max_iterations = max_iterations

    def _tools(self, agent: Any) -> dict[str, TaskTool]:
        tools: dict[str, TaskTool] = {}
        for name in self.tool_methods:
            method = getattr(agent, name)
            tools[name] = TaskTool(
                name=name, description=(method.__doc__ or name).strip(), callable=method
            )
        for tool in getattr(agent, "extra_tools", None) or ():
            tools[tool.name] = tool
        return tools

    async def execute(self, runtime: RuntimeServices, call: CurrentCall) -> Any:
        by_name = self._tools(runtime.agent)
        tools = [tool.llm_tool() for tool in by_name.values()]
        generation_id = runtime.get_generation_id() or ""
        parent_generation_id = runtime.get_parent_generation_id()
        # The model has to be told what to do: the method's instructions and its arguments, whole.
        # A task text cut short would be a different task. Media arguments (the task's images) are
        # attached to this first message, where the model sees them at once.
        from nooa.media import Media
        from nooa.runtime.media_capture import media_to_content_block

        lines: list[str] = []
        blocks: list[dict[str, Any]] = []
        for name, value in call.bound_parameters().items():
            items = value if isinstance(value, (list, tuple)) else [value]
            media = [item for item in items if isinstance(item, Media)]
            if media:
                blocks.extend(media_to_content_block(item) for item in media)
                lines.append(f"{name}:\n{len(media)} attached to this message")
            elif name == "attachments" and not value:
                continue  # nothing attached: say nothing, as before there was such a parameter
            else:
                lines.append(f"{name}:\n{value if isinstance(value, str) else repr(value)}")
        arguments = "\n\n".join(lines)
        runtime.event_manager.add(
            Task(
                prompt=f"# Your task\n{call.docstring}\n\n## Input parameters\n{arguments}",
                images=blocks,
            )
        )
        for turn_number in range(1, self.max_iterations + 1):
            # Every turn announces itself, as CodeAct and Predict do: summarizers and other
            # event-management policies apply their pending work at this boundary.
            runtime.event_manager.add(
                BeforeTurn(
                    method_name=call.method_name,
                    strategy=self.name,
                    generation_id=generation_id,
                    parent_generation_id=parent_generation_id,
                    turn_number=turn_number,
                ),
                record=False,
            )
            response, _event_id = await runtime.generate(tools=tools)
            if not response.tool_calls:
                return response.content
            for tool_call in response.tool_calls:
                try:
                    arguments = json.loads(tool_call.arguments or "{}")
                except ValueError:
                    arguments = {}
                execution_id = str(uuid4())
                context = call_before_hook(
                    "before_tool_execution",
                    agent=runtime.agent,
                    tool_name=tool_call.name,
                    arguments=arguments,
                    execution_id=execution_id,
                    tool_call_id=tool_call.id,
                    generation_id=runtime.get_generation_id(),
                )
                result: Any = None
                exception: BaseException | None = None
                try:
                    tool = by_name.get(tool_call.name)
                    if tool is None:
                        raise ValueError(f"unknown tool {tool_call.name!r}")
                    result = tool.callable(**arguments)
                    if asyncio.iscoroutine(result):
                        result = await result
                except Exception as error:  # the model sees tool errors as results
                    exception = error
                    result = str(error) or type(error).__name__
                finally:
                    call_after_hook(
                        "after_tool_execution",
                        context,
                        agent=runtime.agent,
                        tool_name=tool_call.name,
                        arguments=arguments,
                        result=result,
                        exception=exception,
                        execution_id=execution_id,
                        tool_call_id=tool_call.id,
                    )
                content = result if isinstance(result, str) else json.dumps(result, default=str)
                runtime.event_manager.add(
                    ToolCallEvent(
                        tool_call_id=tool_call.id,
                        name=tool_call.name,
                        arguments=arguments,
                        llm_response_id=str(response.id),
                        result=ToolResult(
                            tool_call_id=tool_call.id,
                            content=content,
                            result_status=ResultStatus.ERROR
                            if exception
                            else ResultStatus.COMPLETE,
                        ),
                    )
                )
        raise IterationLimitExceeded(f"tool loop exceeded {self.max_iterations} iterations")


def _response_id(call: ModelCallRecord | None) -> str | None:
    """Return a model call's served response id, if it has one."""
    response_id = (call.response or {}).get("id") if call is not None else None
    return str(response_id) if response_id else None


def _response_usage(call: ModelCallRecord | None) -> dict[str, Any] | None:
    """Return a model call's served ``usage`` object, if it reported one."""
    usage = (call.response or {}).get("usage") if call is not None else None
    return dict(usage) if isinstance(usage, dict) else None


class _ToolHooks:
    """Record tool executions, including delegated children, through NOOA's hooks."""

    def __init__(
        self,
        records: list[ToolCallRecord],
        *,
        compactions: list[CompactionRecord] | None = None,
        model_calls: list[ModelCallRecord] | None = None,
    ) -> None:
        self.records = records
        self.compactions = compactions if compactions is not None else []
        self._model_calls = model_calls if model_calls is not None else []
        self._open: dict[str, tuple[ToolCallRecord, str]] = {}
        # The agent of every agent call, by the call's invocation id. The agents are kept so that
        # the identity of one cannot pass to another while the episode runs.
        self._agent_of: dict[str, Any] = {}
        self._watched: dict[int, Callable[[], None]] = {}
        self._execution_tokens: dict[int, Any] = {}
        # Index in self._model_calls past which the next compaction attempt's calls begin,
        # per invocation, so unlinked calls from an earlier attempt (e.g. a refused first try
        # before a retry) never attach to a later attempt that failed before receiving a reply.
        self._compaction_floor: dict[str, int] = {}
        # The calling invocation of every nested agent call: a summary's model call runs under
        # the summarizer's own call (e.g. ``summarize``), while the Summary / SummaryFailed event
        # is recorded under the caller's invocation.
        self._parent_of: dict[str, str] = {}

    def before_agent_call(
        self, *, call_id: str, agent: Any = None, parent_call_id: str | None = None, **_: Any
    ) -> Any:
        self._watch(agent)
        if agent is not None:
            self._agent_of[call_id] = agent
        if parent_call_id:
            self._parent_of[call_id] = parent_call_id
        return _current_invocation.set(call_id)

    def _runs_under(self, invocation_id: str, ancestor: str) -> bool:
        """Whether ``invocation_id`` is ``ancestor`` or one of its nested agent calls."""
        seen: set[str] = set()
        current: str | None = invocation_id
        while current is not None and current not in seen:
            if current == ancestor:
                return True
            seen.add(current)
            current = self._parent_of.get(current)
        return False

    def root_invocations(self) -> frozenset[str]:
        """The invocation ids of the root agent: the agent that made the first model call.

        An agent call has an id of its own, so a root that takes several turns (Atom ends a turn
        waiting and is called again) runs under several ids. They are one agent.
        """
        if not self._model_calls:
            return frozenset()
        first = self._model_calls[0].invocation_id
        root = self._agent_of.get(first)
        if root is None:
            return frozenset({first})
        return frozenset(i for i, agent in self._agent_of.items() if agent is root) | {first}

    def _watch(self, agent: Any) -> None:
        """Record every collapse on this agent's history, once per event manager."""
        manager = getattr(agent, "event_manager", None)
        subscribe = getattr(manager, "on", None)
        if not callable(subscribe) or id(manager) in self._watched:
            return
        unsubscribe_summary = subscribe("Summary", self._on_summary)
        unsubscribe_failure = subscribe("SummaryFailed", self._on_summary_failed)

        def unsubscribe() -> None:
            unsubscribe_summary()
            unsubscribe_failure()

        self._watched[id(manager)] = unsubscribe

    def _on_summary_failed(self, failure: Any) -> None:
        """Record a failed summary attempt: history stayed as it was."""
        fields = failure.model_dump(
            mode="json",
            exclude={
                "id",
                "tag",
                "timestamp",
                "status",
                "metadata",
                "call_id",
                "event_type",
                "start_tag",
                "end_tag",
            },
        )
        start, end = getattr(failure, "start_tag", ""), getattr(failure, "end_tag", "")
        invocation_id = _current_invocation.get()
        # The attempt's last answered helper call (a "stale" failure follows an applied-ready one).
        matched = self._helper_call(invocation_id, lambda _call: True)
        helper = matched[1] if matched is not None else None
        # Retire every compaction call recorded so far for this invocation (including an earlier
        # first try before a retry, or an unanswered call) so it cannot leak to a later attempt.
        self._compaction_floor[invocation_id] = len(self._model_calls)
        self.compactions.append(
            CompactionRecord(
                invocation_id=invocation_id,
                trigger="automatic",
                summary=None,
                collapsed_tags=[],
                at=time.time(),
                helper_response_id=_response_id(helper),
                helper_usage=_response_usage(helper),
                outcome="failed",
                failure={"range": [start, end], **fields},
            )
        )

    def _helper_call(
        self, invocation_id: str, matches: Callable[[ModelCallRecord], bool]
    ) -> tuple[int, ModelCallRecord] | None:
        """Return ``(index, call)`` for this invocation's newest unconsumed answered compaction call."""
        floor = self._compaction_floor.get(invocation_id, 0)
        linked = {c.helper_response_id for c in self.compactions}
        for index in range(len(self._model_calls) - 1, floor - 1, -1):
            call = self._model_calls[index]
            response_id = _response_id(call)
            if (
                call.purpose == "compaction"
                and self._runs_under(call.invocation_id, invocation_id)
                and response_id
                and response_id not in linked
                and matches(call)
            ):
                return index, call
        return None

    def _on_summary(self, summary: Any) -> None:
        # Runs synchronously inside collapse(), so the context is the collapsing caller's.
        invocation_id = _current_invocation.get()
        text = getattr(summary, "summary_text", None)
        matched = None
        if text:
            # In its message text, or in a tool call the summarizer read the text from.
            matched = self._helper_call(
                invocation_id,
                lambda c: any(text in answer for answer in _answer_strings(c.response)),
            )
        call = matched[1] if matched is not None else None
        if matched is not None:
            # Retire the matched call and any earlier refused first-try call of this attempt,
            # while leaving calls recorded after it available to later compactions.
            self._compaction_floor[invocation_id] = max(
                self._compaction_floor.get(invocation_id, 0), matched[0] + 1
            )
        else:
            # No call matched (e.g. the reply that served it had no id): retire every call so
            # far, so an earlier refused try cannot attach to a later attempt that sends none.
            self._compaction_floor[invocation_id] = len(self._model_calls)
        helper = _response_id(call)
        self.compactions.append(
            CompactionRecord(
                invocation_id=invocation_id,
                # Model-authored code is running: the agent collapsed its own history.
                trigger="agent" if helper is None and _in_execution.get() else "automatic",
                summary=text,
                collapsed_tags=[str(tag) for tag in getattr(summary, "children_tags", None) or ()],
                at=time.time(),
                helper_response_id=helper,
                helper_usage=_response_usage(call),
                reason=getattr(summary, "reason", None),
            )
        )

    def close(self) -> None:
        for unsubscribe in self._watched.values():
            unsubscribe()
        self._watched.clear()

    def after_agent_call(self, *, context: Any, **_: Any) -> None:
        if context is not None:
            _current_invocation.reset(context)

    def before_tool_execution(
        self, *, tool_name: str, arguments: dict[str, Any], execution_id: str, **kw: Any
    ) -> Any:
        if tool_name == "return_result":
            # NOOA validating the value a cell returns, inside that cell: not a tool call of its own.
            return None
        record = ToolCallRecord(
            invocation_id=_current_invocation.get(),
            tool_call_id=str(kw.get("tool_call_id") or execution_id),
            name=tool_name,
            arguments=arguments,
            output=None,
            started_at=time.time(),
            completed_at=0.0,
            status="incomplete",
        )
        self.records.append(record)
        self._execution_tokens[id(record)] = _in_execution.set(True)
        return record

    def after_tool_execution(
        self, *, context: Any, result: Any, exception: BaseException | None, **_: Any
    ) -> None:
        if isinstance(context, ToolCallRecord):
            token = self._execution_tokens.pop(id(context), None)
            if token is not None:
                try:
                    _in_execution.reset(token)
                except ValueError:  # finished in another context; nothing to restore here
                    pass
            context.output = result
            context.completed_at = time.time()
            context.status = "failed" if exception is not None else "completed"

    # CodeAct runs model-authored code through these; record it like any other tool.
    def before_code_execution(self, *, code: str, execution_id: str, **kw: Any) -> Any:
        return self.before_tool_execution(
            tool_name=str(kw.get("tool_name") or "python_cell"),
            arguments={"code": code},
            execution_id=execution_id,
            **kw,
        )

    def after_code_execution(
        self, *, context: Any, result: Any, exception: BaseException | None, **_: Any
    ) -> None:
        output = result
        if result is not None and not isinstance(result, (str, int, float, bool, list, dict)):
            # A cell's printed output, even when empty; only an unknown result type is shown whole.
            printed = getattr(result, "stdout", None)
            if printed is None:
                printed = getattr(result, "output", None)
            output = str(result if printed is None else printed)
        self.after_tool_execution(context=context, result=output, exception=exception)

    # The remaining hooks are not needed here.
    def before_generation(self, **_: Any) -> None: ...
    def after_generation(self, **_: Any) -> None: ...
    def before_method_invocation(self, **_: Any) -> None: ...
    def after_method_invocation(self, **_: Any) -> None: ...
    def on_messages_built(self, **_: Any) -> None: ...


def _kill_process_group(process: asyncio.subprocess.Process) -> None:
    """SIGKILL the command's whole process group: the shell and everything it started."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGKILL)  # its own session: pgid == pid
        elif process.returncode is None:  # pragma: no cover - the sandbox worker runs on POSIX
            process.kill()
    except ProcessLookupError:
        pass  # already gone (the group too)


async def _uncancellable(future: asyncio.Future[Any]) -> Any:
    """Await ``future`` to its end even if this task is cancelled meanwhile; return its result."""
    while True:
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            if future.done():
                if future.cancelled() or future.exception() is not None:
                    raise  # the future itself was cancelled or failed
                return future.result()  # it finished before this cancellation arrived


async def _stop(process: asyncio.subprocess.Process, output: asyncio.ReadTransport) -> None:
    """Kill the command's process group, drop its output and reap the shell, even while cancelled.

    Closing the read end of the output pipe first means nothing waits on that pipe:
    neither on unread output (the reader pauses once its buffer is full, so the pipe
    would never reach end-of-file) nor on a process outside the group that still holds
    the write end. The shell's own exit is all that is awaited.
    """
    _kill_process_group(process)
    output.close()
    waiting = asyncio.ensure_future(process.wait())
    try:
        await asyncio.shield(waiting)
    except asyncio.CancelledError:
        # Cancelled again while reaping: finish the wait, then keep cancelling.
        await _uncancellable(waiting)
        raise


async def _start(
    command: str, *, cwd: str, stdout: int, output: asyncio.ReadTransport
) -> asyncio.subprocess.Process:
    """Start the command in its own session; a cancellation while starting still stops it.

    ``create_subprocess_shell`` forks before it returns (it then connects the pipes);
    cancelled in between it would kill only the shell, not what the shell started.
    So the start finishes under a shield and the whole group is stopped before the
    cancellation goes on.
    """
    starting = asyncio.ensure_future(
        asyncio.create_subprocess_shell(
            command,
            cwd=cwd,
            stdout=stdout,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
    )
    try:
        return await asyncio.shield(starting)
    except asyncio.CancelledError:
        # Also when the start has just succeeded: a started command is stopped before the
        # cancellation goes on.
        try:
            process = await _uncancellable(starting)
        except (Exception, asyncio.CancelledError):
            raise asyncio.CancelledError from None  # it never started: nothing to stop
        await _stop(process, output)
        raise


async def _read_all(reader: asyncio.StreamReader, process: asyncio.subprocess.Process) -> str:
    """The command's output within the configured shell output limit, read to its end.

    The pipe is drained in pieces into a bounded stream: a command that prints without end
    costs no more memory than the limit, and never blocks on a full pipe.
    """
    from nooa._bounded_text import split
    from nooa.config import TruncationConfig, effective
    from nooa.snapshot import TextStream, render_output

    head, tail = split(effective(TruncationConfig).capture.max_shell_output)
    stream = TextStream(unit="bytes", head=head, tail=tail)
    while chunk := await reader.read(65536):
        stream.write(chunk)
    await process.wait()
    return render_output(stream.close())


async def _local_shell(command: str, *, cwd: str, timeout: float) -> str:
    """Run the command on this machine, where the task lives.

    The command runs in its own session (process group). When it times out or the
    call is cancelled (the worker's deadline), the whole group is killed and reaped,
    so nothing it started keeps changing the sandbox after the call returns.

    Its output goes to a pipe this function owns rather than an asyncio subprocess
    pipe, so reaping the shell never waits for that pipe to drain or to close.
    """
    from nooa._platform import require_posix

    require_posix("the task workspace shell")
    loop = asyncio.get_running_loop()
    read_fd, write_fd = os.pipe()
    reader = asyncio.StreamReader()
    try:
        output, _ = await loop.connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), os.fdopen(read_fd, "rb", buffering=0)
        )
    except BaseException:
        os.close(read_fd)
        os.close(write_fd)
        raise
    try:
        try:
            process = await _start(command, cwd=cwd, stdout=write_fd, output=output)
        finally:
            os.close(write_fd)  # the command holds its own copy
        try:
            stdout = await asyncio.wait_for(_read_all(reader, process), timeout)
        except TimeoutError:
            await _stop(process, output)
            raise RuntimeError(
                f"command timed out after {timeout:g}s: {shlex.quote(command)}"
            ) from None
        except BaseException:
            await _stop(process, output)
            raise
    finally:
        output.close()
    text = stdout.rstrip()
    if process.returncode != 0:
        raise RuntimeError(f"{text}\n[exit {process.returncode}]")
    return f"{text}\n[exit 0]"


class ShellAgent(Agent):
    """The smallest useful Gym agent: one shell tool, a tool-call loop, a text answer.

    A plain agent: it knows nothing of hosts, and a host runs it through the default harness
    (:class:`nooa_bench.harness.DefaultHarness`). It opens its own shell: each command runs
    on this machine in ``workdir``, in a process group of its own that is killed when the
    command times out or the call is cancelled.
    """

    def __init__(
        self,
        llm: Any,
        *,
        workdir: str | Path | None = None,
        command_timeout_seconds: float = 180.0,
        summarize_above: int | None = None,
        **_: Any,
    ) -> None:
        if "run_command" in _:
            # The earlier constructor took a caller's shell. Taking the keyword and ignoring
            # it would run the commands on this machine instead of where the caller meant.
            raise TypeError(
                "ShellAgent no longer takes run_command: it opens its own shell in `workdir`. "
                "Run it where the task's workspace is, or wrap a remote shell in an agent of "
                "your own"
            )
        super().__init__(llm=llm)
        self._workdir = str(workdir or Path.cwd())
        # A bound on one command's run time, not a limit on text a model reads.
        self._command_timeout = float(command_timeout_seconds)
        if summarize_above is not None:
            # Compact old history once a request's input exceeds this many tokens.
            from nooa.agents.summarization import TokenBudgetSummarizer
            from nooa.config.summarizer_config import TokenBudgetConfig

            TokenBudgetSummarizer.install(
                self, config=TokenBudgetConfig(max_tokens=summarize_above)
            )
        # Function tools the task brings for the tool-call loop: its own tools by name and
        # the tools of each granted MCP server as ``mcp__<server>__<tool>``.
        self.extra_tools: list[TaskTool] = []

    async def shell(self, command: str) -> str:
        """Run a shell command in the task workspace and return its combined output."""
        return await _local_shell(command, cwd=self._workdir, timeout=self._command_timeout)

    @strategy(ToolLoopStrategy(("shell",)))
    async def solve(self, task: str, attachments: list[Any] | None = None) -> str:
        """Complete the task with the shell tool, then reply with the final answer as plain text."""
        ...


# Policy-side stops are gradable ("incomplete"); everything else is an error.
_STOP_REASONS: tuple[tuple[type[BaseException], str], ...] = (
    (PolicyCallBudgetExceeded, "policy_budget_exceeded"),
    (OutputTokenLimitExceeded, "max_output_tokens_exceeded"),
    (IterationLimitExceeded, "max_iterations_exceeded"),
    (LoopDetectedError, "loop_detected"),
    (RetryLimitExceeded, "retry_limit_exceeded"),
    # Three endings the model itself causes. NOOA gives up on the turn; what the sandbox holds is
    # still the agent's work on the task.
    (OutputTokensExhausted, "max_output_tokens_exceeded"),
    (TextOnlyLimitExceeded, "text_only_limit_exceeded"),
    (ResultValidationLimitExceeded, "result_validation_limit_exceeded"),
)


def _exception_chain(exc: BaseException) -> Iterable[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _classify(exc: BaseException) -> tuple[str, str]:
    """Walk the cause chain: NOOA wraps limit errors, and Atom wraps turn failures."""
    for current in _exception_chain(exc):
        if isinstance(current, TaskSkillError):
            return "error", str(current)
        for error_type, reason in _STOP_REASONS:
            if isinstance(current, error_type):
                return reason, str(current)
    return "error", f"{type(exc).__name__}: {exc}"


def _terminal(
    records: list[ModelCallRecord],
    root_invocations: frozenset[str] = frozenset(),
) -> tuple[list[dict], list[dict], str | None]:
    """The root agent's last completed call: its conversation, the output items, and its response id.

    The root agent is the one that made the first model call. A sub-agent spawned later
    runs under its own invocation id and may finish after the root; its calls are
    captured like any other but never define the rollout's terminal response.

    ``root_invocations`` names every invocation id of the root agent. A root that takes more than
    one turn has one id per turn; without the others its first turn would be read as the whole
    rollout. Empty means the first call's id alone.
    """
    # A summarizer's helper call is never the rollout's answer.
    done = [
        r
        for r in records
        if r.response is not None and (r.status_code or 500) < 400 and r.purpose == "policy"
    ]
    if not done:
        return [], [], None
    roots = root_invocations | {records[0].invocation_id}
    last = next((r for r in reversed(done) if r.invocation_id in roots), done[-1])
    # The calls that belong to the same agent as ``last``: the root across its turns, or the one
    # invocation of another agent when the root completed no call.
    same = roots if last.invocation_id in roots else frozenset({last.invocation_id})
    history = last.request.get("input") or []
    if isinstance(history, str):
        history = [{"role": "user", "content": history}]
    # A summarizer may have collapsed old tool calls out of the last request. They still
    # happened: keep every typed item an earlier request of this agent carried, oldest first.
    present = {
        json.dumps(item, sort_keys=True, default=str) for item in history if isinstance(item, dict)
    }
    collapsed: list[dict] = []
    for record in done:
        if record is last or record.invocation_id not in same:
            continue
        earlier = record.request.get("input") or []
        for item in earlier if isinstance(earlier, list) else []:
            if not (isinstance(item, dict) and item.get("type")):
                continue
            key = json.dumps(item, sort_keys=True, default=str)
            if key not in present:
                present.add(key)
                collapsed.append(item)
    # Cell outputs are role messages, which a collapse drops: read them from every request.
    seen = [
        item
        for record in done
        if record.invocation_id in same
        for item in (record.request.get("input") or [])
        if isinstance(record.request.get("input"), list)
    ]
    # Call ids this agent used for more than one call. Across a collapse the records cannot say
    # which of those executions a leftover report belongs to.
    made: Counter[str] = Counter()
    for record in done:
        output = record.response.get("output") if isinstance(record.response, dict) else None
        if record.invocation_id in same and isinstance(output, list):
            made.update(item["call_id"] for item in output if _is_tool_call(item))
    reused = frozenset(call_id for call_id, count in made.items() if count > 1)
    history = _with_cell_outputs([*collapsed, *history], seen, reused)
    history = _with_reasoning(
        history, [r for r in done if r is not last and r.invocation_id in same]
    )
    output = list(last.response.get("output") or [])
    # Response output holds typed items only: policy-authored items and tool
    # outputs. Role messages (the task, rendered context) stay in the conversation.
    typed = [item for item in history if isinstance(item, dict) and item.get("type")]
    response_id = last.response.get("id")
    return [*typed, *output], [*history, *output], str(response_id) if response_id else None


def _is_tool_call(item: Any) -> bool:
    return (
        isinstance(item, dict)
        and str(item.get("type", "")).endswith("_call")
        and isinstance(item.get("call_id"), str)
        and bool(item["call_id"])
    )


def _with_reasoning(history: list[dict], earlier: list[ModelCallRecord]) -> list[dict]:
    """Put back the reasoning the policy produced before each of its earlier tool calls.

    A request's input carries reasoning only when ``replay_reasoning`` is on, so the stored
    history of an ordinary run has tool calls with none of the thinking that led to them. Each
    earlier call's response still holds it: place every reasoning item right before the tool
    call it preceded in that response, matched on ``call_id``. Reasoning the history already
    holds (replayed, or carried by an earlier request) is not added twice, and reasoning whose
    tool call the history no longer holds, or that no tool call followed, is left out. Calls
    that share a call id are matched in the order they were made.
    """
    held = {_item_key(item) for item in history if _is_reasoning(item)}
    # One group of reasoning items for each earlier tool call, in the order the calls were made.
    # A call id can come up again, so the groups of one id are kept apart.
    before: dict[str, list[list[dict]]] = {}
    found = False
    for record in earlier:
        pending: list[dict] = []
        response = record.response
        output = response.get("output") if isinstance(response, dict) else None
        for item in output if isinstance(output, list) else []:
            if _is_reasoning(item):
                pending.append(item)
            elif _is_tool_call(item):
                fresh = [r for r in pending if _item_key(r) not in held]
                before.setdefault(item["call_id"], []).append(fresh)
                found = found or bool(fresh)
                pending = []
    if not found:
        return history
    merged: list[dict] = []
    for item in history:
        if _is_tool_call(item):
            # The n-th call with this id in the history takes the n-th call's reasoning.
            groups = before.get(item["call_id"])
            if groups:
                merged.extend(groups.pop(0))
        merged.append(item)
    return merged


def _is_reasoning(item: Any) -> bool:
    return isinstance(item, dict) and item.get("type") == "reasoning"


def _item_key(item: dict) -> str:
    # A reasoning item's id is stable across a replay; fall back to its whole content.
    return str(item.get("id") or json.dumps(item, sort_keys=True, default=str))


_CELL_OUTPUT = re.compile(r"PythonOutput\(tool_call_id='([^']+)',")


def _with_cell_outputs(
    history: list[dict], seen: list[dict], reused: frozenset[str] = frozenset()
) -> list[dict]:
    """Give each code cell's tool output the result the model was shown.

    CodeAct acknowledges a cell at once (``status: accepted``) and reports its execution in a
    later user-side ``PythonOutput`` message. A reader that joins a tool call to its output by
    call id would keep only the acknowledgement, so the output item carries the reported text.

    A call id is the model's and can come up again, in a later turn of the same agent or within
    one, so the id alone does not say which execution a report belongs to. Position does: in the
    history a report follows the acknowledgement of its execution, so each report goes to the
    oldest execution with that id that has none yet. A collapse drops report messages; an
    execution left without one takes a report from ``seen`` (every request's input) only when
    exactly one execution and exactly one unused report with that id remain and the id is not
    in ``reused``, the ids the agent used for more than one call. Otherwise it keeps its
    acknowledgement: its result is not known from these records, and it is never given another
    execution's.
    """

    def reports_in(item: Any) -> tuple[str, list[str]]:
        if not (isinstance(item, dict) and item.get("role") == "user"):
            return "", []
        content = item.get("content")
        text = (
            content
            if isinstance(content, str)
            else "".join(str(p.get("text", "")) for p in content or [] if isinstance(p, dict))
        )
        return text, _CELL_OUTPUT.findall(text)

    waiting: dict[str, list[int]] = {}  # executions without a report yet, oldest first
    assigned: dict[int, str] = {}
    used: dict[str, set[str]] = {}
    for index, item in enumerate(history):
        if isinstance(item, dict) and item.get("type") == "function_call_output":
            waiting.setdefault(str(item.get("call_id")), []).append(index)
            continue
        text, call_ids = reports_in(item)
        for call_id in call_ids:
            if waiting.get(call_id):
                assigned[waiting[call_id].pop(0)] = text
                used.setdefault(call_id, set()).add(text)
    unused: dict[str, list[str]] = {}
    for item in seen:
        text, call_ids = reports_in(item)
        for call_id in call_ids:
            reports = unused.setdefault(call_id, [])
            if text not in reports and text not in used.get(call_id, ()):
                reports.append(text)
    for call_id, indexes in waiting.items():
        if call_id not in reused and len(indexes) == 1 and len(unused.get(call_id, ())) == 1:
            assigned[indexes[0]] = unused[call_id][0]
    if not assigned:
        return history
    return [
        {**item, "output": assigned[index]} if index in assigned else item
        for index, item in enumerate(history)
    ]


def _missing_policy_receipt(path: str | Path | None) -> dict[str, Any]:
    """Missing implementation is durable failure, never absence-as-success.

    The worker owns this fresh path. Never overwrite/adopt another receipt for
    a constructor that did not bind its guard to the actual episode client.
    """
    if path is None:
        raise RuntimeError("required benchmark policy receipt path missing")
    receipt = {
        "schema": "nooa.atom.benchmark_policy.v1",
        "policy": "no_reflection_no_titles_v1",
        "run_id": uuid4().hex,
        "phase": "final",
        "verdict": "fail",
        "outcome": "construction_error",
        "namespace": None,
        "sessions": [],
        "invocations": [],
        "violations": [
            {
                "code": "policy_guard_missing",
                "session_id": None,
                "method": None,
                "invocation_id": None,
                "attempt_id": None,
            }
        ],
        "observed_attempt_counts": {
            "reflection": 0,
            "title_generation": 0,
            "rename": 0,
            "title_mutation": 0,
        },
        "overflow": False,
        "capture_reconciliation": "external_required_not_asserted",
    }
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(receipt, sort_keys=True))
    return receipt


async def _close(harness: Any) -> None:
    """Ask the harness to release what it started: ``close()``, the protocol's last call."""
    closing = getattr(harness, "close", None)
    if not callable(closing):
        return
    result = closing()
    if not inspect.isawaitable(result):
        return
    # The host closes a harness once. A cancellation that arrives while it closes must not
    # cut the release short, because nobody would finish it: the close runs to its end, and
    # the cancellation goes on afterwards.
    release = asyncio.ensure_future(result)
    cancelled: asyncio.CancelledError | None = None
    while True:
        try:
            await asyncio.shield(release)
            break
        except asyncio.CancelledError as exc:
            if release.done() and release.cancelled():
                raise  # the close itself was cancelled
            # The caller was cancelled. Recorded first, also when the release has just
            # finished: the cancellation must go on in either case.
            cancelled = exc
            if release.done():
                break
        except Exception:
            break  # the close failed: reported below
    if cancelled is not None:
        if release.exception() is not None:
            logger.warning("Closing the harness failed", exc_info=release.exception())
        raise cancelled
    release.result()


async def run_gym_episode(
    harness_factory: Callable[[LLM, list[TaskTool]], Any],
    invoke: Callable[[Any], Awaitable[Any]],
    *,
    model_url: str,
    model_name: str = "gym-policy",
    max_policy_calls: int | None = None,
    timeout: float = 600.0,
    max_retries: int | None = None,
    extra_headers: dict[str, str] | None = None,
    cookies: dict[str, str] | None = None,
    resource_cookies: dict[str, str] | None = None,
    context_window: int | None = None,
    replay_reasoning: bool = False,
    media_inputs: tuple[str, ...] = (),
    sampling: Mapping[str, Any] | None = None,
    tools: list[TaskTool] | None = None,
    interrupt: Callable[[], str | None] | None = None,
    snapshot: Callable[[Callable[[str], GymEpisode]], None] | None = None,
    checkpoint: Callable[[GymEpisode], None] | None = None,
    discard_checkpoint: Callable[[], None] | None = None,
    policy_required: bool = False,
    policy_path: str | Path | None = None,
    skill_bindings: list[dict[str, str]] | None = None,
) -> GymEpisode:
    """Run one NOOA agent activation against a Gym model server and return the evidence.

    ``harness_factory(client, tools)`` builds the harness (see :mod:`nooa_bench.harness`) with
    the episode's model client and the environment's tools, and ``invoke(harness)`` runs its
    turn. The factory may be async, to stage task inputs after the deadline renderer is ready.
    ``tools`` are the environment's tools (see :func:`resource_tools`). The factory receives
    them wrapped, so that every call to one is followed by a checkpoint; the harness puts them
    on its agent.
    The harness is closed (``await harness.close()``) exactly once when the episode ends,
    however it ends, also when its turn never started.
    ``resource_cookies`` is the Resources server's cookie jar; tools built with
    :func:`resource_tools` update it in place and the episode reports it back.
    ``media_inputs`` lists what the policy accepts (``image``, ``audio``, ``video``, ``pdf``);
    empty is text-only.
    ``timeout`` is the deadline of one model request, in seconds.
    ``max_retries`` is how often a model request is sent again after a timeout, a lost
    connection or a server error; ``None`` leaves the ``LLM`` class's default. A rate limit is
    still waited out.
    ``sampling`` holds the request fields sent on every policy call: ``temperature``, ``top_p``,
    ``max_output_tokens`` and ``reasoning`` (for example ``{"effort": "high"}``). A run that
    declares them does not depend on what the endpoint does when a field is absent.
    ``interrupt`` is consulted when this coroutine is cancelled. It returns the stop reason
    the episode should finish with (the worker answers ``timeout_exceeded`` only after the
    sandbox supervisor's SIGTERM) or ``None`` to let the cancellation propagate, which is
    also the default.
    ``snapshot`` is called once the run starts with a function that renders the episode so
    far under a given stop reason. A caller that must checkpoint on a deadline (the worker,
    inside the supervisor's TERM grace) renders and writes it synchronously, before the
    cancelled agent's own cleanup gets to run. A ``timeout_exceeded`` snapshot raises
    ``BlockingIOError`` if the policy guard is busy; the caller skips that save.
    ``checkpoint`` is called after every completed model call with the episode so far, under
    the stop reason ``checkpoint``. A caller that writes it down (the worker) leaves the work
    so far behind even if the process is killed without warning. Such an episode is not a
    finished one: whoever reads it decides what the end of the process means.
    ``skill_bindings`` is the host's list of the task skills the harness bound
    (``TaskSetup.skill_bindings``). It is read each time the episode is rendered, also for a
    checkpoint or a stop, and written as ``runtime["task_skill_bindings"]`` when it holds any.
    """
    model_calls: list[ModelCallRecord] = []
    tool_calls: list[ToolCallRecord] = []
    compactions: list[CompactionRecord] = []
    client = _RecordingClient(
        model_name,
        base_url=model_url,
        headers=extra_headers,
        cookies=cookies,
        timeout=timeout,
        max_retries=max_retries,
        max_policy_calls=max_policy_calls,
        records=model_calls,
        context_window=context_window,
        replay_reasoning=replay_reasoning,
        media_inputs=media_inputs,
        sampling=sampling,
    )
    stop_reason, error, return_value = "completed", None, None
    interrupted = "the agent was stopped before it finished"
    agent: Any = None
    hooks: _ToolHooks | None = None
    required = policy_required
    gap_receipt: dict[str, Any] | None = None
    task_skill_error: str | None = None
    # Why the harness could not be closed after a turn that had already failed or been
    # stopped. The episode keeps the turn's own outcome; this says that what the harness
    # started may still be running, so a host can tell such a stop from a clean one.
    cleanup_unconfirmed: str | None = None

    def render(
        stop: str, *, error: str | None = None, return_value: Any = None, verdict: bool = True
    ) -> GymEpisode:
        output_items, conversation, terminal_response_id = _terminal(
            model_calls, hooks.root_invocations() if hooks is not None else frozenset()
        )
        # A finished run's last tool calls ran, but no later request carried their outputs.
        answered = {
            item.get("call_id")
            for item in conversation
            if isinstance(item, dict) and item.get("type") == "function_call_output"
        }
        by_id = {t.tool_call_id: t for t in tool_calls}
        for item in list(output_items) if stop == "completed" else ():
            if not (isinstance(item, dict) and item.get("type") == "function_call"):
                continue
            ran = by_id.get(str(item.get("call_id")))
            if ran is None or ran.status == "incomplete" or item.get("call_id") in answered:
                continue
            result = {
                "type": "function_call_output",
                "call_id": item["call_id"],
                "output": ran.output
                if isinstance(ran.output, str)
                else json.dumps(ran.output, default=str),
            }
            output_items.append(result)
            conversation.append(result)
        episode = GymEpisode(
            output_items=output_items,
            conversation=conversation,
            model_calls=model_calls,
            tool_calls=tool_calls,
            return_value=return_value,
            stop_reason=stop,
            error=error,
            resource_cookies=dict(resource_cookies or {}),
            terminal_response_id=terminal_response_id,
            compactions=compactions,
        )
        if skill_bindings:
            episode.runtime["task_skill_bindings"] = json.dumps(skill_bindings)
        if task_skill_error is not None:
            episode.runtime["task_skill_error"] = task_skill_error
        unconfirmed = cleanup_unconfirmed or getattr(agent, "cleanup_failure", None)
        if unconfirmed:
            episode.runtime["cleanup_unconfirmed"] = unconfirmed
        nonlocal gap_receipt
        policy = required or client._required_episode_policy is not None
        if policy and not verdict:
            # A checkpoint in the middle of the run: the policy's receipt is not read, written or
            # judged for it, so a checkpoint can never change the rollout's verdict. The episode
            # only says that a policy applies and that it carries no verdict.
            episode.runtime.update(benchmark_policy_required="true")
            # The rules broken so far, from the guard's memory and not from its receipt. A worker
            # that is killed leaves this checkpoint as its only result, and a run that broke a
            # rule must not be read as one that only ran out of time.
            guard = client._required_episode_policy
            broken = sorted({str(v.get("code")) for v in getattr(guard, "violations", None) or []})
            if broken:
                episode.runtime.update(benchmark_policy_violations=",".join(broken))
        elif policy:
            guard = client._required_episode_policy
            if guard is None:
                if gap_receipt is None:
                    gap_receipt = _missing_policy_receipt(policy_path)
                receipt, receipt_path = gap_receipt, Path(policy_path)
            else:
                if agent is not None and getattr(agent, "benchmark_guard", None) is not guard:
                    guard.violate("harness_guard_changed")
                getter = getattr(agent, "benchmark_policy_receipt", None)
                if agent is not None and not callable(getter):
                    guard.violate("harness_verdict_interface_missing")
                receipt = guard.final_receipt() if guard.finalized else guard.write()
                if (
                    agent is not None
                    and guard.finalized
                    and callable(getter)
                    and getter() != receipt
                ):
                    guard.violate("harness_verdict_mismatch")
                    receipt = guard.final_receipt()
                receipt_path = guard.path
                if policy_path is not None and Path(policy_path).resolve() != guard.path:
                    guard.violate("worker_receipt_path_mismatch")
                    raise RuntimeError("benchmark policy receipt path does not match worker output")
            episode.runtime.update(
                benchmark_policy_required="true",
                benchmark_policy_path=receipt_path.name,
                benchmark_policy_run_id=receipt["run_id"],
                benchmark_policy_phase=receipt["phase"],
                benchmark_policy_verdict=receipt["verdict"],
                benchmark_policy_outcome=str(receipt.get("outcome")),
                # Which rules were broken, so a failed verdict can be read from Gym's records
                # after the sandbox that holds the receipt is gone.
                benchmark_policy_violations=",".join(
                    sorted({str(v.get("code")) for v in receipt.get("violations") or []})
                ),
            )
            # A run stopped at its time budget has no final receipt: the turn was cut before the
            # coverage check could run. Every call up to the stop was checked as it was made, so
            # a stop with no broken rule is still a stop at the budget, which Gym grades as it
            # does for a harness without a policy. A broken rule fails it, as in any other run.
            cut_at_the_budget = (
                stop == "timeout_exceeded"
                and receipt["verdict"] == "incomplete"
                and not receipt.get("violations")
            )
            if not cut_at_the_budget and (
                receipt["phase"] != "final" or receipt["verdict"] != "pass"
            ):
                episode.stop_reason, episode.return_value = "error", None
                episode.error = (
                    task_skill_error or "benchmark policy/coverage verdict failed or incomplete"
                )
        return episode

    def render_snapshot(stop: str) -> GymEpisode:
        guard = client._required_episode_policy
        if stop == "timeout_exceeded" and guard is not None:
            # Don't probe and release: the guard could become busy again before a receipt
            # read, write or violation check. Release before the worker publishes the result.
            with guard.deadline_snapshot():
                return render(stop, error=interrupted)
        return render(stop, error=interrupted)

    if snapshot is not None:
        snapshot(render_snapshot)
    if checkpoint is not None:
        client._after_call = lambda: checkpoint(
            render(
                "checkpoint",
                error="the worker ended before it wrote a final result",
                verdict=False,
            )
        )
        # Also after every task tool call: a tool can change the Resources server's cookies,
        # and a worker killed during the next model request must leave those behind, or the
        # verifier would not reach the session the tools acted on.
        tools = [_checkpointed(tool, client._after_call) for tool in tools or ()]
    try:
        agent = harness_factory(client, list(tools or ()))
        if inspect.isawaitable(agent):
            agent = await agent
        try:
            required = policy_required or getattr(agent, "benchmark_policy_required", False) is True
            if required:
                guard = getattr(agent, "benchmark_guard", None)
                if guard is None or not callable(getattr(agent, "benchmark_policy_receipt", None)):
                    raise RuntimeError(
                        "required benchmark policy is not implemented by this artifact"
                    )
                if client._required_episode_policy is not guard:
                    guard.refuse("client_policy_not_bound_by_harness")
                if checkpoint is not None and callable(getattr(guard, "violate", None)):
                    # A broken rule is saved at once. The code that broke it may run on for a
                    # long time, and a worker killed meanwhile would otherwise leave an earlier
                    # checkpoint that knows nothing of the violation.
                    record, save = guard.violate, client._after_call

                    def violate_then_checkpoint(*args: Any, **kwargs: Any) -> Any:
                        # What is saved so far knows nothing of this rule. It goes before the
                        # rule is recorded: a worker killed between the record and the save then
                        # leaves no result, and never one that reads as a clean run. From here
                        # on the caller must save no result without the rule (model code may
                        # break one on a thread of its own, while the caller saves).
                        if discard_checkpoint is not None:
                            try:
                                discard_checkpoint()
                            except Exception:
                                logger.warning(
                                    "The earlier episode checkpoint could not be removed",
                                    exc_info=True,
                                )
                        try:
                            return record(*args, **kwargs)
                        finally:
                            try:
                                save()
                            except Exception:  # a failed save must not replace the violation
                                logger.warning(
                                    "The episode checkpoint could not be written", exc_info=True
                                )

                    guard.violate = violate_then_checkpoint
            hooks = _ToolHooks(tool_calls, compactions=compactions, model_calls=model_calls)
            # The root agent's first turn can already collapse: watch it before it is called.
            hooks._watch(agent)
            try:
                with hooks_scope(hooks):
                    return_value = await invoke(agent)
            finally:
                hooks.close()
        except BaseException:
            # The harness is closed once, whether its turn ran, failed or never started. What
            # ended the episode is what is reported: a close that fails as well is only logged.
            try:
                await _close(agent)
            except Exception as close_error:
                logger.warning("Closing the harness failed", exc_info=True)
                cleanup_unconfirmed = f"{type(close_error).__name__}: {close_error}"
            raise
        else:
            try:
                await _close(agent)
            except BaseException:
                return_value = None  # a harness that cannot be closed did not finish the task
                raise
    except PolicyCallBudgetExceeded as exc:
        stop_reason, error = "policy_budget_exceeded", str(exc)
    except OutputTokenLimitExceeded as exc:
        stop_reason, error = "max_output_tokens_exceeded", str(exc)
    except GenerationError as exc:
        stop_reason, error = _classify(exc)
    except Exception as exc:
        stop_reason, error = _classify(exc)
        task_skill_error = next(
            (str(cause) for cause in _exception_chain(exc) if isinstance(cause, TaskSkillError)),
            None,
        )
    except asyncio.CancelledError:
        reason = interrupt() if interrupt is not None else None
        if reason is None:
            raise  # an ordinary cancellation: nobody asked for a finished episode
        stop_reason, error = reason, interrupted
    finally:
        if cookies is not None:
            cookies.update(client.cookies())
        await client.aclose()
    return render(stop_reason, error=error, return_value=return_value)
