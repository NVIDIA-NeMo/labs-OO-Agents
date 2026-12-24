# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strategy configuration for CodeAct, Predict, and Reflexion strategies."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from nooa.runtime.restrictions import RestrictionsConfig
from nooa.strategy_validation import (
    MethodPostcondition,
    MethodPrecondition,
    normalize_conditions,
)

if TYPE_CHECKING:
    from nooa.strategies.prefill import Prefill  # noqa: F401


def _default_prefill() -> Any:
    """Lazy default-factory for ``CodeActConfig.prefill``.

    Imports inside the function so we avoid the
    ``config -> strategies.prefill -> strategies.__init__ -> config`` cycle.
    """
    from nooa.strategies.prefill import InspectInputsPrefill

    return InspectInputsPrefill()


_REMOVED_SAMPLING_KEYS = frozenset({"max_tokens", "temperature", "top_p"})


def _reject_sampling_keys(config: str, value: Any) -> Any:
    """Fail loudly on the removed per-strategy sampling keys.

    Model settings belong to the loaded LLM: a strategy that needs other
    settings loads its own, for example
    ``@strategy(llm=lambda self: load_llm("alias", max_output_tokens=4096, temperature=0))``.
    """
    if not isinstance(value, Mapping):
        return value
    removed = sorted(_REMOVED_SAMPLING_KEYS.intersection(value))
    if removed:
        fields = ", ".join(repr(field) for field in removed)
        raise ValueError(
            f"{config} field(s) {fields} were removed: model settings are fixed when the "
            "LLM is loaded. Load an LLM with them and give it to the method, e.g. "
            '@strategy(llm=lambda self: load_llm("alias", max_output_tokens=4096, '
            "temperature=0))."
        )
    return value


def _default_postconditions() -> tuple[MethodPostcondition, ...]:
    """Load semantic checking lazily to keep config imports independent of runtime."""
    from nooa.semantic import check_return_type

    return (check_return_type,)


class LoopGuardConfig(BaseModel):
    """Deterministic detection of a CodeAct loop that repeats one tool call.

    An action is a tool name plus its normalized arguments; for a Python cell,
    the parsed code, so comments and formatting do not matter. Its outcome is
    the error or the complete output it produced.

    * A failing action whose last ``repeat_threshold - 1`` runs in the window
      failed with an identical outcome is not run again; the model receives a
      fixed loop-guard message instead.
    * A succeeding action that produced identical output ``repeat_threshold``
      times in the window runs, then the model receives the message.
    * Repeating that action (with identical output, if it succeeded) within
      ``window`` tool calls after the message stops generation with
      ``LoopDetectedError``.
    """

    model_config = ConfigDict(frozen=True)

    repeat_threshold: int = Field(default=7, ge=2)
    # Number of most recent tool calls, including the current one, that are compared.
    window: int = Field(default=15, ge=2)
    # Bound on the previous outcome quoted in the loop-guard message.
    max_outcome_chars: int = Field(default=500, ge=0)


class CodeActConfig(BaseModel):
    """Config for CodeActStrategy."""

    # ``arbitrary_types_allowed`` lets us put a ``Prefill`` protocol instance
    # in the config (Pydantic doesn't validate protocols natively).
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    max_iterations: int | None = None
    # Error budget per call; errors count only while consecutive. LLM API
    # errors reset when the model responds. Other harness errors (unknown
    # tools, invalid tool arguments, empty code, empty or cut-off replies)
    # reset when the harness runs a code cell. Invalid return_result values
    # have their own budget (max_result_retries).
    max_retries: int = 3
    # Retries allowed after an invalid return_result value (failed validation
    # or postconditions); None: as ``max_retries`` counts errors, its N
    # invalid values end the run (N-1 retries). 0 ends the run on the first
    # invalid value; N lets the model try N more times. They are counted on
    # their own, not as session errors. Each invalid value goes back to the
    # model as a cell error it can retry on, with its retry number.
    max_result_retries: int | None = None
    # Maximum consecutive turns where the LLM returns plain text instead of a
    # tool call before the run is aborted. A real tool call resets the counter.
    # Set to 0 to disable the guard.
    max_consecutive_text_only: int = 3

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_text_only_options(cls, value: Any) -> Any:
        """Fail loudly when configuration uses the superseded recovery API."""
        if not isinstance(value, Mapping):
            return value
        _reject_sampling_keys("CodeActConfig", value)

        removed = sorted(
            {
                "text_only_stop_behavior",
                "text_only_correction",
                "text_only_correction_fn",
            }.intersection(value)
        )
        if removed:
            fields = ", ".join(repr(field) for field in removed)
            raise ValueError(
                f"CodeActConfig field(s) {fields} were removed. Pass recovery behavior "
                "to CodeActStrategy(on_text_only=...) instead; use the default retry, "
                "return_text_as_result, or a callback returning TextOnlyResponseAction."
            )
        return value

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_sandbox_options(cls, value: Any) -> Any:
        return cls._check_removed_sandbox_options(value)

    @staticmethod
    def _check_removed_sandbox_options(value: Any) -> Any:
        """Reject legacy isolation inputs during parsing and before execution."""
        if isinstance(value, Mapping):
            if "sandbox" in value or (
                "execution_backend" in value and value["execution_backend"] != "inprocess"
            ):
                raise ValueError(
                    "The CodeAct OS sandbox backend and sandbox config were removed. "
                    "Run the whole agent in external OS isolation (container, VM or OpenShell). "
                    "Remove sandbox settings only after migrating isolation; in-process "
                    "cell_timeout is cooperative, with no hard deadline or kernel resource limits."
                )
        return value

    # Retained for callers explicitly selecting the existing default.
    execution_backend: Literal["inprocess"] = "inprocess"
    # Cooperative timeout; cannot terminate synchronous blocking code.
    cell_timeout: float | None = None
    max_tool_calls: int | None = None
    translate_tool_calls: bool = False
    # Opt-in detection of repeated identical tool calls; ``None`` disables it.
    loop_guard: LoopGuardConfig | None = None
    restrictions: RestrictionsConfig = RestrictionsConfig()

    # Method-local conditions (see nooa.strategy_validation). ``preconditions``
    # run before generation (fail-fast). ``postconditions`` (default: the
    # semantic return check) run after return-type validation; they may be
    # async or LLM-backed, may return a replacement value, and raise
    # ``InvariantError`` for a model-correctable retry. Attach per-method via the strategy config, e.g.
    # ``@strategy(CodeActStrategy(config=CodeActConfig(postconditions=[fn])))``.
    preconditions: Sequence[MethodPrecondition] = ()
    postconditions: Sequence[MethodPostcondition] = Field(default_factory=_default_postconditions)

    @field_validator("preconditions", "postconditions", mode="before")
    @classmethod
    def _normalize_conditions(cls, value: Any, info: Any) -> Sequence[Any]:
        return normalize_conditions(info.field_name, value)

    # Prefill plugin to run before the main generation loop.
    #
    #   * Default — ``InspectInputsPrefill()`` auto-renders every parameter via
    #     ``pformat`` (the slice-keys / items markers from truncation 3.0).
    #   * ``None`` — disable prefill entirely. Pre-ellipsis code (statements
    #     between the docstring and the ``...`` marker) still runs regardless.
    #   * Custom ``Prefill`` instance — full control over turn-1 setup. The
    #     ``Prefill`` protocol is a single method::
    #
    #         def get_code(self, call, config=None) -> str | None: ...
    #
    #     Returning a Python source string runs it as a synthetic prefill step
    #     in the REPL session; returning ``None`` skips that step.
    #
    # The *strategy prompt* (the "## Strategy" instruction block) belongs to the
    # context view. To replace it, override the view's ``instruction_blocks``:
    #
    #     class LeanView(CodeActView):
    #         async def instruction_blocks(self, owner, call):
    #             blocks = dict(await super().instruction_blocks(owner, call))
    #             blocks["strategy_prompt"] = Context("Custom instructions.", prefix=True)
    #             return blocks
    #
    #     @strategy(CodeActStrategy(), context_view=LeanView())
    #     async def my_method(self, ...): ...
    # Typed as ``Any`` to sidestep Pydantic's forward-reference resolution for
    # the ``Prefill`` protocol (which lives in ``strategies.prefill`` and would
    # create an import cycle if eagerly resolved here). The runtime contract
    # is ``Prefill | None`` — a duck-typed object with a ``get_code`` method
    # or ``None`` to disable.
    prefill: Any = Field(default_factory=_default_prefill)

    def merge_with(self, other: "CodeActConfig") -> "CodeActConfig":
        if not other.model_fields_set:
            raise ValueError(
                "merge_with() received a config with no model_fields_set. "
                "Was it constructed from model_dump() or model_validate()? "
                "Config objects must be freshly constructed: CodeActConfig(field=value)."
            )
        return self.model_copy(update={k: getattr(other, k) for k in other.model_fields_set})


class PredictConfig(BaseModel):
    """Config for PredictStrategy."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    @model_validator(mode="before")
    @classmethod
    def _reject_sampling(cls, value: Any) -> Any:
        return _reject_sampling_keys("PredictConfig", value)

    # Postconditions run after response validation, inside the Predict retry loop.
    # Preconditions are reserved here and are not consumed by Predict.
    preconditions: Sequence[MethodPrecondition] = ()
    postconditions: Sequence[MethodPostcondition] = Field(default_factory=_default_postconditions)

    @field_validator("preconditions", "postconditions", mode="before")
    @classmethod
    def _normalize_conditions(cls, value: Any, info: Any) -> Sequence[Any]:
        return normalize_conditions(info.field_name, value)

    # An answer that does not fit the return type is retried as in CodeAct:
    # ``max_result_retries`` retries after the first invalid answer (0 ends
    # the call on the first one); None: as ``max_retries`` counts errors, its
    # N invalid answers end the call (N-1 retries). The invalid answer stays
    # in the conversation and the model is told the error and the retry
    # number; once the retries are used up, ``ResultValidationLimitExceeded``.
    max_retries: int = 3
    max_result_retries: int | None = None
    # ``None`` = unconstrained (parameter-size guard disabled).
    max_param_chars: int | None = 200_000
    # How the Predict output is serialized back into the conversation history:
    # - "event": The LLMResponse event stays; it replays as a plain assistant
    #   message (raw JSON content, no wrapper).
    # - "tool_call": Keep the LLMResponse and append a synthetic return_result()
    #   ToolCallEvent that renders natively through the provider formatter —
    #   clearer for downstream tool-using models that read this history.
    output_serialization: Literal["event", "tool_call"] = "event"

    def merge_with(self, other: "PredictConfig") -> "PredictConfig":
        if not other.model_fields_set:
            raise ValueError(
                "merge_with() received a config with no model_fields_set. "
                "Was it constructed from model_dump() or model_validate()? "
                "Config objects must be freshly constructed: PredictConfig(field=value)."
            )
        return self.model_copy(update={k: getattr(other, k) for k in other.model_fields_set})


class ReflexionConfig(BaseModel):
    """Config for ReflexionStrategy.

    Deprecated: ReflexionStrategy is now experimental.
    This config class is kept here for backward compatibility.
    """

    model_config = ConfigDict(frozen=True)

    max_iterations: int = 3

    @model_validator(mode="before")
    @classmethod
    def _reject_sampling(cls, value: Any) -> Any:
        return _reject_sampling_keys("ReflexionConfig", value)

    def merge_with(self, other: "ReflexionConfig") -> "ReflexionConfig":
        if not other.model_fields_set:
            raise ValueError(
                "merge_with() received a config with no model_fields_set. "
                "Was it constructed from model_dump() or model_validate()? "
                "Config objects must be freshly constructed: ReflexionConfig(field=value)."
            )
        return self.model_copy(update={k: getattr(other, k) for k in other.model_fields_set})
