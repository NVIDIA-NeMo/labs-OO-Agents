# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration for output truncation across the agent framework.

Two layers of bounds:

1. **Whole-context token budget** (optional, applied at assembly):
   ``max_context_tokens``.
2. **Sub-configs by mechanism**:
   - ``capture`` (head/tail truncation of raw text streams: execute_python's
     stdout / stderr and the error field, through ``nooa.snapshot.TextStream``).
   - ``media_capture`` (``MediaCaptureConfig``): cap on multimodal content
     blocks (images, audio, files) captured by ``show()`` per
     ``execute_python`` cell.
   - ``event_format`` (``FormatConfig``): defaults for event-field rendering at
     trajectory-build time. Renders every turn for the rest of the run, so
     these need to be generous enough that the LLM can read its own outputs
     (especially ``PythonOutput.value``).
   - ``prefill_format`` (``FormatConfig``): defaults for parameter rendering at
     method invocation. One-shot per call; the agent author controls what's
     passed in, so tighter defaults are fine.
   - ``context_block_format`` (``FormatConfig``): defaults for non-string values
     passed to ``self.context[key] = value``. Few blocks per agent, set
     intentionally by the author, often large (e.g. ``doc(self)``,
     formatted state). Defaults to fully unlimited; whole-block eviction
     handles overflow at the assembly step.
   - ``state_format`` (``FormatConfig``): the agent's ``state`` context block
     (its field values, every turn).
3. **Char budgets of other model- or reader-visible text** (top level):
   ``placeholder_chars`` (one docstring ``{expr}``),
   ``trace_code_preview_chars`` (code in trace previews),
   ``trace_event_text_chars`` (event text in trace span events),
   ``summary_failure_argument_chars`` and ``summary_failure_message_chars``
   (tool arguments and exception/failure messages in ``SummaryFailed`` records);
   in ``capture``: ``max_shell_output`` (shell command results).

Read the config in force with ``nooa.config.effective(TruncationConfig)``, when
the limit is applied. Limits of a package (job tails, repository
instructions) are fields of that package's own config model, read the same
way; they do not belong here.

``max_event_tokens`` and ``min_preserved_events`` are retained for
configuration compatibility, but are not currently enforced because events
are not evicted separately. Event-level eviction is planned as part of the
context API refactor; the fields remain so configuring them stays a visible
no-op rather than becoming a silently swallowed keyword. Use
``max_context_tokens`` for an enforced budget.
"""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Shared producer/parser protocol work cap, not a content preview limit.
_MAX_TRACE_CONTEXT_REFS = 100_000


class CaptureConfig(BaseModel):
    """Char budgets for raw text streams captured at execution time.

    These apply at *capture time* (when execute_python writes to stdout / stderr
    or formats an exception). stdout / stderr keep their head and tail
    (a ``nooa.snapshot.SharedTextStream``, ``nooa.runtime.actor._make_capture_stream``)
    around ``render_output``'s cut line, ``[... N chars omitted; full output:
    PATH]`` or ``[... N chars omitted; full output not kept]``. Error text keeps
    its head and tail the same way, around ``[... N chars omitted; full output
    not kept]``; past its hard transport cap only the head is kept, before
    that line.

    Field naming: ``max_<stream>`` — char count, no ``_chars`` suffix needed
    inside the capture config since every field here is char-based.
    """

    model_config = ConfigDict(frozen=True)

    max_stdout: Annotated[int, Field(description="Max chars of stdout per cell")] = 50_000
    max_stderr: Annotated[int, Field(description="Max chars of stderr per cell")] = 2_000
    max_error: Annotated[int, Field(description="Max chars of error/traceback per cell")] = 10_000
    tail: Annotated[
        int | None,
        Field(
            description=(
                "Chars reserved for the tail window in head/tail truncation. "
                "Applies to stdout / stderr / error capture. "
                "None = half of each stream's total budget (50/50 head/tail split). "
                "Wired through for the file-writing escape hatch (#150)."
            ),
        ),
    ] = None
    file_backed: Annotated[
        bool,
        Field(
            description=(
                "When True, stdout/stderr capture also writes the full output to a "
                "file (up to 64 MiB) while still truncating the in-memory "
                "representation; the path is in the cut line so the LLM can read it. "
                "The file comes from the session's OverflowDir "
                "(nooa.runtime.context_vars.capture_overflow) when one is set, else "
                "OverflowDir.default(), the process's own (removed at exit). Ignored "
                "(no file) when TruncationConfig.overflow_files is False."
            ),
        ),
    ] = False
    max_shell_output: Annotated[
        int,
        Field(
            description=(
                "Max chars kept of each of a shell command's stdout and stderr "
                "(nooa.tools BashSession / ShellTools results; the terminal cards of "
                "nooa-atom and nooa-cli follow it): the first and last halves around "
                "the cut line. Not affected by capture.tail."
            )
        ),
    ] = 30_000
    unrecoverable_hint: Annotated[
        str | None,
        Field(
            description=(
                "A sentence put after the cut line when a "
                "stream is cut and no file keeps the full output (None: nothing)."
            ),
        ),
    ] = None

    @model_validator(mode="after")
    def _check(self) -> "CaptureConfig":
        errors = []
        for name in ("max_stdout", "max_stderr", "max_error", "max_shell_output"):
            if getattr(self, name) <= 0:
                errors.append(f"capture.{name} must be > 0, got {getattr(self, name)}")
        if self.tail is not None:
            if self.tail < 0:
                errors.append(f"capture.tail must be >= 0, got {self.tail}")
            else:
                # tail must be strictly less than each stream's total
                for name in ("max_stdout", "max_stderr", "max_error"):
                    if self.tail >= getattr(self, name):
                        errors.append(
                            f"capture.tail ({self.tail:,}) must be less than "
                            f"capture.{name} ({getattr(self, name):,})"
                        )
        if errors:
            raise ValueError("Invalid CaptureConfig:\n" + "\n".join(f"  - {e}" for e in errors))
        return self


class MediaCaptureConfig(BaseModel):
    """Cap on multimodal content captured by ``show()`` during execution.

    Applies at *capture time*: every ``show(image | audio | file)`` call inside
    an ``execute_python`` cell appends a content block to a per-cell buffer.
    Once the cap is reached, further ``show()`` calls in the same cell are
    dropped and ``[show() limit reached (N), attachment not added]`` is printed
    to stdout so the LLM can observe the spillover.

    **Scope: per ``execute_python`` cell, not per turn or per agent run.** A
    fresh buffer is allocated for each cell, so an LLM turn that emits multiple
    ``execute_python`` tool calls can attach up to
    ``max_attachments_per_execution`` blocks *each*. This is by design — the
    cap lives on the runtime (which only sees one cell at a time), and
    cross-cell aggregation would belong on the strategy. The default (5) is
    intentionally small so a single-cell ``for`` loop dumping attachments
    stays bounded.
    """

    model_config = ConfigDict(frozen=True)

    max_attachments_per_execution: Annotated[
        int,
        Field(description="Max media attachments captured by show() per execute_python cell"),
    ] = 5

    @model_validator(mode="after")
    def _check(self) -> "MediaCaptureConfig":
        if self.max_attachments_per_execution <= 0:
            raise ValueError(
                "Invalid MediaCaptureConfig:\n"
                "  - media_capture.max_attachments_per_execution must be > 0, "
                f"got {self.max_attachments_per_execution}"
            )
        return self


class FormatConfig(BaseModel):
    """Recursive bounds for ``pformat``-based rendering.

    Used at multiple rendering moments (see :attr:`TruncationConfig.event_format`
    and :attr:`TruncationConfig.prefill_format`). Field names match the underlying
    ``pformat()`` kwargs exactly so that ``cfg.event_format.model_dump()`` /
    ``cfg.prefill_format.model_dump()`` can be splatted directly into
    ``pformat(**...)``.

    A per-field ``Annotated[T, spec(max_string=N, ...)]`` annotation overrides
    these defaults on that single field.
    """

    model_config = ConfigDict(frozen=True)

    max_string: Annotated[
        int | None, Field(description="Max chars per string before str(len=N, [:H], [-T:]) marker")
    ] = 500
    max_length: Annotated[
        int | None,
        Field(description="Max items per container before type(len=N, [:H], [-T:]) marker"),
    ] = 50
    max_depth: Annotated[int | None, Field(description="Max nesting depth")] = 4

    @model_validator(mode="after")
    def _check(self) -> "FormatConfig":
        errors = []
        for name in ("max_string", "max_length", "max_depth"):
            v = getattr(self, name)
            if v is not None and v <= 0:
                errors.append(f"{name} must be > 0 or None, got {v}")
        if errors:
            raise ValueError("Invalid FormatConfig:\n" + "\n".join(f"  - {e}" for e in errors))
        return self


class TruncationConfig(BaseModel):
    """Controls output size at render time.

    See module docstring for the layering. The sub-configs (``capture``,
    ``media_capture``, ``event_format``, ``prefill_format``,
    ``context_block_format``) cover the distinct mechanisms / rendering
    moments; the top-level fields are cross-cutting (token budgets).

    Where it is set, later wins: these defaults, ``class MyAgent(Agent,
    truncation=...)``, ``MyAgent(truncation=...)``, then a method's
    ``@strategy(truncation=...)`` while that method runs. Each level names
    only the fields it changes (``merge_with``). Code that applies a limit
    reads the config in force with ``nooa.config.effective(TruncationConfig)`` at
    the time it applies it; it does not read ``DEFAULT_TRUNCATION_CONFIG``.
    """

    model_config = ConfigDict(frozen=True)

    max_context_tokens: Annotated[int | None, Field(description="Total context token budget")] = (
        None
    )
    max_event_tokens: Annotated[
        int | None,
        Field(
            description=(
                "Reserved for compatibility; not currently enforced because events "
                "are not evicted separately. Use max_context_tokens for an enforced budget."
            )
        ),
    ] = None
    min_preserved_events: Annotated[
        int,
        Field(
            description=(
                "Reserved for compatibility; not currently enforced because events "
                "are not evicted separately. Use max_context_tokens for an enforced budget."
            )
        ),
    ] = 5
    # Output-token planning reserve, used only when the loaded model has no
    # reply cap (``LLM.max_output_tokens`` is None).
    # The reserve shrinks the usable window for the default
    # context-block budget (``(context_window - reserve) // 2``), for the
    # ``ctx N%`` utilization / nearly-full warning, and for post-error archive
    # sizing. Set to 0 to disable both the reserve and the auto-derived
    # default budget.
    response_reserve_tokens: Annotated[
        int,
        Field(
            description=(
                "Planning reserve when no effective reply cap is configured. "
                "Shrinks the usable context window for budgeting and utilization. "
                "0 disables the fallback, not an explicit reply cap."
            )
        ),
    ] = 4_096
    overflow_files: Annotated[
        bool,
        Field(
            description=(
                "The one switch for output files (nooa.overflow). True: a cut output's "
                "whole text can go to a file named in its cut line (cells with "
                "capture.file_backed, an agent's Shell results and job commands). "
                "False: nothing is ever written to disk; every output keeps its "
                "in-memory head and tail, and its cut line says the full output was "
                "not kept."
            )
        ),
    ] = True
    placeholder_chars: Annotated[
        int | None,
        Field(
            description=(
                "Most characters one docstring {expr} placeholder inserts into a prompt "
                "(method docstrings, Task prompts, the class-docstring system prompt); "
                "longer text keeps its head and tail around a cut line. None: whole."
            )
        ),
    ] = 50_000
    setup_report_events: int = Field(
        default=500, ge=0, description="Events retained before one cut marker"
    )
    setup_field_chars: int = Field(
        default=300,
        ge=0,
        description="Source characters retained per setup field, excluding the cut notice",
    )
    trace_code_preview_chars: Annotated[
        int | None,
        Field(
            description=(
                "Most characters of each string in a code_execution trace span's input "
                "preview (the executed code); the preview records the cut. None: only "
                "the preview's own size limit applies."
            )
        ),
    ] = 10_000
    trace_context_max_operations: Annotated[
        int,
        Field(
            gt=0,
            description="Most context-operation records collected per explicit diagnostic scope, and returned in a diagnostic report. Omitted operations are counted; reports mark partial captures.",
        ),
    ] = 1_000
    trace_context_max_refs: Annotated[
        int,
        Field(
            gt=0,
            le=_MAX_TRACE_CONTEXT_REFS,
            description="Most event identity references collected per context operation. Omitted references are counted; no event text is collected.",
        ),
    ] = 32
    trace_event_text_chars: Annotated[
        int | None,
        Field(
            description=(
                "Most characters of an event's text (Error, DebugTrace, Feedback, "
                "SummaryFailed messages) kept in its trace span event attribute; longer "
                "text keeps its head and tail around a cut line. None: whole."
            )
        ),
    ] = 1_000
    summary_failure_argument_chars: Annotated[
        int | None,
        Field(
            description=(
                "Most characters of each tool call's code or arguments kept in a "
                "SummaryFailed record; longer text keeps its head and tail around a "
                "cut line. None: whole."
            )
        ),
    ] = 200
    summary_failure_message_chars: Annotated[
        int | None,
        Field(
            description=(
                "Most characters of a failure or exception message kept in a "
                "SummaryFailed record; longer text keeps its head and tail around a "
                "cut line. None: whole."
            )
        ),
    ] = 2_000
    capture: CaptureConfig = CaptureConfig()
    media_capture: MediaCaptureConfig = MediaCaptureConfig()
    # Generous: rendered every turn, especially PythonOutput.value (the LLM
    # needs to see what its code returned).
    event_format: FormatConfig = FormatConfig(max_string=10_000, max_length=200, max_depth=5)
    # Prefill: one-shot per method call; the agent author controls inputs.
    prefill_format: FormatConfig = FormatConfig(max_string=2_000, max_length=25, max_depth=4)
    # Unlimited: agent-author-curated values placed via self.context[key]=value.
    # If you put a structured object in context, you meant for it to render in
    # full. L4 (eviction) handles whole-block overflow at the assembly step.
    context_block_format: FormatConfig = FormatConfig(
        max_string=None, max_length=None, max_depth=None
    )
    # The agent's ``state`` context block (``pformat(self, ...)`` of its
    # fields), rendered every turn.
    state_format: FormatConfig = FormatConfig(max_string=500, max_length=50, max_depth=4)

    @model_validator(mode="after")
    def _check(self) -> "TruncationConfig":
        errors = []
        for name in ("max_context_tokens", "max_event_tokens"):
            v = getattr(self, name)
            if v is not None and v <= 0:
                errors.append(f"{name} must be > 0 or None, got {v}")
        for name in (
            "placeholder_chars",
            "trace_code_preview_chars",
            "trace_event_text_chars",
            "summary_failure_argument_chars",
            "summary_failure_message_chars",
        ):
            v = getattr(self, name)
            if v is not None and v <= 0:
                errors.append(f"{name} must be > 0 or None, got {v}")
        if errors:
            raise ValueError("Invalid TruncationConfig:\n" + "\n".join(f"  - {e}" for e in errors))
        return self

    def merge_with(self, other: "TruncationConfig | None") -> "TruncationConfig":
        """Merge with another config (other takes precedence for explicitly-set fields).

        Sub-configs (``capture``, ``media_capture``, ``event_format``,
        ``prefill_format``, ``context_block_format``, ``state_format``) merge field-by-field —
        supplying ``other.event_format`` with only ``max_string`` set does NOT
        clobber the base's ``max_length``. Top-level fields use the same
        explicit-fields semantics (``nooa.config.merge_config``, the rule of
        every config model).
        """
        from nooa.config.effective import merge_config

        return merge_config(self, other)


# Default configuration
DEFAULT_TRUNCATION_CONFIG = TruncationConfig()
