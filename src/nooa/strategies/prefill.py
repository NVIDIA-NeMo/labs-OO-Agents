# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefill plugins for strategies.

Prefill runs before the main generation loop, injecting a synthetic
"first turn" that executes code through the normal strategy path.
Results persist in session_locals for subsequent turns.

Usage:
    @strategy(CodeActStrategy(prefill=InspectInputsPrefill()))
    async def my_method(self, data: list[str]) -> Result:
        '''...'''
        ...
"""

import types
import typing
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from nooa.strategies.current_call import CurrentCall


class PrefillTruncationWarning(RuntimeWarning):
    """Input inspection omitted data through formatting or stdout capture."""


@contextmanager
def warn_on_prefill_truncation(call: "CurrentCall") -> Iterator[None]:
    """Warn the developer once per truncated prefill, outside captured stderr."""
    from nooa.agentdoc._format_observation import observe_truncation
    from nooa.runtime.actor import _stderr_buffer_var

    with observe_truncation() as reasons:
        yield
    if not reasons:
        return

    advice = []
    format_limits = reasons & {"max_string", "max_length", "max_depth"}
    if format_limits:
        overrides = ", ".join(f"{limit}=None" for limit in sorted(format_limits))
        advice.append(
            "Increase truncation.prefill_format limits or set per-parameter "
            f"Annotated[T, spec({overrides})]."
        )
    if "dictionary_key" in reasons:
        advice.append(
            "Dictionary keys have a fixed 50-character preview limit; inspect selected keys directly."
        )
    if "capture.max_stdout" in reasons:
        advice.append("Increase truncation.capture.max_stdout to retain more printed output.")
    message = (
        f"Input inspection prefill for {call.method_name}() was truncated "
        f"({', '.join(sorted(reasons))}). The full arguments remain available "
        f"as REPL variables. {' '.join(advice)}"
    )
    # Nested generation may run inside another cell's capture context. Keep
    # developer warnings out of that cell's stderr and therefore the LLM prompt.
    token = _stderr_buffer_var.set(None)
    try:
        warnings.warn(message, PrefillTruncationWarning, stacklevel=3)
    finally:
        _stderr_buffer_var.reset(token)


def _is_media(value: Any) -> bool:
    """Check if a value is a Media instance (lazy import to avoid circular deps)."""
    try:
        from nooa.media import Media

        return isinstance(value, Media)
    except ImportError:
        return False


# Internal work caps for the search below, not limits on what a model reads.
_NESTED_MEDIA_DEPTH = 6
_NESTED_MEDIA_COUNT = 20
_NESTED_MEDIA_NODES = 2000


def _nested_media_paths(value: Any, name: str) -> list[str]:
    """Python expressions that reach the media inside ``value``, a parameter called ``name``.

    Looks into dicts with string or integer keys, lists, tuples and pydantic models, in order,
    and stops at a fixed depth, a fixed number of media and a fixed number of values looked at.
    A picture sent with a message (``notification["user_messages"][0]``) is found this way.

    A field that the model is not shown is not searched: one declared with ``repr=False`` or
    ``exclude=True``, or hidden with ``nooa.hidden``. Printing the argument leaves such a
    field out, and showing its media would give the model what the caller kept from it.
    """
    from pydantic import BaseModel

    from nooa.agentdoc._visibility import is_hidden_field

    found: list[str] = []
    budget = [_NESTED_MEDIA_NODES]

    def spent() -> bool:
        """Count one entry looked at; say whether the search must stop."""
        budget[0] -= 1
        return budget[0] < 0 or len(found) >= _NESTED_MEDIA_COUNT

    def walk(item: Any, path: str, depth: int) -> None:
        if _is_media(item):
            found.append(path)
            return
        if depth >= _NESTED_MEDIA_DEPTH:
            return
        # Every entry counts, also one that is skipped, and a loop ends when the budget does:
        # a very wide container must not be walked to its end.
        if isinstance(item, dict):
            for key, child in item.items():
                if spent():
                    return
                if isinstance(key, bool):
                    continue
                # The plain value of the key: a str or int subclass (an Enum mixed with str)
                # prints as something that is not Python, and looks up the same entry.
                if isinstance(key, str):
                    walk(child, f"{path}[{str.__repr__(key)}]", depth + 1)
                elif isinstance(key, int):
                    walk(child, f"{path}[{int.__repr__(key)}]", depth + 1)
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                if spent():
                    return
                walk(child, f"{path}[{index}]", depth + 1)
        elif isinstance(item, BaseModel):
            for name, field in type(item).model_fields.items():
                if spent():
                    return
                if not field.repr or field.exclude or is_hidden_field(item, name):
                    continue
                walk(getattr(item, name, None), f"{path}.{name}", depth + 1)

    walk(value, name, 0)
    return found


def _get_complex_type(annotation: Any) -> type | None:
    """Extract a complex type from an annotation that should be documented.

    Returns the type if it's a non-simple type that would benefit from doc(),
    or None if it's a simple type.

    Handles:
    - Plain types: MyModel -> MyModel
    - Optional[MyModel] -> MyModel
    - Union[MyModel, None] -> MyModel
    - list, dict, str, int, etc. -> None (simple types)
    """
    simple_types = (str, int, float, bool, type(None), list, dict, tuple, set)

    # Handle None
    if annotation is None or annotation is type(None):
        return None

    # Handle typing constructs (Optional, Union, X | Y unions, etc.)
    origin = typing.get_origin(annotation)
    if origin is typing.Union or origin is types.UnionType:
        # Get non-None args
        args = typing.get_args(annotation)
        non_none_args = [arg for arg in args if arg is not type(None)]
        if len(non_none_args) == 1:
            # Optional[X] or Union[X, None] - recurse on X
            return _get_complex_type(non_none_args[0])
        # Multiple types in union - don't document
        return None

    # Handle generic types like list[str], dict[str, int]
    if origin is not None:
        # It's a generic - check if the origin is simple
        if origin in simple_types:
            return None
        # Complex generic like MyGeneric[T] - return origin
        if isinstance(origin, type):
            return origin
        return None

    # Plain type
    if isinstance(annotation, type):
        if annotation in simple_types:
            return None
        return annotation

    return None


class Prefill(Protocol):
    """Protocol for prefill plugins.

    Prefill generates code to execute before the main generation loop.
    The code runs through the strategy's normal execution path (validation,
    helpers, namespace) and results persist in session_locals.
    """

    def get_code(self, call: "CurrentCall", config: Any = None) -> str | None:
        """Generate prefill code for the given call.

        Args:
            call: CurrentCall with method details and arguments
            config: Optional truncation config (for parameter inspection)

        Returns:
            Python code to execute, or None to skip prefill
        """
        ...


class InspectInputsPrefill:
    """Prefill that inspects input parameters using pprint().

    Generates code that prints the call signature and pprint of each parameter,
    helping the LLM understand the inputs before generating code.

    Uses pprint() with truncation config limits to prevent huge parameters
    from overwhelming the context window.

    Example output in events:
        Current call: def analyze(self, data: list[str]) -> AnalysisResult
        data (list):
        [
            'item1',
            'item2',
            ...
        ]
        Return type: AnalysisResult { field1: str, field2: int }

    Note: show_return_type is now always True (hardcoded for simplicity).
    """

    def get_code(self, call: "CurrentCall", config: Any = None) -> str | None:
        """Generate exploration code for the given call.

        Args:
            call: CurrentCall with method details and arguments
            config: TruncationConfig whose ``prefill_format`` gives max_length,
                max_string, max_depth (``None``: ``effective(TruncationConfig)``)

        Returns:
            Python code to execute, or None if no parameters to inspect
        """
        param_names = list(call.kwargs.keys())

        if not param_names:
            return None

        method_name = call.method_name

        # Use config values (literals so LLM sees what was called). Without a
        # config: the prefill limits in force (nooa.config.effective(TruncationConfig)).
        if config is None:
            from nooa.config.effective import effective
            from nooa.config.truncation_config import TruncationConfig

            config = effective(TruncationConfig)
        max_length = config.prefill_format.max_length
        max_string = config.prefill_format.max_string
        max_depth = config.prefill_format.max_depth

        code_lines = [
            f"# Inspecting inputs for {method_name}().",
            f'print(f"Task: {method_name}()")',
        ]

        for param in param_names:
            code_lines.append(f'print(f"\\n{param} ({{type({param}).__name__}}):")')
            # Auto-show Media parameters (images, audio, files) so the LLM perceives them
            if _is_media(call.kwargs.get(param)):
                code_lines.append(f"show({param})")
            else:
                # Honor per-parameter spec() overrides from Annotated metadata.
                p_spec = call.param_specs.get(param, {})
                p_ml = p_spec.get("max_length", max_length)
                p_ms = p_spec.get("max_string", max_string)
                p_md = p_spec.get("max_depth", max_depth)
                code_lines.append(
                    f"pprint({param}, max_length={p_ml}, max_string={p_ms}, max_depth={p_md})"
                )
                # Media inside the parameter (a message's attachments) are shown here too, each by
                # the expression that reaches it, so the model sees them with the text they belong to.
                code_lines.extend(
                    f"show({path})" for path in _nested_media_paths(call.kwargs.get(param), param)
                )

        # Always show return type for complex types (show_return_type hardcoded to True)
        if call.return_type:
            complex_type = _get_complex_type(call.return_type)
            if complex_type is not None:
                # inline_depth=1 expands one level of referenced/nested types (e.g. for
                # `Type2 {t1: Type1}` it also shows Type1's fields). Without it, concise
                # mode hides nested type structure and the model can't construct the
                # value from the prefill alone. See KDD-cup feedback.
                code_lines.append(
                    'print(f"\\nReturn type: {doc(_call.return_type, concise=True, inline_depth=1)}")'
                )

        return "\n".join(code_lines)
