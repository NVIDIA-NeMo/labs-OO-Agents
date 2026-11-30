# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn live Python objects into prompt-ready API documentation.

Show an agent what an object can do—not just what it contains::

    from typing import Annotated

    from nooa.agentdoc import doc, hidden, pformat, spec

    class Assistant:
        api_key: Annotated[str, hidden] = ""
        name: Annotated[str, spec(description="Display name")] = "Ada"

        def greet(self, person: str) -> str:
            \"""Greet a person by name.\"""

    assistant = Assistant()
    assistant.locale = "en-US"

    doc(Assistant)      # declared API and defaults
    doc(assistant)      # the same API, enriched with live state
    pformat(assistant)  # compact value view

Use ``spec()`` and ``hidden`` to shape the contract, ``doc()`` to reveal it,
and ``pformat()`` when values alone are enough.
"""

import io
import sys
from typing import Annotated, Any

from nooa._version import __version__ as __version__
from nooa.agentdoc._docs import spec
from nooa.agentdoc._pformat import _pformat
from nooa.agentdoc._visibility import hidden
from nooa.agentdoc.core import doc
from nooa.agentdoc.doc_config import DocConfig

__submodules__ = ["ext", "introspect", "visibility", "adapters"]
# Keep doc(agentdoc) as a capability map; individual callables provide details on demand.
__agentdoc_concise_members__ = True


def truncating_pformat(
    obj: Annotated[Any, "Object to format"],
    *,
    max_chars: Annotated[
        int | None, "Hard char cap on non-string rendering: half head, half tail"
    ] = None,
    **kwargs: Any,
) -> str:
    """Format a value, with a hard total-size cap for non-string objects.

    Strings pass through unchanged. Other options are forwarded to ``pformat()``.
    With ``max_chars``, a value is a bounded-snapshot preview: it is captured
    within a ``max_chars`` budget (so memory and time follow the output, not
    the input), and its long containers and strings say what they left out
    (``list(len=N, [:k]=[...], [-j:]=[...])``). A rendering still longer than
    ``max_chars`` keeps its first and last halves around ``[... N chars
    omitted; full output not kept]``. Without ``max_chars`` it is ``pformat``.
    """
    if max_chars is not None and max_chars <= 0:
        raise ValueError(f"truncating_pformat max_chars must be > 0 or None, got {max_chars}")

    if isinstance(obj, str):
        return obj

    if max_chars is None:
        from io import StringIO

        stream = StringIO()
        _pformat(obj, stream, **kwargs)
        return stream.getvalue()

    from nooa._bounded_text import text_stream
    from nooa.snapshot import render_output

    # A value is captured within max_chars; the rendering streams into a bounded TextStream.
    bounded = text_stream(max_chars)
    _pformat(obj, bounded, _max_chars=max_chars, **kwargs)
    return render_output(bounded.close())


def pformat(
    obj: Annotated[Any, "Object to format"],
    *,
    console: Any = None,
    indent_guides: bool = True,
    max_length: Annotated[
        int | None, "Max elements per container; None = no caller limit (safety ceilings apply)"
    ] = None,
    max_string: Annotated[
        int | None, "Max string chars; None = no caller limit (safety ceilings apply)"
    ] = None,
    max_depth: Annotated[
        int | None, "Max nesting depth; None = no caller limit (safety ceilings apply)"
    ] = None,
    expand_all: Annotated[bool, "Always expand containers to multiple lines"] = False,
    concise: Annotated[bool, "Show first-line docstrings only"] = False,
    instance_mode: Annotated[
        str, "Instance format: 'repr' for repr-style, 'type' for type structure"
    ] = "repr",
    unquote_strings: Annotated[bool, "Untruncated strings rendered verbatim"] = False,
) -> str:
    """Render a compact, value-focused representation.

    Hidden fields are omitted and custom ``__repr__`` methods are honored. Use
    ``doc()`` for an object's API, or ``truncating_pformat()`` for a hard size cap.

    Limits: ``None`` means no caller limit, not unbounded; these safety
    ceilings always apply (``nooa.snapshot`` bounds every value preview):

    - ``max_depth=None``: nesting is shown 64 levels deep;
    - a mapping key that is not a plain scalar (a tuple, a frozenset) has
      a fixed budget: 8 items, 50 chars per string, 2 levels;
    - one value is read in at most 200,000 nodes (``max_nodes``) and a
      100,000,000-char capture budget (``max_chars``).
    """
    # console and indent_guides are intentionally ignored for Rich compatibility
    del console, indent_guides

    stream: io.StringIO = io.StringIO()

    _pformat(
        obj,
        stream,
        max_length=max_length,
        max_string=max_string,
        max_depth=max_depth,
        expand_all=expand_all,
        concise=concise,
        instance_mode=instance_mode,
    )

    result = stream.getvalue()

    # unquote_strings: for top-level strings, _pformat renders a Python literal
    # ('hello', or triple-quoted with escapes). Context blocks want the text itself.
    # Truncated strings (str(len=N,...) marker) pass through unchanged.
    if unquote_strings and isinstance(obj, str):
        if (max_string is None or len(obj) <= max_string) and result[:1] in ("'", '"'):
            # Untruncated. A triple-quoted literal (newlines, or both quote kinds)
            # escapes backslashes, \r, non-printable characters and a closing
            # quote to stay valid Python; return the string itself instead.
            if "\n" in obj or ("'" in obj and '"' in obj):
                return obj
            # A one-line repr: strip its outer quotes.
            if len(result) >= 2 and result[0] == result[-1]:
                return result[1:-1]

    return result


def pprint(
    obj: Annotated[Any, "Object to print"],
    *,
    console: Any = None,
    indent_guides: bool = True,
    max_length: Annotated[
        int | None, "Max elements per container; None = no caller limit (safety ceilings apply)"
    ] = None,
    max_string: Annotated[
        int | None, "Max string chars; None = no caller limit (safety ceilings apply)"
    ] = None,
    max_depth: Annotated[
        int | None, "Max nesting depth; None = no caller limit (safety ceilings apply)"
    ] = None,
    expand_all: Annotated[bool, "Always expand containers to multiple lines"] = False,
    concise: Annotated[bool, "Show first-line docstrings only"] = False,
    instance_mode: Annotated[
        str, "Instance format: 'repr' for repr-style, 'type' for type structure"
    ] = "repr",
) -> None:
    """Print the compact, value-focused representation produced by ``pformat()``.

    ``None`` limits mean no caller limit; ``pformat``'s safety ceilings
    apply (64 levels, a fixed budget for non-scalar keys, 200,000 nodes,
    100,000,000 chars).
    """
    # console and indent_guides are intentionally ignored for Rich compatibility
    del console, indent_guides

    _pformat(
        obj,
        sys.stdout,
        max_length=max_length,
        max_string=max_string,
        max_depth=max_depth,
        expand_all=expand_all,
        concise=concise,
        instance_mode=instance_mode,
    )
    sys.stdout.write("\n")


__all__ = [
    "spec",
    "hidden",
    "doc",
    "DocConfig",
    "pformat",
    "pprint",
    "truncating_pformat",
]
