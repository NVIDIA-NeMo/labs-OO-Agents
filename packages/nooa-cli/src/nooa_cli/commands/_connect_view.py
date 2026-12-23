# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Terminal output for ``nooa connect``: headings, aligned fields, check results.

Everything the guided setup prints goes through these helpers. Output is
wrapped to the terminal width, and colour is turned off when ``NO_COLOR`` is
set. Check results (``nooa.llm.connect.CheckResult``) are shown by name,
status and the plugin's short detail; raw provider error bodies and API
keys are never printed.
"""

import os
import shutil
import sys
import textwrap
from contextlib import contextmanager

import click


@contextmanager
def quiet_provider_messages():
    """Stop LiteLLM from printing its own debug/help banners while checks run.

    The previous setting is restored on exit. Does nothing if LiteLLM is not
    imported.
    """
    litellm = sys.modules.get("litellm")
    previous = getattr(litellm, "suppress_debug_info", False)
    if litellm is not None:
        litellm.suppress_debug_info = True
    try:
        yield
    finally:
        if litellm is not None:
            litellm.suppress_debug_info = previous


def format_budget(tokens):
    """A check token budget for display; ``None`` is ``unlimited``."""
    return "unlimited" if tokens is None else f"{tokens:,}"


def line(text, *, fg=None, bold=False, dim=False, err=False):
    """Print ``text`` wrapped to the terminal width (at most 84 columns), indented and styled."""
    width = max(8, min(84, shutil.get_terminal_size((80, 24)).columns - 2))
    for part in textwrap.wrap(text, width=width, break_on_hyphens=False) or [""]:
        if "NO_COLOR" not in os.environ:
            part = click.style(part, fg=fg, bold=bold or None, dim=dim or None)
        click.echo("  " + part, err=err)


def note(text, *, err=False):
    """Print a dim note, or a yellow one on standard error when ``err`` is set."""
    line(text.strip(), dim=not err, fg="yellow" if err else None, err=err)


def warning(text, *, err=False):
    """Print a yellow warning, dropping a leading ``"Warning: "``."""
    line(text.removeprefix("Warning: "), fg="yellow", err=err)


def prompt_text(text, *, suffix=": ", answer_width=0):
    """Return a prompt label wrapped to the terminal width, for Click's line input.

    Used when standard input is not a terminal; the prompt_toolkit widgets
    format their own labels. ``answer_width`` reserves space for a bounded
    answer echoed after Click's suffix, such as a yes/no confirmation.
    """
    width = max(8, shutil.get_terminal_size((80, 24)).columns - 2 - len(suffix) - answer_width)
    parts = textwrap.wrap(text, width=width, break_on_hyphens=False) or [""]
    label = "\n".join("  " + part for part in parts)
    return label  # No colour codes: Click prints this as is, also into pipes.


def fields(rows):
    """Print ``(label, value)`` rows with the values aligned in one column.

    On narrow terminals each label is printed on its own line above its
    value. Text is wrapped before colour is added, so wrapping never splits a
    colour code.
    """
    rows = [(label + ":", str(value)) for label, value in rows]
    if not rows:
        return
    columns = max(12, shutil.get_terminal_size((80, 24)).columns)
    width = min(100, columns - 4)
    label_width = max(len(label) for label, _ in rows)
    value_width = width - label_width - 1
    stacked = value_width < 16
    for label, value in rows:
        if stacked:
            for part in textwrap.wrap(label, width=width, break_on_hyphens=False):
                if "NO_COLOR" not in os.environ:
                    part = click.style(part, bold=True)
                click.echo("    " + part)
            for part in textwrap.wrap(value, width=width, break_on_hyphens=False) or [""]:
                click.echo("    " + part)
        else:
            parts = textwrap.wrap(value, width=value_width, break_on_hyphens=False) or [""]
            for index, part in enumerate(parts):
                key = label.ljust(label_width) if index == 0 else " " * label_width
                if "NO_COLOR" not in os.environ and index == 0:
                    key = click.style(key, bold=True)
                click.echo("    " + key + " " + part)


def section(title):
    """Print a blank line and then ``title`` as a bold cyan heading."""
    click.echo()
    width = max(10, min(100, shutil.get_terminal_size((80, 24)).columns - 2))
    for part in textwrap.wrap(title, width=width, break_on_hyphens=False):
        if "NO_COLOR" not in os.environ:
            part = click.style(part, bold=True, fg="bright_cyan")
        click.echo("  " + part)


def progress_result(icon, label, detail, *, elapsed="", headline=None, fg=None):
    """Print one test call result: a header line, then any explanation below it.

    The header is ``<icon> <label>: <headline><elapsed>``. The rest of
    ``detail`` (after the headline) goes on the following lines, so the
    result and time stay on the first line however long the explanation is.
    """
    width = max(8, shutil.get_terminal_size((80, 24)).columns - 2)
    headline = headline or detail
    body = detail.removeprefix(headline).removeprefix(" · ").removeprefix(": ")
    header = f"{icon} {label}: {headline}{elapsed}"
    if len(header) <= width:
        parts = [header]
    else:
        parts = textwrap.wrap(f"{icon} {label}:", width=width, subsequent_indent="  ")
        parts += textwrap.wrap(
            headline + elapsed, width=width, initial_indent="  ", subsequent_indent="  "
        )
    if body:
        parts += textwrap.wrap(
            "· " + body,
            width=width,
            initial_indent="  ",
            subsequent_indent="  ",
            break_on_hyphens=False,
        )
    for part in parts:
        if "NO_COLOR" not in os.environ:
            part = click.style(part, fg=fg)
        click.echo("  " + part)


def check_label(name):
    """The display name of a check (``"tools"`` -> ``"Tool use"``)."""
    kind, _, detail = name.partition(":")
    if kind == "media":
        return f"Media input ({detail})"
    if kind == "reasoning":
        return "Encrypted reasoning" if detail == "encrypted" else f"Reasoning ({detail})"
    if kind == "structured_output":
        return f"Structured output ({detail})"
    if kind == "instruction_role":
        return f"Instructions as {detail}"
    return {
        "text": "Basic reply",
        "tools": "Tool use",
        "decision:yes_no": "Yes/no decision",
        "decision:choice": "Choice decision",
        "decision:score": "Score decision",
    }.get(name, name)


HEADLINES = {
    "passed": ("✓", "Passed", "green"),
    "failed": ("✗", "Not supported", "yellow"),
    "unclear": ("?", "Unclear", "yellow"),
    "skipped": ("–", "Skipped", None),
    "invalid": ("!", "Could not run", "red"),
}


def adapter_label(name):
    """The display name of an adapter: its table row's ``connect_label``, else the name."""
    from ._connect_flow import label

    return label(name)


def result_line(result, *, label=None, elapsed=None):
    """Print one check result: icon, name, headline, time, then the detail below."""
    icon, headline, colour = HEADLINES.get(result.status, ("?", result.status, None))
    detail = result.detail or ""
    if result.error and result.status != "passed":
        detail = f"{result.error}: {detail}" if detail else result.error
    seconds = f" · {result.seconds:.1f}s" if elapsed is None and result.seconds else ""
    progress_result(
        icon,
        label or check_label(result.name),
        f"{headline} · {detail}" if detail else headline,
        headline=headline,
        elapsed=seconds,
        fg=None if "NO_COLOR" in os.environ else colour,
    )


class CheckProgress:
    """Prints a line per check as its result arrives, then the counts.

    ``results`` keeps every result shown.
    """

    def __init__(self):
        self.results = []

    def update(self, result):
        """Show ``result``."""
        self.results.append(result)
        result_line(result)

    def finish(self):
        """Print the result counts."""
        if not self.results:
            return
        counts = [
            f"{sum(r.status == status for r in self.results)} {HEADLINES[status][1].lower()}"
            for status in ("passed", "failed", "unclear", "skipped", "invalid")
            if any(r.status == status for r in self.results)
        ]
        spent = sum(r.tokens for r in self.results)
        line(f"Results · {' · '.join(counts)} · about {spent:,} tokens", bold=True)
        click.echo()


def intro(*, probe):
    """Print the title and short help lines."""
    click.echo()
    line("NOOA  /  CONNECT", fg="bright_cyan", bold=True)
    line("Add a model to your workspace.", dim=True)
    click.echo()
    if probe == "none":
        line("Checks are off (--probe none): the entry is saved untested.", dim=True)
    line("No model call is sent before you agree.    Help: F1", dim=True)
    if not sys.stdin.isatty():
        line("Agent workflow: nooa connect --stage ...", dim=True)


def step(number, title, *, total=5):
    """Print a step heading such as ``2 / 5  ·  Model``."""
    click.echo()
    line(f"{number} / {total}  ·  {title}", fg="bright_cyan", bold=True)
    click.echo()


def media_label(kind):
    """The display name of a media kind (``"pdf"`` -> ``"PDFs"``)."""
    return {"image": "Images", "audio": "Audio", "video": "Video", "pdf": "PDFs"}.get(
        kind, kind.capitalize()
    )


def media_summary(media):
    """The media an entry takes, by kind: ``"Images (image/png, image/jpeg), PDFs"``.

    ``media`` is the ``capabilities.media_input`` mapping, keyed by MIME type.
    """
    kinds = {}
    for mime in media:
        kind = "pdf" if mime == "application/pdf" else mime.split("/", 1)[0]
        kinds.setdefault(kind, []).append(mime)
    parts = []
    for kind, types in kinds.items():
        label = media_label(kind)
        parts.append(label if kind == "pdf" else f"{label} ({', '.join(types)})")
    return ", ".join(parts)


def _tokens(value):
    return f"{value:,} tokens" if isinstance(value, int) and value > 0 else None


def facts_rows(facts):
    """``(label, value)`` rows of what the metadata says about a model; ``[]`` if nothing."""
    if facts is None:
        return []
    sources = dict(facts.sources)
    label = {
        "endpoint": "your server",
        "endpoint_input_limit": "server input limit",
        "catalogue": "public catalogue",
        "user": "you",
    }

    def source(key):
        where = label.get(sources.get(key, ""), sources.get(key))
        return f" · {where}" if where else ""

    rows = []
    if facts.context_window:
        rows.append(("Context window", _tokens(facts.context_window) + source("context_window")))
    if facts.max_output_tokens:
        rows.append(
            ("Reply maximum", _tokens(facts.max_output_tokens) + source("max_output_tokens"))
        )
    if facts.reasoning_levels:
        rows.append(("Reasoning levels", ", ".join(facts.reasoning_levels)))
    if facts.media is not None:
        rows.append(("Media", ", ".join(media_label(k) for k in facts.media) or "text only"))
    return rows


def entry_rows(entry):
    """``(label, value)`` rows summarising an entry's adapter, settings and capabilities."""
    capabilities = entry.get("capabilities") or {}
    rows = [("Adapter", f"{adapter_label(entry['adapter'])} ({entry['adapter']})")]
    for key in ("model", "base_url", "endpoint", "api_base"):
        if entry.get(key):
            rows.append(({"model": "Model"}.get(key, "Address"), str(entry[key])))
    variable = entry.get("api_key_env")
    rows.append(("Key variable", variable if variable else "none"))
    if "tools" in capabilities:
        rows.append(("Tool use", "yes" if capabilities["tools"] else "no"))
    for key in ("response_format", "text_format", "structured_outputs"):
        if entry.get(key) not in (None, False):
            value = entry[key]
            rows.append(("Structured output", "yes" if value is True else str(value)))
    if capabilities.get("reasoning_levels"):
        rows.append(("Reasoning levels", ", ".join(capabilities["reasoning_levels"])))
    media = capabilities.get("media_input") or {}
    if media:
        rows.append(("Media", media_summary(media)))
    elif "media_input" in capabilities or capabilities:
        rows.append(("Media", "text only"))
    for key, label in (
        ("context_window", "Context window"),
        ("max_output_tokens", "Reply maximum"),
    ):
        if capabilities.get(key):
            rows.append((label, _tokens(capabilities[key])))
    return rows


def yaml_block(text):
    """Print YAML text indented, dimmed comment lines."""
    for row in text.splitlines():
        styled = row
        if "NO_COLOR" not in os.environ and row.lstrip().startswith("#"):
            styled = click.style(row, dim=True)
        click.echo("    " + styled)
