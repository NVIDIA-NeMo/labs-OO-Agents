# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-game LLM call and token counter for the ARC-AGI-3 example.

The launcher wraps its LLM client with :func:`count_llm_usage`. Each response
the client returns to the agent process adds to the totals, and the totals are
written to ``<run_dir>/agent_logs/llm_usage.json`` after every call (a
temporary file and an atomic rename). The file holds the totals as of the last
successful rename, so the SIGTERM that ends the agent process when the game is
over loses nothing that was written, and it needs no trace collector. If a
write fails (a full disk), the totals stay in memory and go out with the next
write that succeeds; calls after the last successful write are lost.
``run_multi.py`` and ``run_solver.py`` read it with :func:`read_llm_usage` and
turn it into per-game figures with :func:`game_metrics`.

Fields of ``llm_usage.json``:

- ``llm_calls``: responses the client returned. A failed request is not
  counted, and neither is a reply that the client itself retried (for example
  an empty reply under ``RetryConfig(retry_on_empty_content=True)``): only the
  final reply of such a call counts, with its own usage.
- ``llm_calls_without_usage``: responses that reported none of the four
  token fields below.
- ``prompt_tokens``, ``cached_prompt_tokens``, ``completion_tokens``,
  ``reasoning_tokens``: sums over the responses that reported the field, each
  field on its own; ``null`` when no response reported it (a provider that
  does not report cached or reasoning tokens gives ``null``, not 0).

Which fields a response reported: with the provider's raw usage, a field is
reported when its key is there (``LLMUsage.from_provider``'s keys). On the
chat completions route, LiteLLM writes 0 for a prompt or completion count
that the provider did not send, so after the client returns, a real 0 there
cannot be told from a missing count. On that route a prompt or completion
count of 0 is taken as not reported. The cost: a real 0 (for example a
filtered reply that generated nothing) is dropped too, and a game whose only
completion counts were such zeros leaves the pooled completion tokens per
step together with its steps. Zeros on the Responses API route, cached and reasoning
zeros, and explicit zeros of a normalized usage without a raw response (a
scripted fake) are kept.

Stdlib only at import time: ``run_multi.py`` and ``run_solver.py`` import it.
"""

from __future__ import annotations

import errno
import functools
import json
import os
import stat
import sys
import threading
from pathlib import Path
from typing import Any

USAGE_FILE = Path("agent_logs") / "llm_usage.json"

TOKEN_FIELDS = (
    "prompt_tokens",
    "cached_prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
)
COUNT_FIELDS = ("llm_calls", "llm_calls_without_usage", *TOKEN_FIELDS)

# Upper bound of a valid count; it keeps the summary's ratios within float range.
MAX_COUNT = 2**63
# Largest usage file read_llm_usage reads; the real file is under 1 KiB.
MAX_USAGE_FILE_BYTES = 64 * 1024

# Per-game ratios: (field, numerator, denominator) of a game_metrics() row.
RATIOS = (
    ("llm_calls_per_turn", "llm_calls", "turns"),
    ("llm_calls_per_step", "llm_calls", "steps"),
    ("completion_tokens_per_step", "completion_tokens", "steps"),
)

# Raw provider keys per field, as LLMUsage.from_provider reads them.
_PROMPT_KEYS = ("input_tokens", "prompt_tokens")
_COMPLETION_KEYS = ("output_tokens", "completion_tokens")
_CACHED_KEYS = ("cached_input_tokens", "cached_tokens", "cache_read_input_tokens")
_CACHED_DETAIL_KEYS = ("cached_tokens", "cache_read_input_tokens")
_PROMPT_DETAILS = ("prompt_tokens_details", "input_tokens_details")
_COMPLETION_DETAILS = ("completion_tokens_details", "output_tokens_details")


def _get(source: Any, key: str) -> Any:
    if source is None:
        return None
    if isinstance(source, dict):
        return source.get(key)
    return getattr(source, key, None)


def _first(source: Any, keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = _get(source, key)
        if value is not None:
            return value
    return None


def _reported_fields(response: Any) -> set[str]:
    """The token fields the provider reported for this response (see the module docstring)."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return set()
    raw = _get(getattr(response, "raw_response", None), "usage")
    if raw is None:
        # A normalized usage without a raw response: its explicitly set fields.
        explicit = getattr(usage, "model_fields_set", set())
        return {
            field
            for field, name in (
                ("prompt_tokens", "input_tokens"),
                ("completion_tokens", "output_tokens"),
                ("cached_prompt_tokens", "cached_input_tokens"),
                ("reasoning_tokens", "reasoning_tokens"),
            )
            if name in explicit
        }
    cached = _first(raw, _CACHED_KEYS)
    reasoning = _get(raw, "reasoning_tokens")
    present = {
        "prompt_tokens": _first(raw, _PROMPT_KEYS),
        "completion_tokens": _first(raw, _COMPLETION_KEYS),
        "cached_prompt_tokens": cached
        if cached is not None
        else _first(_first(raw, _PROMPT_DETAILS), _CACHED_DETAIL_KEYS),
        "reasoning_tokens": reasoning
        if reasoning is not None
        else _get(_first(raw, _COMPLETION_DETAILS), "reasoning_tokens"),
    }
    if _get(raw, "prompt_tokens") is not None or _get(raw, "completion_tokens") is not None:
        # Chat completions route: LiteLLM's 0 for a count the provider did not send.
        for field in ("prompt_tokens", "completion_tokens"):
            if not present[field]:
                present[field] = None
    return {field for field, value in present.items() if value is not None}


class LLMUsageCounter:
    """Running LLM call and token totals, rewritten to ``path`` after each call.

    A failed write (a full disk, say) never fails the LLM call: the counter
    warns once on stderr (if stderr can be written), keeps its totals in
    memory and writes them with the next call that can.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._warned = False
        self.totals: dict[str, int | None] = {
            "llm_calls": 0,
            "llm_calls_without_usage": 0,
            **dict.fromkeys(TOKEN_FIELDS),
        }
        with self._lock:
            self._write()

    def record(self, response: Any) -> None:
        """Add one LLM response to the totals and rewrite the file."""
        usage = getattr(response, "usage", None)
        reported = _reported_fields(response)
        values = {
            "prompt_tokens": getattr(usage, "input_tokens", 0),
            "cached_prompt_tokens": getattr(usage, "cached_input_tokens", 0),
            "completion_tokens": getattr(usage, "output_tokens", 0),
            "reasoning_tokens": getattr(usage, "reasoning_tokens", 0),
        }
        with self._lock:
            self.totals["llm_calls"] += 1
            if not reported:
                self.totals["llm_calls_without_usage"] += 1
            for field in reported:
                self.totals[field] = (self.totals[field] or 0) + int(values[field] or 0)
            self._write()

    def _write(self) -> None:
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self.totals, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass  # the next write replaces or retries it
            if not self._warned:
                self._warned = True
                try:
                    print(
                        f"[llm_usage] could not write {self.path}: {exc!r}; "
                        "the totals are kept and written with the next call",
                        file=sys.stderr,
                    )
                except (OSError, ValueError):
                    pass  # stderr is on the same full disk, or closed


def count_llm_usage(llm: Any, path: str | Path) -> LLMUsageCounter:
    """Count every ``call``/``acall`` response of ``llm`` into ``path``.

    Wraps the two methods on this client instance only, so every user of the
    same object (the agent, its summarizer, the memory skill) is counted.
    """
    counter = LLMUsageCounter(path)
    orig_acall = llm.acall
    orig_call = llm.call

    @functools.wraps(orig_acall)
    async def _counted_acall(*args: Any, **kwargs: Any) -> Any:
        response = await orig_acall(*args, **kwargs)
        counter.record(response)
        return response

    @functools.wraps(orig_call)
    def _counted_call(*args: Any, **kwargs: Any) -> Any:
        response = orig_call(*args, **kwargs)
        counter.record(response)
        return response

    llm.acall = _counted_acall
    llm.call = _counted_call
    return counter


def read_llm_usage(run_dir: str | Path) -> dict | None:
    """The run's ``llm_usage.json`` totals, or None when the run has no such file.

    Raises ``ValueError`` when the file is not a regular file of at most
    ``MAX_USAGE_FILE_BYTES`` holding a JSON object of non-negative integer (or
    null) counts below 2**63. The agent process can write this path, so the
    read never waits (a FIFO or device there is rejected without a read) and
    never follows a symbolic link there (it could point at another game's file).
    """
    path = Path(run_dir) / USAGE_FILE
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None
    except OSError as e:
        if e.errno == errno.ELOOP:  # O_NOFOLLOW refused a symbolic link
            raise ValueError(f"{path}: a symbolic link, not the counter's file") from e
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"{path}: not a regular file")
        f = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)  # fdopen does not close it when it fails (a directory)
        raise
    with f:
        raw = f.read(MAX_USAGE_FILE_BYTES + 1)
    if len(raw) > MAX_USAGE_FILE_BYTES:
        raise ValueError(f"{path}: larger than {MAX_USAGE_FILE_BYTES} bytes")
    try:
        data = json.loads(raw.decode("utf-8"))
    except RecursionError as e:  # nested deeper than the decoder allows
        raise ValueError(f"{path}: JSON nested too deeply") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    usage = {}
    for field in COUNT_FIELDS:
        value = data.get(field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"{path}: {field} must be an integer or null, got {value!r}")
        if value is not None and not 0 <= value < MAX_COUNT:
            raise ValueError(f"{path}: {field} must be in [0, 2**63), got {value!r}")
        usage[field] = value
    return usage


def as_count(value: Any) -> int | None:
    """``value`` when it is an integer in [0, MAX_COUNT), else None (unknown)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 <= value < MAX_COUNT else None


def ratio(num: float | None, den: float | None) -> float | None:
    """num / den rounded to 3 places; None when either is unknown or den is 0."""
    if num is None or not den:
        return None
    return round(num / den, 3)


def game_metrics(turns: int | None, steps: int | None, usage: dict | None) -> dict:
    """One game's turns, LLM calls, tokens and their ratios (None when unknown)."""
    usage = usage or {}
    # turns and steps come from files the game's processes write: a value that
    # is not a count is unknown, so it cannot break the ratios or the totals.
    row: dict[str, Any] = {"turns": as_count(turns), **{f: usage.get(f) for f in COUNT_FIELDS}}
    counts = {**row, "steps": as_count(steps)}
    for name, num, den in RATIOS:
        row[name] = ratio(counts[num], counts[den])
    return row


def format_game_metrics(metrics: dict) -> str:
    """One line for a game's printed summary; unknown values print as ``n/a``."""

    def show(field: str) -> str:
        value = metrics.get(field)
        return "n/a" if value is None else f"{value:,}" if isinstance(value, int) else str(value)

    return (
        f"turns={show('turns')} llm_calls={show('llm_calls')} "
        f"llm_calls_without_usage={show('llm_calls_without_usage')} "
        f"prompt_tokens={show('prompt_tokens')} "
        f"cached_prompt_tokens={show('cached_prompt_tokens')} "
        f"completion_tokens={show('completion_tokens')} "
        f"reasoning_tokens={show('reasoning_tokens')} "
        f"llm_calls/turn={show('llm_calls_per_turn')} "
        f"llm_calls/step={show('llm_calls_per_step')} "
        f"completion_tokens/step={show('completion_tokens_per_step')}"
    )


def game_summary_line(run_dir: str | Path, result: dict) -> str:
    """The printed per-game line for a finished run's ``result.json`` and usage file."""
    try:
        usage = read_llm_usage(run_dir)
    except (OSError, ValueError) as e:
        return f"llm usage unreadable: {e}"
    return format_game_metrics(game_metrics(result.get("turns"), result.get("total_steps"), usage))
