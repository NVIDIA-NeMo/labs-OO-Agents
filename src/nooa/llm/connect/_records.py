# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The result of one check, and the check record ``--save-checks`` keeps.

A record holds what each check showed: its name, status, detail, the error
class of a failure, usage, the model name the endpoint reported, the tokens charged to the budget and the patches of its finding.
It never holds a request (so no media bytes), an API key or the name of the
temporary key variable.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from nooa.llm.connect._types import Finding

__all__ = ["CheckResult", "check_record", "save_checks"]

CheckStatus = Literal["passed", "failed", "unclear", "skipped", "invalid"]
"""What became of a check.

``passed``, ``failed`` and ``unclear`` are the finding's status. ``skipped``:
the check was not sent (a check it needs did not pass, the budget would be
exceeded, or the run stopped). ``invalid``: the check could not be sent as
the plugin built it (the candidate entry does not load, or the request does
not fit the adapter's kind) or its judge failed; a bug in the plugin or a
wrong answer to one of its questions, not a fact about the endpoint.
"""

_DATA_URI = re.compile(r"data:([\w.+-]+/[\w.+-]+)?(;[\w=.+-]+)*;base64,[A-Za-z0-9+/=]+")
_BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{200,}={0,2}")


@dataclass(frozen=True)
class CheckResult:
    """What one check showed; the runner yields one per check, in order.

    ``finding`` is the plugin's finding (``None`` for skipped and invalid
    checks). ``error`` is the ``ModelError`` class name of a failed call.
    ``usage`` is the reply's usage and ``model_name`` the model name the
    endpoint reported. ``tokens`` is what the check charged to the
    budget: the reply's input plus output tokens, or the check's estimate
    when the reply has no usage or the call failed. ``stopped`` is true when
    this result stopped the run (the endpoint refused the key).
    """

    name: str
    status: CheckStatus
    detail: str = ""
    finding: Finding | None = None
    error: str | None = None
    usage: Mapping[str, Any] | None = None
    model_name: str | None = None
    tokens: int = 0
    seconds: float = 0.0
    stopped: bool = False


def scrub_media(text: str) -> str:
    """``text`` without inline media: data URIs and long base64 runs are cut out."""
    text = _DATA_URI.sub(lambda m: f"data:{m.group(1) or ''};base64,<omitted>", text)
    return _BASE64_RUN.sub("<base64 omitted>", text)


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return scrub_media(value)
    if isinstance(value, Mapping):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return scrub_media(str(value))


def check_record(results: Iterable[CheckResult]) -> dict[str, Any]:
    """The check record of ``results`` as JSON data: ``{"checks": [...]}``."""
    checks = []
    for result in results:
        finding = result.finding
        checks.append(
            _clean(
                {
                    "name": result.name,
                    "status": result.status,
                    "detail": result.detail,
                    "error": result.error,
                    "usage": result.usage,
                    "model_name": result.model_name,
                    "tokens": result.tokens,
                    "seconds": round(result.seconds, 3),
                    "stopped": result.stopped,
                    "capabilities": dict(finding.capabilities) if finding else {},
                    "settings": dict(finding.settings) if finding else {},
                    "reasoning_settings": dict(finding.reasoning_settings) if finding else {},
                }
            )
        )
    return {"checks": checks}


def _is_record(raw: bytes) -> bool:
    try:
        data = json.loads(raw)
    except ValueError:
        return False
    return isinstance(data, dict) and set(data) == {"checks"} and isinstance(data["checks"], list)


def save_checks(path: str | os.PathLike[str], results: Iterable[CheckResult]) -> Path:
    """Write the check record of ``results`` to ``path`` as JSON (mode 0600); return the path.

    An existing file is replaced only when it is empty or an earlier check
    record: anything else (a model config, an old ``llm_config.yaml``, any
    other file) raises ``FileExistsError`` and is left as it was.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(check_record(results), indent=2, sort_keys=False) + "\n"
    # Opened without truncating: the file is read through the same handle
    # and emptied only once it is known to be a record.
    fd = os.open(target, os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(fd, "r+b") as handle:
        existing = handle.read()
        if existing.strip() and not _is_record(existing):
            raise FileExistsError(
                f"{target} exists and is not a check record; choose another file for the record"
            )
        handle.seek(0)
        handle.truncate()
        handle.write(text.encode("utf-8"))
    return target
